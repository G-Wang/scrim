#![forbid(unsafe_code)]

use std::collections::BTreeMap;

use scrim_anim::{
    AnimClip, AnimMarker, Bone, BoneFrameHint, BoneMatchConfig, BoneTrack, Keyframe, LocalPose,
    MAX_ANIM_COORD, MIN_CLIP_DURATION, ModelPose, RetargetAdapter, RetargetClipConfig,
    RetargetConfig, Skeleton, Trs, enforce_hemisphere_continuity, match_bone_names,
};
use scrim_math::dmath;
use scrim_math::glam::{Quat, Vec3};
use scrim_math::spatial::{
    dot4, quat_from_axis_angle, quat_from_rotation_x, quat_from_rotation_y, quat_from_rotation_z,
    quat_mul, quat_rotate_vec3,
};

fn vec_dist(a: Vec3, b: Vec3) -> f32 {
    let d = a - b;
    (d.x * d.x + d.y * d.y + d.z * d.z).sqrt()
}

fn assert_quat_close(actual: Quat, expected: Quat, tol: f32, label: &str) {
    let inv = Quat::from_xyzw(-expected.x, -expected.y, -expected.z, expected.w);
    let delta = quat_mul(actual, inv);
    let v_len = (delta.x * delta.x + delta.y * delta.y + delta.z * delta.z).sqrt();
    let err = 2.0 * dmath::atan2(v_len, delta.w.abs());
    assert!(
        err <= tol,
        "{label}: quat angle error {err} > {tol} (actual={actual:?}, expected={expected:?})"
    );
}

fn assert_vec_close(actual: Vec3, expected: Vec3, tol: f32, label: &str) {
    let err = vec_dist(actual, expected);
    assert!(
        err <= tol,
        "{label}: vec error {err} > {tol} (actual={actual:?}, expected={expected:?})"
    );
}

fn build_arm_rig(
    name: &str,
    upper_dir: Vec3,
    upper_len: f32,
    lower_len: f32,
    bind_rot: Quat,
) -> Skeleton {
    // Place child positions so bind_model directions match `upper_dir`, even when `bind_rot != IDENTITY`.
    let inv_r = Quat::from_xyzw(-bind_rot.x, -bind_rot.y, -bind_rot.z, bind_rot.w);
    let local_forearm = quat_rotate_vec3(inv_r, upper_dir * upper_len);
    let local_hand = quat_rotate_vec3(inv_r, upper_dir * lower_len);
    Skeleton::new(
        name,
        vec![
            Bone::new("root", None, Trs::IDENTITY),
            Bone::new(
                "chest",
                Some(0),
                Trs::from_translation(Vec3::new(0.0, 1.3, 0.0)),
            ),
            Bone::new(
                "upper_arm_l",
                Some(1),
                Trs::from_tr(Vec3::new(0.2, 0.1, 0.0), bind_rot),
            ),
            Bone::new(
                "forearm_l",
                Some(2),
                Trs::from_tr(local_forearm, Quat::IDENTITY),
            ),
            Bone::new("hand_l", Some(3), Trs::from_tr(local_hand, Quat::IDENTITY)),
        ],
    )
    .expect("valid arm rig")
}

fn build_mixamo_biped(name: &str, scale: f32) -> Skeleton {
    let s = |x: f32, y: f32, z: f32| Vec3::new(x * scale, y * scale, z * scale);
    Skeleton::new(
        name,
        vec![
            Bone::new(
                "mixamorig:Hips",
                None,
                Trs::from_translation(s(0.0, 0.95, 0.0)),
            ),
            Bone::new(
                "mixamorig:Spine",
                Some(0),
                Trs::from_translation(s(0.0, 0.22, 0.0)),
            ),
            Bone::new(
                "mixamorig:Chest",
                Some(1),
                Trs::from_translation(s(0.0, 0.25, 0.0)),
            ),
            Bone::new(
                "mixamorig:Neck",
                Some(2),
                Trs::from_translation(s(0.0, 0.16, 0.0)),
            ),
            Bone::new(
                "mixamorig:Head",
                Some(3),
                Trs::from_translation(s(0.0, 0.12, 0.0)),
            ),
            // T-pose arms along +X (left) and -X (right)
            Bone::new(
                "mixamorig:LeftArm",
                Some(2),
                Trs::from_translation(s(0.20, 0.10, 0.0)),
            ),
            Bone::new(
                "mixamorig:LeftForeArm",
                Some(5),
                Trs::from_translation(s(0.30, 0.0, 0.0)),
            ),
            Bone::new(
                "mixamorig:LeftHand",
                Some(6),
                Trs::from_translation(s(0.26, 0.0, 0.0)),
            ),
            Bone::new(
                "mixamorig:RightArm",
                Some(2),
                Trs::from_translation(s(-0.20, 0.10, 0.0)),
            ),
            Bone::new(
                "mixamorig:RightForeArm",
                Some(8),
                Trs::from_translation(s(-0.30, 0.0, 0.0)),
            ),
            Bone::new(
                "mixamorig:RightHand",
                Some(9),
                Trs::from_translation(s(-0.26, 0.0, 0.0)),
            ),
            Bone::new(
                "mixamorig:LeftUpLeg",
                Some(0),
                Trs::from_translation(s(0.11, -0.05, 0.0)),
            ),
            Bone::new(
                "mixamorig:LeftLeg",
                Some(11),
                Trs::from_translation(s(0.0, -0.45, 0.0)),
            ),
            Bone::new(
                "mixamorig:LeftFoot",
                Some(12),
                Trs::from_translation(s(0.0, -0.45, 0.0)),
            ),
            Bone::new(
                "mixamorig:RightUpLeg",
                Some(0),
                Trs::from_translation(s(-0.11, -0.05, 0.0)),
            ),
            Bone::new(
                "mixamorig:RightLeg",
                Some(14),
                Trs::from_translation(s(0.0, -0.45, 0.0)),
            ),
            Bone::new(
                "mixamorig:RightFoot",
                Some(15),
                Trs::from_translation(s(0.0, -0.45, 0.0)),
            ),
        ],
    )
    .expect("valid mixamo biped")
}

#[test]
fn hemisphere_continuity_flips_double_cover_canonicalizes_neg_zero_and_is_atomic() {
    let mut empty: Vec<Quat> = Vec::new();
    enforce_hemisphere_continuity(&mut empty).unwrap();

    let q0 = quat_from_rotation_y(0.2);
    let q1 = quat_from_rotation_y(0.5);
    let q2 = quat_from_rotation_y(0.9);
    // Deliberately flip q1, scale q2 by 2.0 with a -0.0 lane.
    let mut seq = vec![
        Quat::from_xyzw(-0.0, q0.y, -0.0, q0.w),
        Quat::from_xyzw(-q1.x, -q1.y, -q1.z, -q1.w),
        Quat::from_xyzw(q2.x * 2.0, q2.y * 2.0, -0.0, q2.w * 2.0),
    ];
    let orig_angles: Vec<Quat> = vec![q0, q1, q2];
    enforce_hemisphere_continuity(&mut seq).unwrap();

    for i in 0..seq.len() {
        assert_quat_close(seq[i], orig_angles[i], 1e-5, "rotation preserved");
        for lane in [seq[i].x, seq[i].y, seq[i].z, seq[i].w] {
            assert_ne!(lane.to_bits(), (-0.0_f32).to_bits(), "no -0.0 lanes");
        }
        if i > 0 {
            assert!(
                dot4(seq[i - 1], seq[i]) >= 0.0,
                "adjacent pair ({}, {}) must stay in same hemisphere",
                i - 1,
                i
            );
        }
    }

    // Atomic error on NaN / Inf / zero at index > 0 leaves buffer bit-exact untouched.
    for bad in [
        Quat::from_xyzw(f32::NAN, 0.0, 0.0, 1.0),
        Quat::from_xyzw(0.0, f32::INFINITY, 0.0, 1.0),
        Quat::from_xyzw(0.0, 0.0, 0.0, 0.0),
    ] {
        let mut buf = vec![Quat::from_xyzw(-q0.x, -q0.y, -q0.z, -q0.w), bad];
        let snap: Vec<[u32; 4]> = buf
            .iter()
            .map(|q| [q.x.to_bits(), q.y.to_bits(), q.z.to_bits(), q.w.to_bits()])
            .collect();
        let err = enforce_hemisphere_continuity(&mut buf).unwrap_err();
        assert_eq!(err.code, "E-ANIM");
        let after: Vec<[u32; 4]> = buf
            .iter()
            .map(|q| [q.x.to_bits(), q.y.to_bits(), q.z.to_bits(), q.w.to_bits()])
            .collect();
        assert_eq!(after, snap, "buffer must be bit-for-bit untouched on error");
    }
}

#[test]
fn match_bone_names_handles_mixamo_valvebiped_sides_overrides_and_ties() {
    let mixamo = build_mixamo_biped("mixamo", 1.0);
    let biped = Skeleton::humanoid_biped("biped");

    let report = match_bone_names(&mixamo, &biped, &BoneMatchConfig::default()).unwrap();
    assert!(report.ambiguous_ties.is_empty());
    assert_eq!(report.map.len(), 17);

    let mapped_name = |src: &str| {
        let s = mixamo.bone_index(src).unwrap() as u16;
        let t = report.map[&s] as usize;
        biped.bones()[t].name.as_str()
    };
    assert_eq!(mapped_name("mixamorig:Hips"), "pelvis");
    assert_eq!(mapped_name("mixamorig:LeftArm"), "upper_arm_l");
    assert_eq!(mapped_name("mixamorig:RightArm"), "upper_arm_r");
    assert_eq!(mapped_name("mixamorig:LeftForeArm"), "forearm_l");
    assert_eq!(mapped_name("mixamorig:RightForeArm"), "forearm_r");
    assert_eq!(mapped_name("mixamorig:LeftHand"), "hand_l");
    assert_eq!(mapped_name("mixamorig:RightHand"), "hand_r");
    assert_eq!(mapped_name("mixamorig:LeftUpLeg"), "thigh_l");
    assert_eq!(mapped_name("mixamorig:RightUpLeg"), "thigh_r");
    assert_eq!(mapped_name("mixamorig:LeftLeg"), "shin_l");
    assert_eq!(mapped_name("mixamorig:RightLeg"), "shin_r");
    assert_eq!(mapped_name("mixamorig:LeftFoot"), "foot_l");
    assert_eq!(mapped_name("mixamorig:RightFoot"), "foot_r");
    assert_eq!(report.unmatched_target, vec![0]); // `root` has no Mixamo partner

    // Strict bilateral isolation + ValveBiped + chained prefixes + Unicode safety.
    let src_side = Skeleton::new(
        "side_src",
        vec![
            Bone::new("ValveBiped.Bip01_L_UpperArm", None, Trs::IDENTITY),
            Bone::new("Armature|DEF_jnt_RightHand", Some(0), Trs::IDENTITY),
            Bone::new("LeftArm_é", Some(0), Trs::IDENTITY),
        ],
    )
    .unwrap();
    let tgt_side = Skeleton::new(
        "side_tgt",
        vec![
            Bone::new("upper_arm_r", None, Trs::IDENTITY),
            Bone::new("hand_l", Some(0), Trs::IDENTITY),
            Bone::new("upper_arm_l", Some(0), Trs::IDENTITY),
            Bone::new("hand_r", Some(0), Trs::IDENTITY),
        ],
    )
    .unwrap();
    let side_rep = match_bone_names(&src_side, &tgt_side, &BoneMatchConfig::default()).unwrap();
    assert_eq!(side_rep.map.get(&0), Some(&2)); // L_UpperArm -> upper_arm_l (never _r)
    assert_eq!(side_rep.map.get(&1), Some(&3)); // RightHand -> hand_r (never _l)
    assert!(!side_rep.map.contains_key(&2)); // LeftArm_é didn't match right arm

    // Ambiguous tie detection and deterministic tie-breaking by target_name.
    let src_tie = Skeleton::new("tie_src", vec![Bone::new("spine", None, Trs::IDENTITY)]).unwrap();
    let tgt_tie = Skeleton::new(
        "tie_tgt",
        vec![
            Bone::new("spine_b", None, Trs::IDENTITY),
            Bone::new("spine_a", Some(0), Trs::IDENTITY),
        ],
    )
    .unwrap();
    let tie_rep = match_bone_names(&src_tie, &tgt_tie, &BoneMatchConfig::default()).unwrap();
    assert_eq!(tie_rep.map.get(&0), Some(&1)); // "spine_a" < "spine_b" lexicographically
    assert_eq!(tie_rep.ambiguous_ties.len(), 1);
    assert_eq!(tie_rep.ambiguous_ties[0].chosen_target, 1);
    assert_eq!(tie_rep.ambiguous_ties[0].tied_targets, vec![0, 1]);

    let reject_err = match_bone_names(
        &src_tie,
        &tgt_tie,
        &BoneMatchConfig {
            reject_ambiguous: true,
            ..Default::default()
        },
    )
    .unwrap_err();
    assert_eq!(reject_err.code, "E-ANIM");

    // Explicit override resolves tie cleanly.
    let mut explicit_map = BTreeMap::new();
    explicit_map.insert("spine".into(), "spine_b".into());
    let override_rep = match_bone_names(
        &src_tie,
        &tgt_tie,
        &BoneMatchConfig {
            explicit_map,
            reject_ambiguous: true,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(override_rep.map.get(&0), Some(&0));
    assert!(override_rep.ambiguous_ties.is_empty());

    // Invalid configs return E-ANIM.
    assert_eq!(
        match_bone_names(
            &src_tie,
            &tgt_tie,
            &BoneMatchConfig {
                min_score: 0,
                ..Default::default()
            }
        )
        .unwrap_err()
        .code,
        "E-ANIM"
    );
    assert_eq!(
        match_bone_names(
            &src_tie,
            &tgt_tie,
            &BoneMatchConfig {
                min_score: 10_001,
                ..Default::default()
            }
        )
        .unwrap_err()
        .code,
        "E-ANIM"
    );
}

#[test]
fn retarget_preserves_bind_pose_and_identical_rig_parity() {
    let biped = Skeleton::humanoid_biped("biped");
    let mixamo = build_mixamo_biped("mixamo", 1.25);

    // 1. Cross-rig bind pose -> exact target bind pose.
    let adapter = RetargetAdapter::new(&mixamo, &biped, &RetargetConfig::default()).unwrap();
    let (tgt_local, tgt_model) = adapter
        .retarget_local_pose(&mixamo.bind_local_pose())
        .unwrap();
    for (i, bone) in biped.bones().iter().enumerate() {
        assert_vec_close(
            tgt_local.bones[i].translation,
            bone.bind_local.translation,
            1e-5,
            "bind local translation",
        );
        assert_quat_close(
            tgt_local.bones[i].rotation,
            bone.bind_local.rotation,
            1e-5,
            "bind local rotation",
        );
        assert_vec_close(
            tgt_model.bones[i].translation,
            biped.bind_model()[i].translation,
            1e-5,
            "bind model translation",
        );
    }

    // 2. Identical rig arbitrary pose parity.
    let same_adapter = RetargetAdapter::new(
        &biped,
        &biped,
        &RetargetConfig {
            root_translation_bone: Some("pelvis".into()),
            ..Default::default()
        },
    )
    .unwrap();
    let mut posed = biped.bind_local_pose();
    posed.bones[1].translation += Vec3::new(0.25, 0.12, -0.30);
    posed.bones[1].rotation = quat_from_rotation_y(0.4);
    posed.bones[6].rotation = quat_mul(quat_from_rotation_z(0.6), quat_from_rotation_x(-0.3));
    posed.bones[7].rotation = quat_from_rotation_x(0.8);
    posed.bones[12].rotation = quat_from_rotation_x(-0.45);
    posed.bones[13].rotation = quat_from_rotation_x(0.75);

    let (rt_local, rt_model) = same_adapter.retarget_local_pose(&posed).unwrap();
    let mut orig_model = ModelPose::default();
    biped.eval_model_pose(&posed, &mut orig_model);
    for i in 0..biped.bone_count() {
        assert_quat_close(
            rt_local.bones[i].rotation,
            posed.bones[i].rotation,
            1e-4,
            "same rig local rot",
        );
        assert_vec_close(
            rt_model.bones[i].translation,
            orig_model.bones[i].translation,
            1e-4,
            "same rig model pos",
        );
    }
}

#[test]
fn retarget_tpose_apose_and_relaxed_arms_have_zero_spurious_roll() {
    let t_dir = Vec3::X;
    let a_dir = Vec3::new(0.707_106_77, -0.707_106_77, 0.0);
    let r_dir = Vec3::NEG_Y;

    let src_t = build_arm_rig("src_t", t_dir, 0.30, 0.25, Quat::IDENTITY);
    let tgt_a = build_arm_rig("tgt_a", a_dir, 0.36, 0.30, Quat::IDENTITY);
    let tgt_r = build_arm_rig("tgt_r", r_dir, 0.42, 0.34, Quat::IDENTITY);
    let tgt_r_rotbind = build_arm_rig(
        "tgt_r_rotbind",
        r_dir,
        0.42,
        0.34,
        quat_mul(quat_from_rotation_y(1.1), quat_from_rotation_z(-0.5)),
    );

    let ad_t_to_a = RetargetAdapter::new(&src_t, &tgt_a, &RetargetConfig::default()).unwrap();
    let ad_t_to_r = RetargetAdapter::new(&src_t, &tgt_r, &RetargetConfig::default()).unwrap();
    let ad_t_to_r_rot =
        RetargetAdapter::new(&src_t, &tgt_r_rotbind, &RetargetConfig::default()).unwrap();

    // Case A: Pure axial twist (+50 deg around T-pose +X arm axis).
    // On A-pose and relaxed rigs, the upper arm must rotate purely around its OWN longitudinal axis
    // (forearm world position unchanged, and a forward reference vector rotates by +50 deg around tgt_dir).
    let twist_angle = 50.0_f32.to_radians();
    let mut pose_twist = src_t.bind_local_pose();
    pose_twist.bones[2].rotation = quat_from_axis_angle(t_dir, twist_angle);

    for (adapter, tgt_dir, label) in [
        (&ad_t_to_a, a_dir, "T->A axial twist"),
        (&ad_t_to_r, r_dir, "T->Relaxed axial twist"),
        (&ad_t_to_r_rot, r_dir, "T->Relaxed(rotbind) axial twist"),
    ] {
        let (_, m) = adapter.retarget_local_pose(&pose_twist).unwrap();
        let shoulder = m.bones[2].translation;
        let elbow = m.bones[3].translation;
        let dir_after = (elbow - shoulder).normalize();
        assert_vec_close(dir_after, tgt_dir, 1e-4, label);

        // Compare model delta rotation against expected pure twist around tgt_dir.
        let r_tb = adapter.target().bind_model()[2].rotation;
        let d_t = quat_mul(
            m.bones[2].rotation,
            Quat::from_xyzw(-r_tb.x, -r_tb.y, -r_tb.z, r_tb.w),
        );
        let expected_twist = quat_from_axis_angle(tgt_dir, twist_angle);
        assert_quat_close(d_t, expected_twist, 1e-4, label);
    }

    // Case B: Coronal swing (+35 deg around +Z in XY plane).
    // Must stay a pure +35 deg rotation around +Z on BOTH A-pose and relaxed targets (no 90 deg roll jump!).
    let swing_z = 35.0_f32.to_radians();
    let mut pose_swing = src_t.bind_local_pose();
    pose_swing.bones[2].rotation = quat_from_rotation_z(swing_z);

    for (adapter, tgt_dir, label) in [
        (&ad_t_to_a, a_dir, "T->A coronal swing"),
        (&ad_t_to_r, r_dir, "T->Relaxed coronal swing"),
        (&ad_t_to_r_rot, r_dir, "T->Relaxed(rotbind) coronal swing"),
    ] {
        let (_, m) = adapter.retarget_local_pose(&pose_swing).unwrap();
        let expected_dir = quat_rotate_vec3(quat_from_rotation_z(swing_z), tgt_dir);
        let actual_dir = (m.bones[3].translation - m.bones[2].translation).normalize();
        assert_vec_close(actual_dir, expected_dir, 1e-4, label);
    }

    // Case C: Forward reach toward +Z (rotate T-pose +X arm by -40 deg around +Y -> moves toward +Z).
    // On relaxed (-Y) target, forward reach toward +Z is a +40 deg rotation around -X!
    let fwd_angle = 40.0_f32.to_radians();
    let mut pose_fwd = src_t.bind_local_pose();
    pose_fwd.bones[2].rotation = quat_from_rotation_y(-fwd_angle);
    let (_, m_r) = ad_t_to_r.retarget_local_pose(&pose_fwd).unwrap();
    let actual_r_dir = (m_r.bones[3].translation - m_r.bones[2].translation).normalize();
    let expected_r_dir = Vec3::new(0.0, -dmath::cos(fwd_angle), dmath::sin(fwd_angle));
    assert_vec_close(
        actual_r_dir,
        expected_r_dir,
        1e-4,
        "T->Relaxed forward reach",
    );

    // Non-identity bind rotation rig must produce identical world elbow/hand positions as zero-rot bind rig!
    let (_, m_r_rot) = ad_t_to_r_rot.retarget_local_pose(&pose_fwd).unwrap();
    assert_vec_close(
        m_r_rot.bones[3].translation,
        m_r.bones[3].translation,
        1e-4,
        "rotbind elbow parity",
    );
    assert_vec_close(
        m_r_rot.bones[4].translation,
        m_r.bones[4].translation,
        1e-4,
        "rotbind hand parity",
    );
}

#[test]
fn retarget_wide_hip_pelvis_does_not_flip_and_preserves_lengths_and_unmapped_bones() {
    let source = Skeleton::humanoid_biped("source");
    // Wide-hipped target with extra unmapped cape/finger bones and longer limbs.
    // Note thighs at (±0.12, -0.12, 0) make sum(unit_child_dirs).y < 0, exercising the R_bar coherence guard!
    let target = Skeleton::new(
        "wide_target",
        vec![
            Bone::new("root", None, Trs::IDENTITY),
            Bone::new(
                "pelvis",
                Some(0),
                Trs::from_translation(Vec3::new(0.0, 1.90, 0.0)),
            ),
            Bone::new(
                "spine",
                Some(1),
                Trs::from_translation(Vec3::new(0.0, 0.30, 0.0)),
            ),
            Bone::new(
                "thigh_l",
                Some(1),
                Trs::from_translation(Vec3::new(0.12, -0.12, 0.0)),
            ),
            Bone::new(
                "shin_l",
                Some(3),
                Trs::from_translation(Vec3::new(0.0, -0.80, 0.0)),
            ),
            Bone::new(
                "thigh_r",
                Some(1),
                Trs::from_translation(Vec3::new(-0.12, -0.12, 0.0)),
            ),
            Bone::new(
                "shin_r",
                Some(5),
                Trs::from_translation(Vec3::new(0.0, -0.80, 0.0)),
            ),
            // Unmapped extra bone with non-trivial bind rotation/translation.
            Bone::new(
                "cape_tail",
                Some(2),
                Trs::from_tr(Vec3::new(0.0, -0.15, -0.20), quat_from_rotation_x(0.35)),
            ),
        ],
    )
    .unwrap();

    let adapter = RetargetAdapter::new(
        &source,
        &target,
        &RetargetConfig {
            root_translation_bone: Some("pelvis".into()),
            ..Default::default()
        },
    )
    .unwrap();
    // Auto root scale = 1.90 / 0.95 = 2.0.
    assert!((adapter.root_translation_scale() - 2.0).abs() < 1e-5);

    let mut src_pose = source.bind_local_pose();
    // Rotate root by 90 deg yaw and jump pelvis +0.20m up and +0.10m forward (+Z), pitching pelvis forward +20 deg.
    src_pose.bones[0].rotation = quat_from_rotation_y(core::f32::consts::FRAC_PI_2);
    src_pose.bones[1].translation += Vec3::new(0.0, 0.20, 0.10);
    src_pose.bones[1].rotation = quat_from_rotation_x(20.0_f32.to_radians());
    src_pose.bones[12].rotation = quat_from_rotation_x(-30.0_f32.to_radians());

    let (tgt_local, tgt_model) = adapter.retarget_local_pose(&src_pose).unwrap();
    let mut src_model = ModelPose::default();
    source.eval_model_pose(&src_pose, &mut src_model);

    // Pelvis orientation must match source model pelvis orientation (NOT flipped 180 deg!).
    assert_quat_close(
        tgt_model.bones[1].rotation,
        src_model.bones[1].rotation,
        1e-4,
        "wide-hip pelvis must not flip",
    );

    // Pelvis model delta must be exact 2.0x of source model delta (including root yaw!).
    let src_delta = src_model.bones[1].translation - source.bind_model()[1].translation;
    let tgt_delta = tgt_model.bones[1].translation - target.bind_model()[1].translation;
    assert_vec_close(tgt_delta, src_delta * 2.0, 1e-4, "proportional root jump");

    // Unmapped bone stays strictly at bind local transform.
    let cape_idx = target.bone_index("cape_tail").unwrap();
    assert_eq!(
        tgt_local.bones[cape_idx],
        target.bones()[cape_idx].bind_local.canonicalized()
    );

    // Every non-root bone strictly preserves its target bind segment length.
    for (i, bone) in target.bones().iter().enumerate() {
        if let Some(p) = bone.parent
            && i != 1
        {
            let expected_len = vec_dist(
                target.bind_model()[i].translation,
                target.bind_model()[p as usize].translation,
            );
            let actual_len = vec_dist(
                tgt_model.bones[i].translation,
                tgt_model.bones[p as usize].translation,
            );
            assert!(
                (actual_len - expected_len).abs() < 1e-4,
                "bone `{}` length drifted: {actual_len} vs {expected_len}",
                bone.name
            );
        }
    }
}

#[test]
fn retarget_clip_resamples_preserves_markers_remaps_root_and_handles_full_spin() {
    let mixamo = build_mixamo_biped("mixamo", 1.0);
    let biped = Skeleton::humanoid_biped("biped");
    let adapter = RetargetAdapter::new(
        &mixamo,
        &biped,
        &RetargetConfig {
            root_translation_bone: Some("pelvis".into()),
            root_translation_scale: Some(1.5),
            ..Default::default()
        },
    )
    .unwrap();

    // Full 360 deg spin on hips + vertical hop + arm raise + timed markers.
    let clip = AnimClip::new(
        "spin_hop",
        1.0,
        Some("mixamorig:Hips".into()),
        vec![
            BoneTrack::new("mixamorig:Hips")
                .with_translations(vec![
                    Keyframe::new(0.0, Vec3::new(0.0, 0.95, 0.0)),
                    Keyframe::new(0.5, Vec3::new(0.4, 1.25, 0.6)),
                    Keyframe::new(1.0, Vec3::new(0.8, 0.95, 1.2)),
                ])
                .with_rotations(vec![
                    Keyframe::new(0.0, quat_from_rotation_y(0.0)),
                    Keyframe::new(0.25, quat_from_rotation_y(core::f32::consts::FRAC_PI_2)),
                    Keyframe::new(0.5, quat_from_rotation_y(core::f32::consts::PI)),
                    Keyframe::new(0.75, quat_from_rotation_y(1.5 * core::f32::consts::PI)),
                    Keyframe::new(1.0, quat_from_rotation_y(core::f32::consts::TAU)),
                ]),
            BoneTrack::new("mixamorig:LeftArm").with_rotations(vec![
                Keyframe::new(0.0, Quat::IDENTITY),
                Keyframe::new(0.5, quat_from_rotation_z(0.6)),
                Keyframe::new(1.0, Quat::IDENTITY),
            ]),
        ],
        vec![
            AnimMarker::new(0.25, "takeoff"),
            AnimMarker::new(0.75, "land"),
        ],
    )
    .unwrap();

    // 1. Union timestamps + auto root_bone remap.
    let out_union = adapter
        .retarget_clip(&clip, &RetargetClipConfig::default())
        .unwrap();
    assert_eq!(out_union.name(), "spin_hop");
    assert_eq!(out_union.root_bone(), Some("pelvis"));
    assert_eq!(out_union.markers(), clip.markers());
    assert_eq!(out_union.tracks()[0].rotations.len(), 5);

    // Sample at t=0.5: pelvis height delta = +0.30 * 1.5 = +0.45 -> y = 0.95 + 0.45 = 1.40.
    let mut sample_local = biped.bind_local_pose();
    out_union.sample_into(&biped, 0.5, false, &mut sample_local);
    let pelvis_idx = biped.bone_index("pelvis").unwrap();
    assert!((sample_local.bones[pelvis_idx].translation.y - 1.40).abs() < 1e-4);
    assert_quat_close(
        sample_local.bones[pelvis_idx].rotation,
        quat_from_rotation_y(core::f32::consts::PI),
        1e-4,
        "midpoint 180 deg spin",
    );

    // 2. Fixed sample_hz + strip_root_xz.
    let out_hz = adapter
        .retarget_clip(
            &clip,
            &RetargetClipConfig {
                name: Some("spin_hop_inplace".into()),
                sample_hz: Some(20.0),
                root_bone: Some("pelvis".into()),
                strip_root_xz: true,
            },
        )
        .unwrap();
    assert_eq!(out_hz.name(), "spin_hop_inplace");
    assert_eq!(out_hz.tracks()[0].rotations.len(), 21);
    out_hz.sample_into(&biped, 0.5, false, &mut sample_local);
    assert!(sample_local.bones[pelvis_idx].translation.x.abs() < 1e-4);
    assert!(sample_local.bones[pelvis_idx].translation.z.abs() < 1e-4);
    assert!((sample_local.bones[pelvis_idx].translation.y - 1.40).abs() < 1e-4);

    // 3. Minimum-duration clip preserves both 0.0 and MIN_CLIP_DURATION.
    let tiny = AnimClip::new(
        "tiny",
        MIN_CLIP_DURATION,
        None,
        vec![
            BoneTrack::new("mixamorig:Hips")
                .with_rotations(vec![Keyframe::new(0.0, Quat::IDENTITY)]),
        ],
        vec![],
    )
    .unwrap();
    let out_tiny = adapter
        .retarget_clip(&tiny, &RetargetClipConfig::default())
        .unwrap();
    let keys = &out_tiny.tracks()[0].rotations;
    assert_eq!(keys.len(), 2);
    assert_eq!(keys[0].time, 0.0);
    assert_eq!(keys[1].time, MIN_CLIP_DURATION);

    // 4. Unknown explicit root_bone or invalid sample_hz returns E-ANIM.
    assert_eq!(
        adapter
            .retarget_clip(
                &clip,
                &RetargetClipConfig {
                    root_bone: Some("nonexistent".into()),
                    ..Default::default()
                }
            )
            .unwrap_err()
            .code,
        "E-ANIM"
    );
    assert_eq!(
        adapter
            .retarget_clip(
                &clip,
                &RetargetClipConfig {
                    sample_hz: Some(0.5),
                    ..Default::default()
                }
            )
            .unwrap_err()
            .code,
        "E-ANIM"
    );
}

#[test]
fn retarget_validates_scales_hints_and_keeps_outputs_atomic_on_error() {
    let biped = Skeleton::humanoid_biped("biped");

    // Uniform 0.01 root scale (cm-to-m rig) is valid.
    let uniform_cm = Skeleton::new(
        "cm_rig",
        vec![
            Bone::new(
                "root",
                None,
                Trs {
                    translation: Vec3::ZERO,
                    rotation: Quat::IDENTITY,
                    scale: Vec3::splat(0.01),
                },
            ),
            Bone::new(
                "pelvis",
                Some(0),
                Trs::from_translation(Vec3::new(0.0, 95.0, 0.0)),
            ),
        ],
    )
    .unwrap();
    assert!(RetargetAdapter::new(&uniform_cm, &biped, &RetargetConfig::default()).is_ok());

    // Non-uniform local scale rejected.
    let non_uniform = Skeleton::new(
        "bad_scale",
        vec![Bone::new(
            "root",
            None,
            Trs {
                translation: Vec3::ZERO,
                rotation: Quat::IDENTITY,
                scale: Vec3::new(1.0, 1.05, 1.0),
            },
        )],
    )
    .unwrap();
    assert_eq!(
        RetargetAdapter::new(&non_uniform, &biped, &RetargetConfig::default())
            .unwrap_err()
            .code,
        "E-ANIM"
    );

    // Collinear default hints rejected.
    assert_eq!(
        RetargetAdapter::new(
            &biped,
            &biped,
            &RetargetConfig {
                default_up_hint: Vec3::Y,
                default_fwd_hint: Vec3::NEG_Y,
                ..Default::default()
            }
        )
        .unwrap_err()
        .code,
        "E-ANIM"
    );

    // Collinear per-bone BoneFrameHint rejected.
    let mut bad_hints = BTreeMap::new();
    bad_hints.insert(
        "pelvis".into(),
        BoneFrameHint {
            primary_dir: Vec3::Z,
            up_hint: Vec3::NEG_Z,
            fwd_hint: Vec3::Z,
        },
    );
    assert_eq!(
        RetargetAdapter::new(
            &biped,
            &biped,
            &RetargetConfig {
                source_frame_hints: bad_hints,
                ..Default::default()
            }
        )
        .unwrap_err()
        .code,
        "E-ANIM"
    );

    // Unknown frame hint bone, unknown root_translation_bone, 0 matched bones -> E-ANIM.
    let mut unknown_hint = BTreeMap::new();
    unknown_hint.insert("ghost".into(), BoneFrameHint::with_default_axes(Vec3::Y));
    assert_eq!(
        RetargetAdapter::new(
            &biped,
            &biped,
            &RetargetConfig {
                target_frame_hints: unknown_hint,
                ..Default::default()
            }
        )
        .unwrap_err()
        .code,
        "E-ANIM"
    );
    assert_eq!(
        RetargetAdapter::new(
            &biped,
            &biped,
            &RetargetConfig {
                root_translation_bone: Some("ghost".into()),
                ..Default::default()
            }
        )
        .unwrap_err()
        .code,
        "E-ANIM"
    );
    assert_eq!(
        RetargetAdapter::new(
            &biped,
            &biped,
            &RetargetConfig {
                auto_match: false,
                ..Default::default()
            }
        )
        .unwrap_err()
        .code,
        "E-ANIM"
    );

    // Atomic preservation of caller output buffers on bad source pose at bone i > 0.
    let adapter = RetargetAdapter::new(&biped, &biped, &RetargetConfig::default()).unwrap();
    let sentinel_local = LocalPose {
        bones: vec![Trs::from_translation(Vec3::new(7.0, 8.0, 9.0))],
    };
    let sentinel_model = ModelPose {
        bones: vec![Trs::from_translation(Vec3::new(1.0, 2.0, 3.0))],
    };
    let mut out_local = sentinel_local.clone();
    let mut out_model = sentinel_model.clone();

    let mut bad_pose = biped.bind_local_pose();
    bad_pose.bones[6].rotation = Quat::from_xyzw(f32::NAN, 0.0, 0.0, 1.0);
    assert_eq!(
        adapter
            .retarget_local_pose_into(&bad_pose, &mut out_local, &mut out_model)
            .unwrap_err()
            .code,
        "E-ANIM"
    );
    assert_eq!(out_local, sentinel_local);
    assert_eq!(out_model, sentinel_model);

    let mut bad_model = ModelPose {
        bones: biped.bind_model().to_vec(),
    };
    bad_model.bones[5].rotation = Quat::from_xyzw(0.0, 0.0, 0.0, 0.0);
    assert_eq!(
        adapter
            .retarget_model_pose_into(&bad_model, &mut out_local, &mut out_model)
            .unwrap_err()
            .code,
        "E-ANIM"
    );
    assert_eq!(out_local, sentinel_local);
    assert_eq!(out_model, sentinel_model);
}

#[test]
fn match_bone_names_pass1_regressions_conflicting_sides_n_to_1_ties_and_compounds() {
    // 1. Conflicting bilateral side tokens cannot alias Left, Right, or un-sided bones.
    let src_conflict = Skeleton::new(
        "conflict_src",
        vec![
            Bone::new("left_right_hand", None, Trs::IDENTITY),
            Bone::new("l_hand_r", Some(0), Trs::IDENTITY),
            Bone::new("right_left_hand", Some(0), Trs::IDENTITY),
        ],
    )
    .unwrap();
    let tgt_hands = Skeleton::new(
        "hands_tgt",
        vec![
            Bone::new("hand_l", None, Trs::IDENTITY),
            Bone::new("hand_r", Some(0), Trs::IDENTITY),
            Bone::new("hand", Some(0), Trs::IDENTITY),
        ],
    )
    .unwrap();
    let conf_rep =
        match_bone_names(&src_conflict, &tgt_hands, &BoneMatchConfig::default()).unwrap();
    assert!(
        conf_rep.map.is_empty(),
        "conflicting left/right bone names must not match hand_l/hand_r/hand, got {:?}",
        conf_rep.map
    );

    // 2. N-source -> 1-target tie is detected symmetrically and rejected when reject_ambiguous=true.
    let src_multi = Skeleton::new(
        "multi_src",
        vec![
            Bone::new("spine_01", None, Trs::IDENTITY),
            Bone::new("spine_02", Some(0), Trs::IDENTITY),
        ],
    )
    .unwrap();
    let tgt_one = Skeleton::new("one_tgt", vec![Bone::new("spine", None, Trs::IDENTITY)]).unwrap();
    let multi_rep = match_bone_names(&src_multi, &tgt_one, &BoneMatchConfig::default()).unwrap();
    assert_eq!(multi_rep.ambiguous_ties.len(), 1);
    assert_eq!(multi_rep.ambiguous_ties[0].tied_sources, vec![0, 1]);
    assert_eq!(multi_rep.ambiguous_ties[0].tied_targets, vec![0]);
    assert_eq!(
        match_bone_names(
            &src_multi,
            &tgt_one,
            &BoneMatchConfig {
                reject_ambiguous: true,
                ..Default::default()
            }
        )
        .unwrap_err()
        .code,
        "E-ANIM"
    );

    // 3. Default min_score=1_200 blocks 50%-Dice finger bones from stealing `hand_l`.
    let src_finger = Skeleton::new(
        "finger_src",
        vec![Bone::new("LeftHandIndex1", None, Trs::IDENTITY)],
    )
    .unwrap();
    let tgt_hand =
        Skeleton::new("hand_tgt", vec![Bone::new("hand_l", None, Trs::IDENTITY)]).unwrap();
    let finger_rep = match_bone_names(&src_finger, &tgt_hand, &BoneMatchConfig::default()).unwrap();
    assert!(finger_rep.map.is_empty());

    // 4. Numbered Mixamo prefixes + 2-token compound synonyms (`ToeBase`, `UpperChest`).
    let src_mix = Skeleton::new(
        "mix9_src",
        vec![
            Bone::new("mixamorig9:Hips", None, Trs::IDENTITY),
            Bone::new("mixamorig9:LeftToeBase", Some(0), Trs::IDENTITY),
            Bone::new("mixamorig12:UpperChest", Some(0), Trs::IDENTITY),
            Bone::new("mixamorig9", Some(0), Trs::IDENTITY),
        ],
    )
    .unwrap();
    let tgt_mix = Skeleton::new(
        "mix9_tgt",
        vec![
            Bone::new("pelvis", None, Trs::IDENTITY),
            Bone::new("base_l", Some(0), Trs::IDENTITY),
            Bone::new("toe_l", Some(0), Trs::IDENTITY),
            Bone::new("upper_lip", Some(0), Trs::IDENTITY),
            Bone::new("chest", Some(0), Trs::IDENTITY),
        ],
    )
    .unwrap();
    let mix_rep = match_bone_names(
        &src_mix,
        &tgt_mix,
        &BoneMatchConfig {
            reject_ambiguous: true,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(mix_rep.map.get(&0), Some(&0)); // mixamorig9:Hips -> pelvis
    assert_eq!(mix_rep.map.get(&1), Some(&2)); // mixamorig9:LeftToeBase -> toe_l (not base_l)
    assert_eq!(mix_rep.map.get(&2), Some(&4)); // mixamorig12:UpperChest -> chest (not upper_lip)
    assert!(!mix_rep.map.contains_key(&3)); // bare `mixamorig9` stays unmapped
}

#[test]
fn retarget_handles_differing_intermediate_parent_hierarchies() {
    // Source has an extra animated intermediate bone `spine_extra` between `pelvis` and `chest`.
    let source = Skeleton::new(
        "src_hier",
        vec![
            Bone::new(
                "pelvis",
                None,
                Trs::from_translation(Vec3::new(0.0, 1.0, 0.0)),
            ),
            Bone::new(
                "spine_extra",
                Some(0),
                Trs::from_translation(Vec3::new(0.0, 0.2, 0.0)),
            ),
            Bone::new(
                "chest",
                Some(1),
                Trs::from_translation(Vec3::new(0.0, 0.2, 0.0)),
            ),
            Bone::new(
                "neck",
                Some(2),
                Trs::from_translation(Vec3::new(0.0, 0.18, 0.0)),
            ),
            Bone::new(
                "upper_arm_l",
                Some(2),
                Trs::from_translation(Vec3::new(0.2, 0.1, 0.0)),
            ),
            Bone::new(
                "forearm_l",
                Some(4),
                Trs::from_translation(Vec3::new(0.3, 0.0, 0.0)),
            ),
            Bone::new(
                "upper_arm_r",
                Some(2),
                Trs::from_translation(Vec3::new(-0.2, 0.1, 0.0)),
            ),
        ],
    )
    .unwrap();

    // Target skips `spine_extra` AND inserts an unmapped rotated intermediate `clavicle_l` above `upper_arm_l`.
    let clav_rot = quat_from_rotation_z(25.0_f32.to_radians());
    let inv_clav = Quat::from_xyzw(-clav_rot.x, -clav_rot.y, -clav_rot.z, clav_rot.w);
    let target = Skeleton::new(
        "tgt_hier",
        vec![
            Bone::new(
                "pelvis",
                None,
                Trs::from_translation(Vec3::new(0.0, 1.0, 0.0)),
            ),
            Bone::new(
                "chest",
                Some(0),
                Trs::from_translation(Vec3::new(0.0, 0.4, 0.0)),
            ),
            Bone::new(
                "neck",
                Some(1),
                Trs::from_translation(Vec3::new(0.0, 0.18, 0.0)),
            ),
            Bone::new(
                "clavicle_l",
                Some(1),
                Trs::from_tr(Vec3::new(0.1, 0.1, 0.0), clav_rot),
            ),
            Bone::new(
                "upper_arm_l",
                Some(3),
                Trs::from_tr(
                    quat_rotate_vec3(inv_clav, Vec3::new(0.1, 0.0, 0.0)),
                    inv_clav,
                ),
            ),
            Bone::new(
                "forearm_l",
                Some(4),
                Trs::from_translation(Vec3::new(0.35, 0.0, 0.0)),
            ),
            Bone::new(
                "upper_arm_r",
                Some(1),
                Trs::from_translation(Vec3::new(-0.1, 0.1, 0.0)),
            ),
        ],
    )
    .unwrap();

    let adapter = RetargetAdapter::new(&source, &target, &RetargetConfig::default()).unwrap();
    let mut src_local = source.bind_local_pose();
    // Animate the unmapped intermediate `spine_extra` AND `upper_arm_l`.
    src_local.bones[1].rotation = quat_from_rotation_y(0.45);
    src_local.bones[4].rotation = quat_from_rotation_z(0.55);

    let (tgt_local, tgt_model) = adapter.retarget_local_pose(&src_local).unwrap();
    let mut src_model = ModelPose::default();
    source.eval_model_pose(&src_local, &mut src_model);

    // Unmapped intermediate `clavicle_l` stays strictly at bind local.
    assert_eq!(
        tgt_local.bones[3],
        target.bones()[3].bind_local.canonicalized()
    );
    // Target `chest` and `upper_arm_l` match source model-space orientations identically despite both hierarchies differing!
    assert_quat_close(
        tgt_model.bones[1].rotation,
        src_model.bones[2].rotation,
        1e-4,
        "chest model rot",
    );
    assert_quat_close(
        tgt_model.bones[4].rotation,
        src_model.bones[4].rotation,
        1e-4,
        "upper_arm_l model rot across unmapped clavicle",
    );
}

#[test]
fn retarget_fwd_fallback_extreme_hints_scaled_root_and_limits() {
    // 1. Bone pointing along +Z (collinear with default fwd_hint=+Z) falls back cleanly to up_hint=+Y.
    let z_rig = Skeleton::new(
        "z_rig",
        vec![
            Bone::new("root", None, Trs::IDENTITY),
            Bone::new(
                "tail",
                Some(0),
                Trs::from_translation(Vec3::new(0.0, 0.0, 0.5)),
            ),
            Bone::new(
                "tip",
                Some(1),
                Trs::from_translation(Vec3::new(0.0, 0.0, 0.5)),
            ),
        ],
    )
    .unwrap();
    let z_adapter = RetargetAdapter::new(&z_rig, &z_rig, &RetargetConfig::default()).unwrap();
    let mut z_pose = z_rig.bind_local_pose();
    z_pose.bones[1].rotation = quat_from_rotation_x(-0.4);
    let (z_out, _) = z_adapter.retarget_local_pose(&z_pose).unwrap();
    assert_quat_close(
        z_out.bones[1].rotation,
        z_pose.bones[1].rotation,
        1e-4,
        "+Z fallback",
    );

    // 2. Extreme finite BoneFrameHint magnitudes (1e30, 1e-29 pass; 1e-30 rejected).
    for (mag, should_pass) in [(1e30_f32, true), (1e-29_f32, true), (1e-30_f32, false)] {
        let mut hints = BTreeMap::new();
        hints.insert(
            "tail".into(),
            BoneFrameHint::with_default_axes(Vec3::new(mag, 0.0, 0.0)),
        );
        let res = RetargetAdapter::new(
            &z_rig,
            &z_rig,
            &RetargetConfig {
                source_frame_hints: hints,
                ..Default::default()
            },
        );
        assert_eq!(res.is_ok(), should_pass, "mag={mag}");
    }

    // 3. Relative scale_eps: 0.01 cm-to-m rig rejects 1% anisotropy while 50.0 rig accepts 4 ppm (abs diff 2e-4 > 1e-4).
    let biped = Skeleton::humanoid_biped("biped");
    let cm_bad = Skeleton::new(
        "cm_bad",
        vec![Bone::new(
            "root",
            None,
            Trs {
                translation: Vec3::ZERO,
                rotation: Quat::IDENTITY,
                scale: Vec3::new(0.01, 0.0101, 0.01),
            },
        )],
    )
    .unwrap();
    assert_eq!(
        RetargetAdapter::new(&cm_bad, &biped, &RetargetConfig::default())
            .unwrap_err()
            .code,
        "E-ANIM"
    );
    let big_ok = Skeleton::new(
        "big_ok",
        vec![Bone::new(
            "root",
            None,
            Trs {
                translation: Vec3::ZERO,
                rotation: Quat::IDENTITY,
                scale: Vec3::new(50.0, 50.0002, 50.0),
            },
        )],
    )
    .unwrap();
    assert!(RetargetAdapter::new(&big_ok, &biped, &RetargetConfig::default()).is_ok());

    // 4. Orphan root_translation_scale without root_translation_bone returns E-ANIM.
    assert_eq!(
        RetargetAdapter::new(
            &biped,
            &biped,
            &RetargetConfig {
                root_translation_bone: None,
                root_translation_scale: Some(1.5),
                ..Default::default()
            }
        )
        .unwrap_err()
        .code,
        "E-ANIM"
    );

    // 5. root_translation_bone under 0.01 cm-to-m scaled parent divides out 0.01 cleanly.
    let cm_target = Skeleton::new(
        "cm_target",
        vec![
            Bone::new(
                "root",
                None,
                Trs {
                    translation: Vec3::ZERO,
                    rotation: Quat::IDENTITY,
                    scale: Vec3::splat(0.01),
                },
            ),
            Bone::new(
                "pelvis",
                Some(0),
                Trs::from_translation(Vec3::new(0.0, 95.0, 0.0)),
            ),
            Bone::new(
                "spine",
                Some(1),
                Trs::from_translation(Vec3::new(0.0, 22.0, 0.0)),
            ),
        ],
    )
    .unwrap();
    let cm_adapter = RetargetAdapter::new(
        &biped,
        &cm_target,
        &RetargetConfig {
            root_translation_bone: Some("pelvis".into()),
            ..Default::default()
        },
    )
    .unwrap();
    let mut jump = biped.bind_local_pose();
    jump.bones[1].translation += Vec3::new(0.10, 0.30, -0.20);
    let (cm_local, cm_model) = cm_adapter.retarget_local_pose(&jump).unwrap();
    assert_vec_close(
        cm_local.bones[1].translation,
        Vec3::new(10.0, 125.0, -20.0),
        1e-3,
        "cm local pelvis jump",
    );
    assert_vec_close(
        cm_model.bones[1].translation,
        Vec3::new(0.10, 1.25, -0.20),
        1e-4,
        "cm model pelvis jump",
    );

    // 6. Retargeted root translation exceeding MAX_ANIM_COORD fails atomically.
    let mut huge_jump = biped.bind_local_pose();
    huge_jump.bones[1].translation = Vec3::new(0.0, MAX_ANIM_COORD * 0.5, 0.0);
    let sentinel_l = LocalPose {
        bones: vec![Trs::from_translation(Vec3::new(3.0, 4.0, 5.0))],
    };
    let sentinel_m = ModelPose {
        bones: vec![Trs::from_translation(Vec3::new(6.0, 7.0, 8.0))],
    };
    let mut out_l = sentinel_l.clone();
    let mut out_m = sentinel_m.clone();
    // Under 0.01 scale, 50_000 m -> 5_000_000 local cm > MAX_ANIM_COORD (100_000)!
    assert_eq!(
        cm_adapter
            .retarget_local_pose_into(&huge_jump, &mut out_l, &mut out_m)
            .unwrap_err()
            .code,
        "E-ANIM"
    );
    assert_eq!(out_l, sentinel_l);
    assert_eq!(out_m, sentinel_m);

    // 7. retarget_clip rejects sample count > MAX_TRACK_KEYS AND preserves 5e-7s step keys in union mode.
    let long_clip = AnimClip::new(
        "long",
        100.0,
        None,
        vec![BoneTrack::new("pelvis").with_rotations(vec![Keyframe::new(0.0, Quat::IDENTITY)])],
        vec![],
    )
    .unwrap();
    assert_eq!(
        cm_adapter
            .retarget_clip(
                &long_clip,
                &RetargetClipConfig {
                    sample_hz: Some(240.0),
                    ..Default::default()
                }
            )
            .unwrap_err()
            .code,
        "E-ANIM"
    );

    let step_clip = AnimClip::new(
        "step",
        1.0,
        None,
        vec![BoneTrack::new("pelvis").with_rotations(vec![
            Keyframe::new(0.0, Quat::IDENTITY),
            Keyframe::new(0.5, Quat::IDENTITY),
            Keyframe::new(0.5 + 5e-7, quat_from_rotation_y(1.0)),
            Keyframe::new(1.0, quat_from_rotation_y(1.0)),
        ])],
        vec![],
    )
    .unwrap();
    let out_step = cm_adapter
        .retarget_clip(&step_clip, &RetargetClipConfig::default())
        .unwrap();
    assert_eq!(out_step.tracks()[0].rotations.len(), 4);
}
