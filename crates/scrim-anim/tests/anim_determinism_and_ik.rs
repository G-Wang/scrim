use scrim_anim::{
    AnimClip, AnimConfig, AnimEvent, AnimEventKind, AnimLibrary, AnimLookAt, AnimMarker,
    AnimPlayer, AnimPoseStore, AnimSpringBone, AnimTelemetry, AnimTwoBoneIk, BlendCurve, Bone,
    BoneTrack, Keyframe, LocalPose, LoopMode, MAX_SKELETON_BONES, MotionAnalyzer, MotionFrame,
    Skeleton, SkinPalette, Trs, advance_cursor, collect_crossed_markers, mat4_mul_scalar,
    solve_two_bone_ik,
};
use scrim_core::{App, Config, Error, Reflect, Sim, Time, Transform};
use scrim_math::glam::{Quat, Vec3};
use scrim_math::spatial::{quat_from_rotation_x, quat_from_rotation_y, quat_rotate_vec3};
use serde_json::json;

fn anim_app(tick_hz: u32) -> App {
    let mut app = App::new();
    app.tick_hz = tick_hz;
    app.plugin(&scrim_anim::PLUGIN);
    app
}

fn default_sim(app: &App) -> Sim {
    app.build(&Config::default()).expect("build anim sim")
}

fn run_assertion(
    app: &App,
    name: &str,
    sim: &Sim,
    params: serde_json::Value,
) -> Result<serde_json::Value, Error> {
    let a = app
        .assertion(name)
        .unwrap_or_else(|| panic!("assertion `{name}` not registered on App"));
    (a.f)(sim, &params)
}

#[test]
fn skeleton_fk_inverse_bind_skin_palette_and_validation() {
    // 1. Humanoid biped (18 bones) bind pose produces exact identity SkinPalette for every bone.
    let biped = Skeleton::humanoid_biped("biped");
    assert_eq!(biped.bone_count(), 18);
    let local = biped.bind_local_pose();
    let mut model = scrim_anim::ModelPose::default();
    let mut skin = SkinPalette::default();
    biped.eval_model_pose(&local, &mut model);
    biped.eval_skin_palette(&model, &mut skin);
    assert!(
        (model.bones[biped.bone_index("foot_l").unwrap()]
            .translation
            .y)
            .abs()
            < 1e-5
    );
    assert!(
        (model.bones[biped.bone_index("foot_r").unwrap()]
            .translation
            .y)
            .abs()
            < 1e-5
    );

    let identity = [
        1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
    ];
    for (bi, mat) in skin.matrices.iter().enumerate() {
        for k in 0..16 {
            assert!(
                (mat[k] - identity[k]).abs() < 1e-5,
                "bind skin matrix bone[{bi}] entry[{k}] expected {}, got {}",
                identity[k],
                mat[k]
            );
        }
    }

    // 2. Non-unit positive bone scale + rotation produces exact M * M^-1 == I.
    let trs = Trs {
        translation: Vec3::new(1.5, -2.0, 3.25),
        rotation: quat_from_rotation_y(0.7),
        scale: Vec3::new(0.5, 2.0, 1.25),
    };
    let prod = mat4_mul_scalar(&trs.to_mat4(), &trs.to_inverse_mat4());
    for k in 0..16 {
        assert!(
            (prod[k] - identity[k]).abs() < 1e-4,
            "Trs M*M^-1 entry[{k}] expected {}, got {}",
            identity[k],
            prod[k]
        );
    }

    // 3. Skeleton validation rejects empty name, empty bones, >MAX_SKELETON_BONES, duplicates,
    //    non-topological parent, NaN, zero quaternion, and invalid scale with E-ANIM.
    assert_eq!(
        Skeleton::new("", vec![Bone::new("r", None, Trs::IDENTITY)])
            .unwrap_err()
            .code,
        "E-ANIM"
    );
    assert_eq!(Skeleton::new("empty", vec![]).unwrap_err().code, "E-ANIM");
    let too_many: Vec<Bone> = (0..=MAX_SKELETON_BONES)
        .map(|i| {
            Bone::new(
                format!("b{i}"),
                if i == 0 { None } else { Some((i - 1) as u16) },
                Trs::IDENTITY,
            )
        })
        .collect();
    assert_eq!(Skeleton::new("big", too_many).unwrap_err().code, "E-ANIM");
    assert_eq!(
        Skeleton::new(
            "dup",
            vec![
                Bone::new("a", None, Trs::IDENTITY),
                Bone::new("a", Some(0), Trs::IDENTITY),
            ]
        )
        .unwrap_err()
        .code,
        "E-ANIM"
    );
    assert_eq!(
        Skeleton::new(
            "cycle",
            vec![
                Bone::new("a", Some(1), Trs::IDENTITY),
                Bone::new("b", Some(0), Trs::IDENTITY),
            ]
        )
        .unwrap_err()
        .code,
        "E-ANIM"
    );
    assert_eq!(
        Skeleton::new(
            "bad_scale",
            vec![Bone::new(
                "a",
                None,
                Trs {
                    scale: Vec3::ZERO,
                    ..Trs::IDENTITY
                }
            )]
        )
        .unwrap_err()
        .code,
        "E-ANIM"
    );
    assert_eq!(
        Skeleton::new(
            "zero_quat",
            vec![Bone::new(
                "a",
                None,
                Trs {
                    rotation: Quat::from_xyzw(0.0, 0.0, 0.0, 0.0),
                    ..Trs::IDENTITY
                }
            )]
        )
        .unwrap_err()
        .code,
        "E-ANIM"
    );
}

#[test]
fn clip_playback_modes_markers_root_motion_blending_and_additive() {
    // 1. Direct cursor wrap tests for Once, Loop (forward/reverse), and PingPong.
    let s_once = advance_cursor(0.9, 0.2, 1.0, LoopMode::Once);
    assert_eq!(s_once.sample_time, 1.0);
    assert!(s_once.finished);
    let s_once_again = advance_cursor(1.0, 0.2, 1.0, LoopMode::Once);
    assert!(
        !s_once_again.finished,
        "Once must not re-fire finished after clamping"
    );

    let s_loop_rev = advance_cursor(0.1, -0.25, 1.0, LoopMode::Loop);
    assert!((s_loop_rev.sample_time - 0.85).abs() < 1e-5);
    assert_eq!(s_loop_rev.wraps, -1);

    let s_pp = advance_cursor(0.8, 0.5, 1.0, LoopMode::PingPong);
    assert!((s_pp.new_cursor - 1.3).abs() < 1e-5);
    assert!((s_pp.sample_time - 0.7).abs() < 1e-5);

    // 2. Full ECS playback: root motion across 2 loop cycles + markers + cross-fade + 1D blend + masked additive.
    let mut lib = AnimLibrary::new();
    let biped = Skeleton::humanoid_biped("biped");
    lib.add_skeleton(biped.clone()).unwrap();
    lib.add_clip(AnimClip::procedural_walk_cycle("walk", 1.0, 2.0, 0.45).unwrap())
        .unwrap();
    lib.add_clip(AnimClip::procedural_walk_cycle("run", 0.5, 3.0, 0.7).unwrap())
        .unwrap();
    lib.add_clip(AnimClip::procedural_idle("idle", 1.0).unwrap())
        .unwrap();

    // Additive wave touching ONLY chest & right arm (plus a deliberate leg track that MUST be masked out!).
    let add_clip = AnimClip::new(
        "upper_wave",
        1.0,
        None,
        vec![
            BoneTrack::new("forearm_r").with_rotations(vec![
                Keyframe::new(0.0, quat_from_rotation_x(-0.8)),
                Keyframe::new(1.0, quat_from_rotation_x(-0.8)),
            ]),
            BoneTrack::new("thigh_l").with_rotations(vec![
                Keyframe::new(0.0, quat_from_rotation_x(1.2)),
                Keyframe::new(1.0, quat_from_rotation_x(1.2)),
            ]),
        ],
        vec![AnimMarker::new(0.5, "apex")],
    )
    .unwrap();
    lib.add_clip(add_clip).unwrap();

    let app = anim_app(60);
    let mut sim = default_sim(&app);
    sim.world
        .try_opaque_mut::<AnimLibrary>()
        .unwrap()
        .replace(lib);

    // Entity A: pure looping walk rotated 90 deg around +Y (+Z local -> +X world!) for exact 2.0s (120 ticks).
    let ent_rm = sim.world.spawn();
    sim.world.insert(
        ent_rm,
        Transform {
            translation: Vec3::ZERO,
            rotation: quat_from_rotation_y(std::f32::consts::FRAC_PI_2),
            scale: Vec3::ONE,
        },
    );
    sim.world.insert(
        ent_rm,
        AnimPlayer::new("biped", "walk")
            .with_root_motion(true)
            .with_feet("foot_l", "foot_r"),
    );

    // Entity B: inertial cross-fade from idle -> walk (0.3s) + masked additive upper_wave on "chest".
    let ent_blend = sim.world.spawn();
    sim.world.insert(ent_blend, Transform::default());
    let mut pb = AnimPlayer::new("biped", "idle").with_additive("upper_wave", 1.0, Some("chest"));
    pb.transition_to("walk", 0.3, LoopMode::Once, BlendCurve::Inertial);
    sim.world.insert(ent_blend, pb);

    let mut markers_rm = 0u32;
    let mut foot_plants_rm = 0u32;
    let mut saw_transition_done = false;
    let mut saw_clip_finished = false;
    let mut ev_cursor = 0u64;

    for _ in 0..120 {
        sim.step().unwrap();
        let evs = sim.world.try_events::<AnimEvent>().unwrap();
        for ev in evs.read_from(&mut ev_cursor) {
            if ev.entity == ent_rm {
                if ev.kind == AnimEventKind::Marker {
                    markers_rm += 1;
                } else if ev.kind == AnimEventKind::FootPlant {
                    foot_plants_rm += 1;
                }
            } else if ev.entity == ent_blend {
                if ev.kind == AnimEventKind::TransitionComplete {
                    saw_transition_done = true;
                } else if ev.kind == AnimEventKind::ClipFinished {
                    saw_clip_finished = true;
                }
            }
        }
    }

    // 2 cycles * 2.0 m/cycle = 4.0 m along +X (since actor faces +X after 90 deg +Y rotation).
    let pos_rm = sim
        .world
        .try_column::<Transform>()
        .unwrap()
        .get(ent_rm)
        .unwrap()
        .translation;
    assert!(
        (pos_rm.x - 4.0).abs() < 0.05 && pos_rm.z.abs() < 0.05,
        "2-cycle rotated root motion should travel 4.0m along +X, got {pos_rm:?}"
    );
    // Root bone in ModelPose must have XZ stripped (no double translation!).
    let poses = sim.world.try_opaque::<AnimPoseStore>().unwrap();
    let root_model = poses.bone_model_trs(ent_rm, 0).unwrap();
    assert!(
        root_model.translation.x.abs() < 1e-4 && root_model.translation.z.abs() < 1e-4,
        "apply_root_motion must strip root bone XZ to prevent double translation, got {:?}",
        root_model.translation
    );
    assert_eq!(
        markers_rm, 4,
        "2 cycles * 2 markers/cycle = 4 footstep markers"
    );
    assert!(
        foot_plants_rm >= 2,
        "expected alternating FootPlant events, got {foot_plants_rm}"
    );
    assert!(
        saw_transition_done,
        "cross-fade must emit TransitionComplete"
    );
    assert!(saw_clip_finished, "LoopMode::Once must emit ClipFinished");

    // Verify masked additive on ent_blend modified `forearm_r` (descendant of chest) while leaving
    // `thigh_l` (outside chest subtree) strictly equal to walk's end pose (identity!).
    let blend_local = poses.local_pose(ent_blend).unwrap();
    let forearm_rot = blend_local.bones[biped.bone_index("forearm_r").unwrap()].rotation;
    let thigh_rot = blend_local.bones[biped.bone_index("thigh_l").unwrap()].rotation;
    assert!(
        scrim_math::spatial::angle_between(forearm_rot, quat_from_rotation_x(-0.8)) < 1e-3,
        "additive layer must rotate chest descendant forearm_r"
    );
    assert!(
        scrim_math::spatial::angle_between(thigh_rot, Quat::IDENTITY) < 1e-3,
        "additive mask on chest must NOT leak onto thigh_l"
    );
}

#[test]
fn analytical_two_bone_ik_look_at_and_spring_bone_solvers() {
    let biped = Skeleton::humanoid_biped("biped");

    // 1. Direct analytical 2-bone IK on `hand_l` (upper_arm_l len=0.30, forearm_l len=0.26, max reach=0.56).
    let mut local = biped.bind_local_pose();
    let mut model = scrim_anim::ModelPose::default();
    biped.eval_model_pose(&local, &mut model);

    let hand_l = biped.bone_index("hand_l").unwrap();
    let upper_l = biped.bone_index("upper_arm_l").unwrap();
    let shoulder_pos = model.bones[upper_l].translation;

    // Reachable target at distance ~0.42 m forward-down from shoulder.
    let target = shoulder_pos + Vec3::new(0.05, -0.25, 0.34);
    let pole = shoulder_pos + Vec3::new(0.2, -0.1, -0.4);
    let res = solve_two_bone_ik(
        &biped, &mut local, &mut model, hand_l, target, pole, 1.0, 1.0,
    )
    .expect("solve reachable 2-bone IK");
    assert!(
        res.target_error < 1e-3,
        "reachable 2-bone IK must hit target accurately, got error={}",
        res.target_error
    );
    assert!(
        res.stretch_error < 1e-4,
        "rigid 2-bone IK must conserve bone lengths strictly, got stretch={}",
        res.stretch_error
    );

    // Unreachable far target (2.0m away) clamps cleanly at max reach with zero bone stretch.
    let far_target = shoulder_pos + Vec3::new(0.0, 0.0, 2.0);
    let far_res = solve_two_bone_ik(
        &biped, &mut local, &mut model, hand_l, far_target, pole, 1.0, 1.0,
    )
    .expect("solve unreachable rigid 2-bone IK");
    assert!(far_res.stretch_error < 1e-4);
    assert!((far_res.target_error - (2.0 - 0.56)).abs() < 1e-2);

    // Stretchy IK (`max_stretch = 1.25`) stretches chain smoothly up to 1.25 * 0.56 = 0.70m.
    let mut local_s = biped.bind_local_pose();
    let mut model_s = scrim_anim::ModelPose::default();
    biped.eval_model_pose(&local_s, &mut model_s);
    let stretch_res = solve_two_bone_ik(
        &biped,
        &mut local_s,
        &mut model_s,
        hand_l,
        shoulder_pos + Vec3::new(0.0, 0.0, 0.68),
        pole,
        1.0,
        1.25,
    )
    .unwrap();
    assert!(stretch_res.target_error < 1e-3);
    assert!(stretch_res.stretch_error > 0.10);

    // 2. Full ECS test for LookAt clamping + SpringBone cone clamp & damping.
    let mut lib = AnimLibrary::new();
    lib.add_skeleton(biped.clone()).unwrap();
    lib.add_clip(AnimClip::procedural_idle("idle", 2.0).unwrap())
        .unwrap();

    let app = anim_app(60);
    let mut sim = default_sim(&app);
    sim.world
        .try_opaque_mut::<AnimLibrary>()
        .unwrap()
        .replace(lib);

    let e = sim.world.spawn();
    sim.world.insert(e, Transform::default());
    sim.world.insert(e, AnimPlayer::new("biped", "idle"));
    // Target directly behind the character (-Z) -> head look-at must clamp strictly to <= max_yaw_deg = 50 deg!
    sim.world.insert(
        e,
        AnimLookAt::new("head", Vec3::new(0.2, 1.7, -5.0)).with_limits(50.0, 30.0),
    );
    sim.world.insert(
        e,
        AnimSpringBone {
            enabled: true,
            bone: "hand_r".to_string(),
            stiffness: 45.0,
            damping: 7.0,
            gravity: Vec3::new(15.0, -9.81, 0.0), // strong lateral wind
            max_angle_deg: 35.0,
            tip_offset: Vec3::new(0.0, -0.3, 0.0),
            ..AnimSpringBone::default()
        },
    );
    sim.world.insert(
        e,
        AnimTwoBoneIk::new(
            "hand_l",
            Vec3::new(0.25, 1.15, 0.35),
            Vec3::new(0.4, 1.0, -0.3),
        ),
    );

    sim.steps(60).unwrap();

    let poses = sim.world.try_opaque::<AnimPoseStore>().unwrap();
    let head_idx = biped.bone_index("head").unwrap();
    let head_fwd = quat_rotate_vec3(poses.bone_model_trs(e, head_idx).unwrap().rotation, Vec3::Z);
    // Clamped at 50 deg yaw -> dot(head_fwd, +Z) >= cos(52 deg) ~ 0.615!
    assert!(
        head_fwd.z > 0.55,
        "look-at must respect max_yaw_deg=50 instead of snapping behind head, got fwd={head_fwd:?}"
    );

    let sb = sim
        .world
        .try_column::<AnimSpringBone>()
        .unwrap()
        .get(e)
        .unwrap()
        .clone();
    let hand_r_pos = poses
        .bone_model_trs(e, biped.bone_index("hand_r").unwrap())
        .unwrap()
        .translation;
    let tip_dist = (sb.tip_pos - hand_r_pos).length();
    assert!(
        (tip_dist - 0.3).abs() < 1e-3,
        "spring bone must preserve exact tip length 0.3m, got {tip_dist}"
    );
    assert!(
        sb.tip_pos.x > hand_r_pos.x + 0.05,
        "wind should deflect spring tip +X"
    );

    // Built-in rigid IK assertion must pass!
    let ik_chk = run_assertion(&app, "anim::no_ik_stretch", &sim, json!({ "max": 0.005 })).unwrap();
    assert!(
        ik_chk["pass"].as_bool().unwrap(),
        "ik assertion failed: {ik_chk}"
    );
}

#[test]
fn motion_analyzer_and_built_in_assertions_catch_planted_bugs() {
    let biped = Skeleton::humanoid_biped("biped");
    let app = anim_app(60);

    // 1. Healthy walk passes no_bind_flash and max_jerk, and MotionAnalyzer detects real swing/lift/cadence.
    {
        let mut lib = AnimLibrary::new();
        lib.add_skeleton(biped.clone()).unwrap();
        lib.add_clip(AnimClip::procedural_walk_cycle("walk", 1.0, 1.4, 0.45).unwrap())
            .unwrap();

        let mut sim = default_sim(&app);
        sim.world
            .try_opaque_mut::<AnimLibrary>()
            .unwrap()
            .replace(lib);
        let e = sim.world.spawn();
        sim.world.insert(e, Transform::default());
        sim.world.insert(
            e,
            AnimPlayer::new("biped", "walk")
                .with_root_motion(true)
                .with_feet("foot_l", "foot_r"),
        );

        let mut frames = Vec::new();
        for _ in 0..120 {
            sim.step().unwrap();
            let poses = sim.world.try_opaque::<AnimPoseStore>().unwrap();
            let xf = sim
                .world
                .try_column::<Transform>()
                .unwrap()
                .get(e)
                .unwrap()
                .clone();
            let st = poses.get(e).unwrap();
            frames.push(MotionFrame {
                dt: 1.0 / 60.0,
                body_pos: xf.translation,
                body_rot: xf.rotation,
                model_bones: st.model.bones.clone(),
                local_bones: Some(st.local.bones.clone()),
            });
        }
        assert!(
            run_assertion(&app, "anim::no_bind_flash", &sim, json!({})).unwrap()["pass"]
                .as_bool()
                .unwrap()
        );
        assert!(
            run_assertion(&app, "anim::max_jerk", &sim, json!({ "max": 5.0 })).unwrap()["pass"]
                .as_bool()
                .unwrap()
        );
        let summary = MotionAnalyzer::analyze(
            &frames,
            Some([
                biped.bone_index("foot_l").unwrap(),
                biped.bone_index("foot_r").unwrap(),
            ]),
            Some(&biped),
            1e-4,
        );
        assert!(
            summary.foot_swing > 0.4,
            "walk must swing feet, got {summary:?}"
        );
        assert!(
            summary.foot_lift > 0.05,
            "walk must lift feet, got {summary:?}"
        );
        assert!(
            summary.cadence_hz > 1.0,
            "walk must have footfall cadence, got {summary:?}"
        );
        assert_eq!(summary.bind_pose_frames, 0);
        assert_eq!(summary.max_zigzag_jitter, 0);
    }

    // 2. Planted Bug A (Bind-pose flash) & Bug B (1-frame bone pop/jerk) caught by built-in assertions!
    {
        let mut lib = AnimLibrary::new();
        lib.add_skeleton(biped.clone()).unwrap();
        let bad_clip = AnimClip::new(
            "flash_and_pop",
            1.0,
            None,
            vec![BoneTrack::new("hand_l").with_translations(vec![
                Keyframe::new(0.0, Vec3::new(0.0, -0.26, 0.2)),
                Keyframe::new(0.20, Vec3::new(0.0, -0.26, 0.0)), // exact bind flash!
                Keyframe::new(0.22, Vec3::new(0.0, -0.26, 1.5)), // huge 1-frame teleport pop!
                Keyframe::new(1.0, Vec3::new(0.0, -0.26, 1.5)),
            ])],
            Vec::new(),
        )
        .unwrap();
        lib.add_clip(bad_clip).unwrap();

        let mut sim = default_sim(&app);
        sim.world
            .try_opaque_mut::<AnimLibrary>()
            .unwrap()
            .replace(lib);
        let e = sim.world.spawn();
        sim.world.insert(e, Transform::default());
        sim.world
            .insert(e, AnimPlayer::new("biped", "flash_and_pop"));
        sim.steps(60).unwrap();

        let bf = run_assertion(&app, "anim::no_bind_flash", &sim, json!({})).unwrap();
        assert!(
            !bf["pass"].as_bool().unwrap(),
            "expected bind flash failure: {bf}"
        );
        let jk = run_assertion(&app, "anim::max_jerk", &sim, json!({ "max": 5.0 })).unwrap();
        assert!(
            !jk["pass"].as_bool().unwrap(),
            "expected bone jerk failure: {jk}"
        );
    }

    // 3. Planted Bug C (Gliding statue skating at 4 m/s) caught by anim::max_foot_slide!
    {
        let mut lib = AnimLibrary::new();
        lib.add_skeleton(biped.clone()).unwrap();
        lib.add_clip(AnimClip::procedural_idle("idle", 1.0).unwrap())
            .unwrap();
        let mut sim = default_sim(&app);
        sim.world
            .try_opaque_mut::<AnimLibrary>()
            .unwrap()
            .replace(lib);
        let e = sim.world.spawn();
        sim.world.insert(e, Transform::default());
        sim.world.insert(
            e,
            AnimPlayer::new("biped", "idle").with_feet("foot_l", "foot_r"),
        );

        for _ in 0..30 {
            sim.world
                .try_column_mut::<Transform>()
                .unwrap()
                .get_mut(e)
                .unwrap()
                .translation
                .z += 4.0 / 60.0;
            sim.step().unwrap();
        }
        let fs = run_assertion(&app, "anim::max_foot_slide", &sim, json!({ "max": 0.5 })).unwrap();
        assert!(
            !fs["pass"].as_bool().unwrap(),
            "gliding statue at 4 m/s must fail anim::max_foot_slide: {fs}"
        );
    }

    // 4. Planted Bug D (Zig-zag frame oscillation) caught by MotionAnalyzer!
    {
        let mut frames = Vec::new();
        for i in 0..30 {
            let sign = if (i & 1) == 0 { 1.0 } else { -1.0 };
            frames.push(MotionFrame {
                dt: 1.0 / 60.0,
                body_pos: Vec3::ZERO,
                body_rot: Quat::IDENTITY,
                model_bones: vec![Trs::from_translation(Vec3::new(0.05 * sign, 0.0, 0.0))],
                local_bones: None,
            });
        }
        let s = MotionAnalyzer::analyze(&frames, None, None, 1e-4);
        assert!(
            s.max_zigzag_jitter > 10,
            "oscillating bone must trigger high zigzag jitter count, got {}",
            s.max_zigzag_jitter
        );
    }
}

#[test]
fn binary_codecs_dos_guards_snapshot_restore_pause_and_invalid_inputs() {
    // 1. AnimLibrary binary round-trip + -0.0 canonicalization + DoS/corruption guards.
    let mut lib = AnimLibrary::new();
    lib.add_skeleton(Skeleton::humanoid_biped("biped")).unwrap();
    lib.add_clip(AnimClip::procedural_walk_cycle("walk", 1.0, 1.5, 0.4).unwrap())
        .unwrap();
    let bytes = lib.to_bytes();
    let rt = AnimLibrary::from_bytes(&bytes).expect("decode AnimLibrary");
    assert_eq!(rt, lib);
    assert_eq!(rt.to_bytes(), bytes);

    assert_eq!(AnimLibrary::from_bytes(&[]).unwrap_err().code, "E-SNAPSHOT");
    let mut bad_magic = bytes.clone();
    bad_magic[0] = b'X';
    assert_eq!(
        AnimLibrary::from_bytes(&bad_magic).unwrap_err().code,
        "E-SNAPSHOT"
    );
    let mut trailing = bytes.clone();
    trailing.push(0x99);
    assert_eq!(
        AnimLibrary::from_bytes(&trailing).unwrap_err().code,
        "E-SNAPSHOT"
    );
    assert_eq!(
        AnimLibrary::from_bytes(&bytes[..bytes.len() - 4])
            .unwrap_err()
            .code,
        "E-SNAPSHOT"
    );
    // Tiny DoS payload claiming 100,000 skeletons must reject BEFORE allocating.
    let mut dos = Vec::new();
    dos.extend_from_slice(b"SANM");
    dos.extend_from_slice(&1u32.to_le_bytes());
    dos.extend_from_slice(&1u64.to_le_bytes());
    dos.extend_from_slice(&100_000u32.to_le_bytes());
    dos.extend_from_slice(&100_000u32.to_le_bytes());
    assert_eq!(
        AnimLibrary::from_bytes(&dos).unwrap_err().code,
        "E-SNAPSHOT"
    );

    // Tiny AnimPoseStore DoS payload claiming 100,000 entities must reject BEFORE allocating.
    let mut pose_dos = Vec::new();
    pose_dos.extend_from_slice(b"SAMP");
    pose_dos.extend_from_slice(&1u32.to_le_bytes());
    pose_dos.extend_from_slice(&100_000u32.to_le_bytes());
    assert_eq!(
        AnimPoseStore::from_bytes(&pose_dos).unwrap_err().code,
        "E-SNAPSHOT"
    );

    // 2. App::describe exposes all reflected animation types & anim::step.
    let app = anim_app(60);
    let schema = app.describe(&Default::default()).unwrap().to_string();
    for needle in [
        "anim_player",
        "anim_two_bone_ik",
        "anim_look_at",
        "anim_spring_bone",
        "anim_config",
        "anim_telemetry",
        "anim_event",
        "anim::step",
    ] {
        assert!(schema.contains(needle), "describe missing `{needle}`");
    }

    // 3. Mid-run snapshot / restore bit-exact parity + pause preservation.
    let setup = |s: &mut Sim| {
        s.world
            .try_opaque_mut::<AnimLibrary>()
            .unwrap()
            .replace(lib.clone());
        let e = s.world.spawn();
        s.world.insert(e, Transform::default());
        s.world.insert(
            e,
            AnimPlayer::new("biped", "walk")
                .with_root_motion(true)
                .with_feet("foot_l", "foot_r"),
        );
        s.world.insert(
            e,
            AnimTwoBoneIk::new(
                "hand_l",
                Vec3::new(0.25, 1.2, 0.35),
                Vec3::new(0.4, 1.0, -0.3),
            )
            .in_world(false),
        );
        s.world
            .insert(e, AnimSpringBone::new("hand_r", Vec3::new(0.0, -0.25, 0.0)));
    };

    let mut full = default_sim(&app);
    setup(&mut full);
    full.steps(80).unwrap();

    let mut split = default_sim(&app);
    setup(&mut split);
    split.steps(40).unwrap();
    let snap = split.snapshot();
    let mut restored = default_sim(&app);
    restored.restore(&snap).unwrap();
    assert_eq!(restored.hash().unwrap(), split.hash().unwrap());
    restored.steps(40).unwrap();
    assert_eq!(restored.hash().unwrap(), full.hash().unwrap());

    // Pause preservation: dt == 0 leaves telemetry, cursor, and pose store untouched.
    let tel_before = full.world.try_resource::<AnimTelemetry>().unwrap().clone();
    let poses_before = full.world.try_opaque::<AnimPoseStore>().unwrap().to_bytes();
    full.world.try_resource_mut::<Time>().unwrap().paused = true;
    full.steps(10).unwrap();
    assert_eq!(
        *full.world.try_resource::<AnimTelemetry>().unwrap(),
        tel_before
    );
    assert_eq!(
        full.world.try_opaque::<AnimPoseStore>().unwrap().to_bytes(),
        poses_before
    );

    // 4. Strict E-ANIM / E-RANGE / E-PATH negative validation tests.
    // Orphan AnimTwoBoneIk without AnimPlayer fails even while paused.
    {
        let mut s = default_sim(&app);
        s.world.try_resource_mut::<Time>().unwrap().paused = true;
        let e = s.world.spawn();
        s.world
            .insert(e, AnimTwoBoneIk::new("hand_l", Vec3::ZERO, Vec3::Z));
        assert_eq!(s.step().unwrap_err().code, "E-ANIM");
    }
    // apply_root_motion = true without Transform fails with E-ANIM.
    {
        let mut s = default_sim(&app);
        let e = s.world.spawn();
        s.world
            .insert(e, AnimPlayer::new("biped", "walk").with_root_motion(true));
        assert_eq!(s.step().unwrap_err().code, "E-ANIM");
    }
    // Non-unit Transform::scale fails with E-ANIM.
    {
        let mut s = default_sim(&app);
        let e = s.world.spawn();
        s.world.insert(
            e,
            Transform {
                translation: Vec3::ZERO,
                rotation: Quat::IDENTITY,
                scale: Vec3::splat(2.0),
            },
        );
        s.world.insert(e, AnimPlayer::new("biped", "walk"));
        assert_eq!(s.step().unwrap_err().code, "E-ANIM");
    }
    // Missing skeleton in AnimLibrary fails with E-ANIM.
    {
        let mut s = default_sim(&app);
        let e = s.world.spawn();
        s.world.insert(e, AnimPlayer::new("missing_skel", "walk"));
        assert_eq!(s.step().unwrap_err().code, "E-ANIM");
    }
    // Reflect range check on AnimConfig and zero-sample assertion failures.
    let mut cfg = AnimConfig::default();
    assert_eq!(
        cfg.set("spring_substeps", &json!(0)).unwrap_err().code,
        "E-RANGE"
    );
    let fresh = default_sim(&app);
    assert!(
        !run_assertion(&app, "anim::no_bind_flash", &fresh, json!({})).unwrap()["pass"]
            .as_bool()
            .unwrap()
    );
    assert!(
        !run_assertion(&app, "anim::max_jerk", &fresh, json!({ "max": 1.0 })).unwrap()["pass"]
            .as_bool()
            .unwrap()
    );
    assert!(
        !run_assertion(&app, "anim::max_foot_slide", &fresh, json!({ "max": 1.0 })).unwrap()["pass"]
            .as_bool()
            .unwrap()
    );
    assert!(
        !run_assertion(&app, "anim::no_ik_stretch", &fresh, json!({ "max": 0.1 })).unwrap()["pass"]
            .as_bool()
            .unwrap()
    );
    assert_eq!(
        run_assertion(&app, "anim::max_jerk", &fresh, json!({ "max": -1.0 }))
            .unwrap_err()
            .code,
        "E-PATH"
    );
    assert_eq!(
        run_assertion(&app, "anim::no_bind_flash", &fresh, json!({ "bogus": 1 }))
            .unwrap_err()
            .code,
        "E-PATH"
    );
}

#[test]
fn adversarial_pass1_regressions() {
    let biped = Skeleton::humanoid_biped("biped");

    // P0 #1 + P1 #9: subnormal/tiny/zero duration rejected; reverse-wrap stays strictly half-open [0, dur).
    for bad_dur in [0.0_f32, 1e-40, 1e-30, 5e-5, -1.0, f32::NAN, f32::INFINITY] {
        assert_eq!(
            AnimClip::new("bad", bad_dur, None, vec![], vec![])
                .unwrap_err()
                .code,
            "E-ANIM",
            "duration={bad_dur} must be rejected"
        );
    }
    let zero_step = advance_cursor(0.0, 0.016, 0.0, LoopMode::Once);
    assert!(!zero_step.finished);

    let s1 = advance_cursor(0.0, -1e-8, 1.0, LoopMode::Loop);
    assert_eq!(s1.wraps, -1);
    assert!(s1.new_cursor < 1.0, "must stay strictly < duration: {s1:?}");
    let s2 = advance_cursor(s1.new_cursor, -0.1, 1.0, LoopMode::Loop);
    assert_eq!(
        s2.wraps, 0,
        "must not emit spurious wrap on next reverse step"
    );

    let pp1 = advance_cursor(0.0, -1e-8, 1.0, LoopMode::PingPong);
    assert!(
        pp1.new_cursor < 2.0,
        "PingPong cursor must stay strictly < 2*duration: {pp1:?}"
    );

    // P0 #2: Multi-wrap Loop (+3 and -3) and 12-leg / non-dyadic PingPong markers.
    let marker_clip = AnimClip::new(
        "mclip",
        0.2,
        None,
        vec![],
        vec![AnimMarker::new(0.1, "mid"), AnimMarker::new(0.2, "end")],
    )
    .unwrap();
    let mut crossed = Vec::new();
    let st_fwd = advance_cursor(0.05, 0.50, 0.2, LoopMode::Loop);
    assert_eq!(st_fwd.wraps, 2);
    collect_crossed_markers(
        &marker_clip,
        0.05,
        0.50,
        LoopMode::Loop,
        st_fwd,
        &mut crossed,
    );
    let mid_hits = crossed
        .iter()
        .filter(|&&i| marker_clip.markers()[i].name == "mid")
        .count();
    assert_eq!(mid_hits, 3, "0.05 -> 0.55 must cross t=0.1 three times");

    let st_rev = advance_cursor(0.15, -0.60, 0.2, LoopMode::Loop);
    assert_eq!(st_rev.wraps, -3);
    collect_crossed_markers(
        &marker_clip,
        0.15,
        -0.60,
        LoopMode::Loop,
        st_rev,
        &mut crossed,
    );
    let mid_hits_rev = crossed
        .iter()
        .filter(|&&i| marker_clip.markers()[i].name == "mid")
        .count();
    assert_eq!(
        mid_hits_rev, 3,
        "reverse 3-wrap must cross t=0.1 three times"
    );

    // 12-leg PingPong must not truncate at 8 legs!
    let pp_clip = AnimClip::new(
        "pp",
        0.05,
        None,
        vec![],
        vec![AnimMarker::new(0.025, "tick")],
    )
    .unwrap();
    let pp_step = advance_cursor(0.0, 0.60, 0.05, LoopMode::PingPong);
    collect_crossed_markers(
        &pp_clip,
        0.0,
        0.60,
        LoopMode::PingPong,
        pp_step,
        &mut crossed,
    );
    assert_eq!(crossed.len(), 12, "12 PingPong legs must emit 12 markers");

    // Non-dyadic durations landing on bounce boundaries never stall.
    for dur in [0.1_f32, 0.3, 0.7, 1.333_333_4] {
        let c = AnimClip::new(
            "nd",
            dur,
            None,
            vec![],
            vec![
                AnimMarker::new(dur * 0.5, "half"),
                AnimMarker::new(dur, "top"),
            ],
        )
        .unwrap();
        let st = advance_cursor(dur, dur * 5.0, dur, LoopMode::PingPong);
        collect_crossed_markers(&c, dur, dur * 5.0, LoopMode::PingPong, st, &mut crossed);
        let half_hits = crossed
            .iter()
            .filter(|&&i| c.markers()[i].name == "half")
            .count();
        assert_eq!(
            half_hits, 5,
            "dur={dur} 5 legs must hit half-marker 5 times"
        );
    }

    // P1 #3: Vertical Y root motion must NOT double-translate onto Transform.translation.y!
    {
        let app = anim_app(60);
        let mut lib = AnimLibrary::new();
        lib.add_skeleton(biped.clone()).unwrap();
        let climb = AnimClip::new(
            "climb",
            1.0,
            Some("root".to_string()),
            vec![BoneTrack::new("root").with_translations(vec![
                Keyframe::new(0.0, Vec3::ZERO),
                Keyframe::new(1.0, Vec3::new(0.0, 1.0, 2.0)),
            ])],
            vec![],
        )
        .unwrap();
        lib.add_clip(climb).unwrap();
        let mut sim = default_sim(&app);
        sim.world
            .try_opaque_mut::<AnimLibrary>()
            .unwrap()
            .replace(lib);
        let e = sim.world.spawn();
        sim.world.insert(e, Transform::default());
        sim.world.insert(
            e,
            AnimPlayer::new("biped", "climb")
                .with_loop_mode(LoopMode::Once)
                .with_root_motion(true),
        );
        sim.steps(60).unwrap();
        let xf = sim
            .world
            .try_column::<Transform>()
            .unwrap()
            .get(e)
            .unwrap()
            .clone();
        let root_m = sim
            .world
            .try_opaque::<AnimPoseStore>()
            .unwrap()
            .bone_model_trs(e, 0)
            .unwrap()
            .translation;
        let world_root = xf.translation + root_m;
        assert!(
            xf.translation.y.abs() < 1e-5,
            "Transform.y should stay 0.0 when vertical bob remains in root bone, got {}",
            xf.translation.y
        );
        assert!(
            (world_root - Vec3::new(0.0, 1.0, 2.0)).length() < 1e-3,
            "world root must equal (0, 1, 2) without double-Y, got {world_root:?}"
        );
    }

    // P1 #4: Oversized Skeleton/Bone names rejected, AND large composed pose / scale / additive / tiny dt round-trip snapshot!
    assert_eq!(
        Skeleton::new("x".repeat(129), vec![Bone::new("r", None, Trs::IDENTITY)])
            .unwrap_err()
            .code,
        "E-ANIM"
    );
    assert_eq!(
        Skeleton::new("ok", vec![Bone::new("b".repeat(129), None, Trs::IDENTITY)])
            .unwrap_err()
            .code,
        "E-ANIM"
    );
    {
        let app = anim_app(1000);
        let skel = Skeleton::new(
            "big",
            vec![
                Bone::new("r", None, Trs::IDENTITY),
                Bone::new(
                    "c",
                    Some(0),
                    Trs::from_translation(Vec3::new(1.0, 0.0, 0.0)),
                ),
            ],
        )
        .unwrap();
        let clip_big = AnimClip::new(
            "big_clip",
            1.0,
            None,
            vec![
                BoneTrack::new("r")
                    .with_translations(vec![Keyframe::new(0.0, Vec3::new(60_000.0, 0.0, 0.0))])
                    .with_scales(vec![Keyframe::new(0.0, Vec3::splat(50.0))]),
                BoneTrack::new("c")
                    .with_translations(vec![Keyframe::new(0.0, Vec3::new(60_000.0, 0.0, 0.0))])
                    .with_scales(vec![Keyframe::new(0.0, Vec3::splat(50.0))]),
            ],
            vec![],
        )
        .unwrap();
        let clip_add = AnimClip::new(
            "big_add",
            1.0,
            None,
            vec![
                BoneTrack::new("r")
                    .with_translations(vec![Keyframe::new(0.0, Vec3::new(80_000.0, 0.0, 0.0))]),
            ],
            vec![],
        )
        .unwrap();
        let mut lib = AnimLibrary::new();
        lib.add_skeleton(skel).unwrap();
        lib.add_clip(clip_big).unwrap();
        lib.add_clip(clip_add).unwrap();

        let mut sim = default_sim(&app);
        sim.world
            .try_opaque_mut::<AnimLibrary>()
            .unwrap()
            .replace(lib);
        sim.world.try_resource_mut::<Time>().unwrap().scale = 1e-36;
        let e = sim.world.spawn();
        sim.world.insert(
            e,
            Transform::from_translation(Vec3::new(90_000.0, 0.0, 0.0)),
        );
        sim.world.insert(
            e,
            AnimPlayer::new("big", "big_clip")
                .with_additive("big_add", 1.0, None)
                .with_feet("r", "c"),
        );
        sim.steps(3).unwrap();
        let poses_before = sim.world.try_opaque::<AnimPoseStore>().unwrap().clone();
        let snap = sim.snapshot();
        let mut restored = default_sim(&app);
        restored
            .restore(&snap)
            .expect("composed large pose + tiny dt must restore cleanly");
        assert_eq!(restored.hash().unwrap(), sim.hash().unwrap());
        let poses_after = restored
            .world
            .try_opaque::<AnimPoseStore>()
            .unwrap()
            .clone();
        assert_eq!(poses_after, poses_before);
    }

    // P1 #5: Spring-bone unconditionally stable at tick_hz=15, stiffness=500, damping=100, substeps=1.
    {
        let app = anim_app(15);
        let mut lib = AnimLibrary::new();
        lib.add_skeleton(biped.clone()).unwrap();
        lib.add_clip(AnimClip::procedural_idle("idle", 1.0).unwrap())
            .unwrap();
        let mut sim = default_sim(&app);
        sim.world
            .try_opaque_mut::<AnimLibrary>()
            .unwrap()
            .replace(lib);
        sim.world
            .try_resource_mut::<AnimConfig>()
            .unwrap()
            .spring_substeps = 1;
        let e = sim.world.spawn();
        sim.world.insert(e, Transform::default());
        let mut idle_p = AnimPlayer::new("biped", "idle");
        idle_p.playing = false;
        sim.world.insert(e, idle_p);
        let mut sb = AnimSpringBone::new("hand_r", Vec3::new(0.0, -0.3, 0.0));
        sb.stiffness = 500.0;
        sb.damping = 100.0;
        sim.world.insert(e, sb);
        sim.step().unwrap();
        // Perturb character position to excite spring and verify smooth settling without blowup.
        sim.world
            .try_column_mut::<Transform>()
            .unwrap()
            .get_mut(e)
            .unwrap()
            .translation
            .x = 1.0;
        let mut speeds = Vec::new();
        for _ in 0..30 {
            sim.step().unwrap();
            let s = sim
                .world
                .try_column::<AnimSpringBone>()
                .unwrap()
                .get(e)
                .unwrap()
                .clone();
            let spd = s.tip_vel.length();
            assert!(spd.is_finite() && spd < 50.0, "spring blew up: spd={spd}");
            speeds.push(spd);
        }
        assert!(
            speeds[29] < 0.01,
            "spring should settle smoothly at 15 Hz, final speed={}",
            speeds[29]
        );
    }

    // P1 #6: No vacuous passes on 1-2 ticks or zero-weight IK.
    {
        let app = anim_app(60);
        let mut lib = AnimLibrary::new();
        lib.add_skeleton(biped.clone()).unwrap();
        lib.add_clip(AnimClip::procedural_walk_cycle("walk", 1.0, 1.5, 0.4).unwrap())
            .unwrap();
        let mut sim = default_sim(&app);
        sim.world
            .try_opaque_mut::<AnimLibrary>()
            .unwrap()
            .replace(lib);
        let e = sim.world.spawn();
        sim.world.insert(e, Transform::default());
        sim.world.insert(
            e,
            AnimPlayer::new("biped", "walk").with_feet("foot_l", "foot_r"),
        );
        sim.world.insert(
            e,
            AnimTwoBoneIk::new("hand_l", Vec3::new(0.3, 1.2, 0.3), Vec3::Z)
                .in_world(false)
                .with_weight(0.0),
        );

        sim.step().unwrap();
        assert!(
            !run_assertion(&app, "anim::max_jerk", &sim, json!({ "max": 100.0 })).unwrap()["pass"]
                .as_bool()
                .unwrap()
        );
        assert!(!run_assertion(&app, "anim::max_foot_slide", &sim, json!({ "max": 100.0 })).unwrap()["pass"].as_bool().unwrap());
        assert!(!run_assertion(&app, "anim::no_ik_stretch", &sim, json!({ "max": 100.0 })).unwrap()["pass"].as_bool().unwrap());

        sim.step().unwrap();
        assert!(
            !run_assertion(&app, "anim::max_jerk", &sim, json!({ "max": 100.0 })).unwrap()["pass"]
                .as_bool()
                .unwrap()
        );
        assert!(run_assertion(&app, "anim::max_foot_slide", &sim, json!({ "max": 100.0 })).unwrap()["pass"].as_bool().unwrap());

        sim.step().unwrap();
        assert!(
            run_assertion(&app, "anim::max_jerk", &sim, json!({ "max": 100.0 })).unwrap()["pass"]
                .as_bool()
                .unwrap()
        );
        assert!(!run_assertion(&app, "anim::no_ik_stretch", &sim, json!({ "max": 100.0 })).unwrap()["pass"].as_bool().unwrap());
    }

    // P1 #7: Paused (`dt == 0.0`) validates library, clips, bones, IK chain ancestry, and required Transform.
    {
        let app = anim_app(60);
        let mut lib = AnimLibrary::new();
        lib.add_skeleton(biped.clone()).unwrap();
        lib.add_clip(AnimClip::procedural_idle("idle", 1.0).unwrap())
            .unwrap();

        let make_paused = || {
            let s = default_sim(&app);
            s.world
                .try_opaque_mut::<AnimLibrary>()
                .unwrap()
                .replace(lib.clone());
            s.world.try_resource_mut::<Time>().unwrap().paused = true;
            s
        };

        // Missing skeleton while paused
        let mut s = make_paused();
        let e = s.world.spawn();
        s.world.insert(e, AnimPlayer::new("nope", "idle"));
        assert_eq!(s.step().unwrap_err().code, "E-ANIM");

        // Missing clip while paused
        let mut s = make_paused();
        let e = s.world.spawn();
        s.world.insert(e, AnimPlayer::new("biped", "nope"));
        assert_eq!(s.step().unwrap_err().code, "E-ANIM");

        // Root bone used as 2-bone IK end_bone while paused
        let mut s = make_paused();
        let e = s.world.spawn();
        s.world.insert(e, Transform::default());
        s.world.insert(e, AnimPlayer::new("biped", "idle"));
        s.world
            .insert(e, AnimTwoBoneIk::new("root", Vec3::ZERO, Vec3::Z));
        assert_eq!(s.step().unwrap_err().code, "E-ANIM");

        // World-space IK without Transform while paused
        let mut s = make_paused();
        let e = s.world.spawn();
        s.world.insert(e, AnimPlayer::new("biped", "idle"));
        s.world
            .insert(e, AnimTwoBoneIk::new("hand_l", Vec3::ZERO, Vec3::Z));
        assert_eq!(s.step().unwrap_err().code, "E-ANIM");
    }

    // P1 #8: has_non_bind_motion inspects all keyframes (no 4-point blind spot) AND procedural_idle passes anim::no_bind_flash!
    {
        let app = anim_app(60);
        let spike_at_eighth = AnimClip::new(
            "eighth",
            1.0,
            None,
            vec![BoneTrack::new("chest").with_rotations(vec![
                Keyframe::new(0.0, Quat::IDENTITY),
                Keyframe::new(0.125, quat_from_rotation_x(0.4)),
                Keyframe::new(0.25, Quat::IDENTITY),
                Keyframe::new(1.0, Quat::IDENTITY),
            ])],
            vec![],
        )
        .unwrap();
        assert!(spike_at_eighth.has_non_bind_motion(&biped, 1e-4));

        let mut lib = AnimLibrary::new();
        lib.add_skeleton(biped.clone()).unwrap();
        lib.add_clip(AnimClip::procedural_idle("idle", 1.0).unwrap())
            .unwrap();
        let mut sim = default_sim(&app);
        sim.world
            .try_opaque_mut::<AnimLibrary>()
            .unwrap()
            .replace(lib);
        let e = sim.world.spawn();
        sim.world.insert(e, Transform::default());
        sim.world.insert(e, AnimPlayer::new("biped", "idle"));
        sim.steps(120).unwrap();
        let res = run_assertion(&app, "anim::no_bind_flash", &sim, json!({})).unwrap();
        assert!(
            res["pass"].as_bool().unwrap(),
            "procedural_idle must never false-positive anim::no_bind_flash: {res}"
        );
    }

    // P2 regressions: !playing freezes cross-fade, duplicate t==0 key consistency, skating-in-place ratio.
    {
        let app = anim_app(60);
        let mut lib = AnimLibrary::new();
        lib.add_skeleton(biped.clone()).unwrap();
        lib.add_clip(AnimClip::procedural_idle("idle", 1.0).unwrap())
            .unwrap();
        lib.add_clip(AnimClip::procedural_walk_cycle("walk", 1.0, 1.5, 0.4).unwrap())
            .unwrap();
        let mut sim = default_sim(&app);
        sim.world
            .try_opaque_mut::<AnimLibrary>()
            .unwrap()
            .replace(lib);
        let e = sim.world.spawn();
        sim.world.insert(e, Transform::default());
        let mut p = AnimPlayer::new("biped", "idle");
        p.transition_to("walk", 0.5, LoopMode::Loop, BlendCurve::Linear);
        p.playing = false;
        sim.world.insert(e, p);
        sim.steps(40).unwrap();
        let after = sim
            .world
            .try_column::<AnimPlayer>()
            .unwrap()
            .get(e)
            .unwrap()
            .clone();
        assert_eq!(after.blend_elapsed, 0.0, "!playing must freeze cross-fade");
        assert!(after.prev_clip.is_some());

        // Duplicate keyframe at t == 0.0 uses consistent right-limit semantics.
        let dup_clip = AnimClip::new(
            "dup",
            1.0,
            None,
            vec![BoneTrack::new("root").with_translations(vec![
                Keyframe::new(0.0, Vec3::new(0.0, 0.0, 0.0)),
                Keyframe::new(0.0, Vec3::new(2.0, 0.0, 0.0)),
                Keyframe::new(1.0, Vec3::new(2.0, 0.0, 0.0)),
            ])],
            vec![],
        )
        .unwrap();
        let mut p0 = LocalPose::default();
        let mut p_eps = LocalPose::default();
        dup_clip.sample_into(&biped, 0.0, false, &mut p0);
        dup_clip.sample_into(&biped, 1e-4, false, &mut p_eps);
        assert!((p0.bones[0].translation.x - p_eps.bones[0].translation.x).abs() < 1e-4);

        // MotionAnalyzer flags in-place foot skating even when body_pos is stationary.
        let mut skate_frames = Vec::new();
        for i in 0..10 {
            let x = (i as f32) * 0.1;
            skate_frames.push(MotionFrame {
                dt: 1.0 / 60.0,
                body_pos: Vec3::ZERO,
                body_rot: Quat::IDENTITY,
                model_bones: vec![
                    Trs::from_translation(Vec3::new(x, 0.0, 0.0)),
                    Trs::from_translation(Vec3::new(x, 0.0, 0.0)),
                ],
                local_bones: None,
            });
        }
        let s = MotionAnalyzer::analyze(&skate_frames, Some([0, 1]), None, 1e-4);
        assert!(
            s.slide_ratio > 0.5,
            "in-place skating must report slide_ratio > 0, got {}",
            s.slide_ratio
        );
    }
}

#[test]
fn issue_283_spring_bone_moving_pivot_tip_vel_and_halt_regressions() {
    use scrim_anim::{ModelPose, step_spring_bone};
    use scrim_math::spatial::quat_from_rotation_z;

    let sk = Skeleton::new("bar", vec![Bone::new("rod", None, Trs::IDENTITY)]).unwrap();
    let dt = 1.0_f32 / 30.0;

    // 1. Exact #283 repro across still, +Y (along), -Y (anti-along), +X (across), oblique 3D,
    //    and substeps = 1, 3, 8: reported `spring.tip_vel` must match measured world displacement
    //    velocity `(tip - last) / dt`, conserve rod length `0.4 m`, and keep `(tip_vel - v_pivot) · dir == 0`
    //    on every transient tick `k = 1..=120`.
    for substeps in [1u32, 3, 8] {
        for (name, axis) in [
            ("still", Vec3::ZERO),
            ("along_pos", Vec3::Y),
            ("along_neg", Vec3::NEG_Y),
            ("across", Vec3::X),
            ("oblique", Vec3::new(0.6, 0.8, -0.5)),
        ] {
            let mut spring = AnimSpringBone::new("rod", Vec3::NEG_Y * 0.4);
            spring.gravity = Vec3::ZERO;
            spring.stiffness = 320.0;
            spring.damping = 16.0;
            let mut last_tip = Vec3::ZERO;
            let mut prev_base = Vec3::ZERO;

            for k in 0..=120 {
                let base = axis * (k as f32 * dt);
                let mut local = sk.bind_local_pose();
                let mut model = ModelPose::default();
                sk.eval_model_pose(&local, &mut model);
                step_spring_bone(
                    &sk,
                    &mut local,
                    &mut model,
                    0,
                    base,
                    Quat::IDENTITY,
                    &mut spring,
                    dt,
                    substeps,
                )
                .unwrap();
                let tip = base + model.bones[0].transform_point(spring.tip_offset);
                if k >= 1 {
                    let v_pivot = (base - prev_base) / dt;
                    let dir = spring.tip_rel.normalize();
                    let rel_radial = (spring.tip_vel - v_pivot).dot(dir).abs();
                    assert!(
                        rel_radial < 1e-4,
                        "{name} (substeps={substeps}, k={k}): relative radial speed must be 0, got {rel_radial}"
                    );
                }
                if k == 120 {
                    let measured = (tip - last_tip) / dt;
                    let gap = (measured - spring.tip_vel).length();
                    let length = (tip - base).length();
                    let offset = (tip - (base + spring.tip_offset)).length();
                    assert!(
                        spring.tip_vel.is_finite() && gap < 1e-4,
                        "{name} (substeps={substeps}): measured={measured:?} reported={:?} gap={gap}",
                        spring.tip_vel
                    );
                    assert!(
                        (length - 0.4).abs() < 1e-5,
                        "{name} (substeps={substeps}): rod length drifted to {length}"
                    );
                    if name == "still" || name.starts_with("along") {
                        assert!(
                            offset < 1e-5,
                            "{name} (substeps={substeps}): axial motion must not deflect rod, offset={offset}"
                        );
                    } else {
                        assert!(
                            offset > 0.02,
                            "{name} (substeps={substeps}): transverse motion should trail behind under drag, offset={offset}"
                        );
                    }
                }
                last_tip = tip;
                prev_base = base;
            }
        }
    }

    // 1b. Zero stiffness and zero damping axial motion imparts exact +Y velocity on tick 1.
    {
        let mut spring = AnimSpringBone::new("rod", Vec3::NEG_Y * 0.4);
        spring.gravity = Vec3::ZERO;
        spring.stiffness = 0.0;
        spring.damping = 0.0;
        for k in 0..=2 {
            let base = Vec3::Y * (k as f32 * dt);
            let mut local = sk.bind_local_pose();
            let mut model = ModelPose::default();
            sk.eval_model_pose(&local, &mut model);
            step_spring_bone(
                &sk,
                &mut local,
                &mut model,
                0,
                base,
                Quat::IDENTITY,
                &mut spring,
                dt,
                3,
            )
            .unwrap();
            if k >= 1 {
                assert!(
                    spring.tip_vel.is_finite() && (spring.tip_vel - Vec3::Y).length() < 1e-4,
                    "zero-stiffness/zero-damping rod must carry exact +Y pivot velocity on tick {k}, got {:?}",
                    spring.tip_vel
                );
            }
        }
    }

    // 2. Steady axial translation followed by sudden stop: tip_vel holds 1 m/s along +Y, then
    //    drops immediately to 0 on the very first stationary tick without drift or bounce.
    {
        let mut spring = AnimSpringBone::new("rod", Vec3::NEG_Y * 0.4);
        spring.gravity = Vec3::ZERO;
        spring.stiffness = 320.0;
        spring.damping = 16.0;
        let mut base = Vec3::ZERO;
        for k in 0..=40 {
            if k <= 20 {
                base = Vec3::Y * (k as f32 * dt);
            }
            let mut local = sk.bind_local_pose();
            let mut model = ModelPose::default();
            sk.eval_model_pose(&local, &mut model);
            step_spring_bone(
                &sk,
                &mut local,
                &mut model,
                0,
                base,
                Quat::IDENTITY,
                &mut spring,
                dt,
                3,
            )
            .unwrap();
            if k == 20 {
                assert!(
                    spring.tip_vel.is_finite() && (spring.tip_vel - Vec3::Y).length() < 1e-4,
                    "moving axial tip_vel must be +Y, got {:?}",
                    spring.tip_vel
                );
            }
            if k >= 21 {
                assert!(
                    spring.tip_vel.is_finite() && spring.tip_vel.length() < 1e-5,
                    "stopped axial tip_vel at k={k} must be 0, got {:?}",
                    spring.tip_vel
                );
            }
        }
    }

    // 3. Steady transverse translation followed by sudden stop: tip carries genuine forward
    //    tangential swing momentum (`tip_vel · dir == 0`) on the stop tick and settles cleanly.
    {
        let mut spring = AnimSpringBone::new("rod", Vec3::NEG_Y * 0.4);
        spring.gravity = Vec3::ZERO;
        spring.stiffness = 320.0;
        spring.damping = 16.0;
        let mut base = Vec3::ZERO;
        for k in 0..=120 {
            if k <= 60 {
                base = Vec3::X * (k as f32 * dt);
            }
            let mut local = sk.bind_local_pose();
            let mut model = ModelPose::default();
            sk.eval_model_pose(&local, &mut model);
            step_spring_bone(
                &sk,
                &mut local,
                &mut model,
                0,
                base,
                Quat::IDENTITY,
                &mut spring,
                dt,
                3,
            )
            .unwrap();
            if k == 60 {
                assert!(
                    spring.tip_vel.is_finite() && (spring.tip_vel - Vec3::X).length() < 1e-4,
                    "steady transverse tip_vel must be +X, got {:?}",
                    spring.tip_vel
                );
            }
            if k == 61 {
                let dir = spring.tip_rel.normalize();
                assert!(
                    spring.tip_vel.x > 0.4 && spring.tip_vel.dot(dir).abs() < 1e-4,
                    "sudden transverse stop must preserve purely tangential forward inertia, vel={:?} dir={dir:?}",
                    spring.tip_vel
                );
            }
        }
        assert!(
            spring.tip_vel.is_finite() && spring.tip_vel.length() < 1e-3,
            "transverse swing must settle after halt, got {:?}",
            spring.tip_vel
        );
    }

    // 4. Cone-clamped steady transverse motion (`max_angle_deg = 3.0`, `0.0`, and obtuse `120.0`
    //    where `cos_max < 0`), transient wall-contact `outward <= 0` + azimuthal rim sliding, and
    //    exact antiparallel `dir == -rest_dir`.
    for max_angle_deg in [3.0_f32, 0.0_f32] {
        let mut spring = AnimSpringBone::new("rod", Vec3::NEG_Y * 0.4);
        spring.gravity = Vec3::ZERO;
        spring.stiffness = 100.0;
        spring.damping = 25.0;
        spring.max_angle_deg = max_angle_deg;
        let cos_limit = scrim_math::dmath::cos(max_angle_deg.to_radians()) - 1e-4;
        let mut last_tip = Vec3::ZERO;
        let mut hit_cone_wall = false;
        for k in 0..=120 {
            let base = Vec3::X * (k as f32 * dt * 2.0);
            let mut local = sk.bind_local_pose();
            let mut model = ModelPose::default();
            sk.eval_model_pose(&local, &mut model);
            step_spring_bone(
                &sk,
                &mut local,
                &mut model,
                0,
                base,
                Quat::IDENTITY,
                &mut spring,
                dt,
                3,
            )
            .unwrap();
            let dir = spring.tip_rel.normalize();
            let d = dir.dot(Vec3::NEG_Y);
            assert!(
                d >= cos_limit,
                "cone limit violated for max_angle_deg={max_angle_deg} at k={k}: dot={d}"
            );
            if max_angle_deg > 0.0 && d <= cos_limit + 5e-4 {
                hit_cone_wall = true;
            }
            let tip = base + model.bones[0].transform_point(spring.tip_offset);
            if k == 120 {
                let measured = (tip - last_tip) / dt;
                let gap = (measured - spring.tip_vel).length();
                assert!(
                    spring.tip_vel.is_finite() && gap < 1e-3,
                    "cone-clamped (max_angle_deg={max_angle_deg}): measured={measured:?} reported={:?} gap={gap}",
                    spring.tip_vel
                );
            }
            last_tip = tip;
        }
        if max_angle_deg > 0.0 {
            assert!(
                hit_cone_wall,
                "test setup for max_angle_deg={max_angle_deg} must actually engage the cone wall"
            );
        }
    }

    // 4b. Obtuse cone (`max_angle_deg = 120.0`, `cos_max = -0.5`) pushed by upward wind + lateral
    //     azimuthal velocity: angle clamps to `<= 120°`, outward normal velocity `<= 0`, while
    //     azimuthal Z sliding velocity is preserved cleanly; also check antiparallel `dir == -rest`.
    {
        let mut spring = AnimSpringBone::new("rod", Vec3::NEG_Y * 0.4);
        spring.gravity = Vec3::new(30.0, 95.0, 0.0);
        spring.stiffness = 1.0;
        spring.damping = 0.5;
        spring.max_angle_deg = 120.0;
        let mut local = sk.bind_local_pose();
        let mut model = ModelPose::default();
        sk.eval_model_pose(&local, &mut model);
        step_spring_bone(
            &sk,
            &mut local,
            &mut model,
            0,
            Vec3::ZERO,
            Quat::IDENTITY,
            &mut spring,
            dt,
            3,
        )
        .unwrap();
        // Inject azimuthal +Z velocity once initialized so rim sliding is non-zero.
        spring.tip_vel = Vec3::new(0.0, 0.0, 3.0);
        let mut hit_obtuse_wall = false;
        for _ in 0..40 {
            local = sk.bind_local_pose();
            sk.eval_model_pose(&local, &mut model);
            step_spring_bone(
                &sk,
                &mut local,
                &mut model,
                0,
                Vec3::ZERO,
                Quat::IDENTITY,
                &mut spring,
                dt,
                3,
            )
            .unwrap();
            let dir = spring.tip_rel.normalize();
            let d = dir.dot(Vec3::NEG_Y);
            assert!(
                d >= -0.5 - 1e-4,
                "120 deg obtuse cone violated: dot={d} dir={dir:?}"
            );
            if d <= -0.49 {
                hit_obtuse_wall = true;
                // Outward cone tangent at 120 deg: p_unit * cos(120) - rest * sin(120).
                let perp = (dir - Vec3::NEG_Y * d).normalize();
                let out_n = (perp * (-0.5) - Vec3::NEG_Y * (3.0_f32.sqrt() * 0.5)).normalize();
                assert!(
                    spring.tip_vel.dot(out_n) <= 1e-4,
                    "obtuse cone wall leaked outward velocity: {}",
                    spring.tip_vel.dot(out_n)
                );
            }
        }
        assert!(
            hit_obtuse_wall,
            "test setup must actually engage the 120 deg obtuse cone wall"
        );
        assert!(
            spring.tip_vel.z.abs() > 0.05,
            "azimuthal rim sliding velocity must not be zeroed by cone wall, got {:?}",
            spring.tip_vel
        );

        // Exact antiparallel `dir == -rest_dir` (+Y when rest is -Y) remains finite, conserved,
        // and clamped inside the 120 deg cone.
        spring.tip_rel = Vec3::Y * 0.4;
        spring.tip_pos = Vec3::Y * 0.4;
        spring.tip_vel = Vec3::ZERO;
        spring.gravity = Vec3::ZERO;
        local = sk.bind_local_pose();
        sk.eval_model_pose(&local, &mut model);
        step_spring_bone(
            &sk,
            &mut local,
            &mut model,
            0,
            Vec3::ZERO,
            Quat::IDENTITY,
            &mut spring,
            dt,
            3,
        )
        .unwrap();
        assert!(spring.tip_pos.is_finite() && spring.tip_vel.is_finite());
        assert!((spring.tip_rel.length() - 0.4).abs() < 1e-5);
        assert!(
            spring.tip_rel.normalize().dot(Vec3::NEG_Y) >= -0.5 - 1e-4,
            "antiparallel fallback must lie within the 120 deg cone, got {:?}",
            spring.tip_rel
        );
    }

    // 5. Rotating parent pivot (stationary body_pos, spinning body_rot with offset child bone):
    //    `(tip_vel - v_pivot) · dir == 0` holds strictly across the circular arc.
    {
        let arm = Skeleton::new(
            "arm",
            vec![
                Bone::new("root", None, Trs::IDENTITY),
                Bone::new("tassel", Some(0), Trs::from_translation(Vec3::X * 0.6)),
            ],
        )
        .unwrap();
        let mut spring = AnimSpringBone::new("tassel", Vec3::NEG_Y * 0.35);
        spring.gravity = Vec3::new(0.0, -9.81, 0.0);
        spring.stiffness = 120.0;
        spring.damping = 8.0;
        let omega = 2.0_f32;
        let mut prev_origin = Vec3::ZERO;
        for k in 0..=60 {
            let rot = quat_from_rotation_y(omega * (k as f32) * dt);
            let mut local = arm.bind_local_pose();
            let mut model = ModelPose::default();
            arm.eval_model_pose(&local, &mut model);
            let origin = quat_rotate_vec3(rot, model.bones[1].translation);
            step_spring_bone(
                &arm,
                &mut local,
                &mut model,
                1,
                Vec3::ZERO,
                rot,
                &mut spring,
                dt,
                3,
            )
            .unwrap();
            if k >= 1 {
                let v_pivot = (origin - prev_origin) / dt;
                let dir = spring.tip_rel.normalize();
                let rel_radial = (spring.tip_vel - v_pivot).dot(dir).abs();
                assert!(
                    rel_radial < 1e-4,
                    "rotating pivot k={k}: relative radial velocity must be 0, got {rel_radial}"
                );
            }
            prev_origin = origin;
        }
    }

    // 6. Paused `dt == 0.0` semantics (uninitialized no-op; initialized preserves state AND
    //    cone-clamps pose even across a 180° body flip) + atomic `E-ANIM` rejection of invalid
    //    dt, degenerate quaternions (`body_rot`, bone rotation, AND parent rotation), and bad fields.
    {
        // Uninitialized `dt == 0.0` leaves spring untouched.
        let mut uninit = AnimSpringBone::new("rod", Vec3::NEG_Y * 0.4);
        let uninit_before = uninit.clone();
        let mut local = sk.bind_local_pose();
        let mut model = ModelPose::default();
        sk.eval_model_pose(&local, &mut model);
        step_spring_bone(
            &sk,
            &mut local,
            &mut model,
            0,
            Vec3::ZERO,
            Quat::IDENTITY,
            &mut uninit,
            0.0,
            3,
        )
        .unwrap();
        assert_eq!(uninit, uninit_before);

        // Initialized `dt == 0.0` preserves state AND enforces `max_angle_deg` if body rotates.
        let mut spring = AnimSpringBone::new("rod", Vec3::NEG_Y * 0.4);
        spring.gravity = Vec3::ZERO;
        spring.max_angle_deg = 15.0;
        step_spring_bone(
            &sk,
            &mut local,
            &mut model,
            0,
            Vec3::ZERO,
            Quat::IDENTITY,
            &mut spring,
            dt,
            3,
        )
        .unwrap();
        step_spring_bone(
            &sk,
            &mut local,
            &mut model,
            0,
            Vec3::Y * dt,
            Quat::IDENTITY,
            &mut spring,
            dt,
            3,
        )
        .unwrap();
        let before_pause = spring.clone();
        assert!((before_pause.tip_vel - Vec3::Y).length() < 1e-4);

        // 90° and 180° body flips at `dt == 0.0`: state stays identical AND solved bone stays <= 15°.
        for flip_rot in [
            quat_from_rotation_z(std::f32::consts::FRAC_PI_2),
            quat_from_rotation_x(std::f32::consts::PI),
        ] {
            let mut local_p = sk.bind_local_pose();
            let mut model_p = ModelPose::default();
            sk.eval_model_pose(&local_p, &mut model_p);
            step_spring_bone(
                &sk,
                &mut local_p,
                &mut model_p,
                0,
                Vec3::new(0.0, -1.0, 0.0),
                flip_rot,
                &mut spring,
                0.0,
                3,
            )
            .unwrap();
            assert_eq!(
                spring, before_pause,
                "dt == 0.0 must preserve tip_pos, tip_vel, tip_rel, and prev_origin"
            );
            let solved_dir = quat_rotate_vec3(
                scrim_math::spatial::quat_mul(flip_rot, model_p.bones[0].rotation),
                Vec3::NEG_Y,
            )
            .normalize();
            let rest_dir = quat_rotate_vec3(flip_rot, Vec3::NEG_Y).normalize();
            assert!(
                solved_dir.dot(rest_dir) >= scrim_math::dmath::cos(15.0_f32.to_radians()) - 1e-4,
                "dt == 0.0 pose violated max_angle_deg=15: dot={}",
                solved_dir.dot(rest_dir)
            );
        }

        // Invalid dt and bad spring state fail atomically.
        let before_all = (local.clone(), model.clone(), spring.clone());
        for bad_dt in [-0.01_f32, f32::NAN, f32::INFINITY] {
            let err = step_spring_bone(
                &sk,
                &mut local,
                &mut model,
                0,
                Vec3::Y * dt,
                Quat::IDENTITY,
                &mut spring,
                bad_dt,
                3,
            )
            .unwrap_err();
            assert_eq!(err.code, "E-ANIM");
            assert_eq!((local.clone(), model.clone(), spring.clone()), before_all);
        }

        // Standalone negative checks for initialized `prev_origin`/`tip_pos` bounds & NaN fields,
        // plus invalid scalar parameters (`tip_offset`, `stiffness`, `damping`, `max_angle_deg`).
        let mut bad_cases = Vec::new();
        let mut s_inf_origin = spring.clone();
        s_inf_origin.prev_origin = Vec3::new(f32::INFINITY, 0.0, 0.0);
        bad_cases.push(s_inf_origin);
        let mut s_oob_origin = spring.clone();
        s_oob_origin.prev_origin = Vec3::new(2e9, 0.0, 0.0);
        bad_cases.push(s_oob_origin);
        let mut s_oob_pos = spring.clone();
        s_oob_pos.tip_pos = Vec3::new(2e9, 0.0, 0.0);
        bad_cases.push(s_oob_pos);
        let mut s_nan_rel = spring.clone();
        s_nan_rel.tip_rel = Vec3::new(f32::NAN, 0.0, 0.0);
        bad_cases.push(s_nan_rel);
        let mut s_nan_vel = spring.clone();
        s_nan_vel.tip_vel = Vec3::new(0.0, f32::NAN, 0.0);
        bad_cases.push(s_nan_vel);
        let mut s_nan_pos = spring.clone();
        s_nan_pos.tip_pos = Vec3::new(0.0, 0.0, f32::NAN);
        bad_cases.push(s_nan_pos);
        let mut s_tiny_off = spring.clone();
        s_tiny_off.tip_offset = Vec3::new(1e-6, 0.0, 0.0);
        bad_cases.push(s_tiny_off);
        let mut s_neg_k = spring.clone();
        s_neg_k.stiffness = -1.0;
        bad_cases.push(s_neg_k);
        let mut s_neg_c = spring.clone();
        s_neg_c.damping = -1.0;
        bad_cases.push(s_neg_c);
        let mut s_bad_ang = spring.clone();
        s_bad_ang.max_angle_deg = 200.0;
        bad_cases.push(s_bad_ang);
        for mut bad_spring in bad_cases {
            let (l0, m0) = (local.clone(), model.clone());
            let expected_bits = (
                bad_spring.tip_pos.to_array().map(f32::to_bits),
                bad_spring.tip_vel.to_array().map(f32::to_bits),
                bad_spring.prev_origin.to_array().map(f32::to_bits),
                bad_spring.tip_rel.to_array().map(f32::to_bits),
            );
            let err = step_spring_bone(
                &sk,
                &mut local,
                &mut model,
                0,
                Vec3::Y * dt,
                Quat::IDENTITY,
                &mut bad_spring,
                dt,
                3,
            )
            .unwrap_err();
            assert_eq!(err.code, "E-ANIM");
            assert_eq!((local.clone(), model.clone()), (l0, m0));
            assert_eq!(
                (
                    bad_spring.tip_pos.to_array().map(f32::to_bits),
                    bad_spring.tip_vel.to_array().map(f32::to_bits),
                    bad_spring.prev_origin.to_array().map(f32::to_bits),
                    bad_spring.tip_rel.to_array().map(f32::to_bits),
                ),
                expected_bits
            );
        }

        // Degenerate quaternions (zero, NaN, 1e-20, 1e20, and exact Pass 2 P1 #1 pairwise-dot4
        // overflow quaternion) on body_rot, bone, AND parent fail atomically across `dt > 0` and `0`.
        let chain = Skeleton::new(
            "chain",
            vec![
                Bone::new("root", None, Trs::IDENTITY),
                Bone::new("child", Some(0), Trs::from_translation(Vec3::X * 0.5)),
            ],
        )
        .unwrap();
        let bad_quats = [
            Quat::from_xyzw(0.0, 0.0, 0.0, 0.0),
            Quat::from_xyzw(f32::NAN, 0.0, 0.0, 1.0),
            Quat::from_xyzw(1e-20, 0.0, 0.0, 0.0),
            Quat::from_xyzw(1e20, 0.0, 0.0, 0.0),
            Quat::from_xyzw(
                f32::from_bits(0x5f7f_ffff),
                f32::from_bits(0x5980_0000),
                f32::from_bits(0x5900_0000),
                f32::from_bits(0x5900_0000),
            ),
        ];
        let trs_bit_eq = |a: &Trs, b: &Trs| -> bool {
            a.translation.to_array().map(f32::to_bits) == b.translation.to_array().map(f32::to_bits)
                && a.rotation.to_array().map(f32::to_bits)
                    == b.rotation.to_array().map(f32::to_bits)
                && a.scale.to_array().map(f32::to_bits) == b.scale.to_array().map(f32::to_bits)
        };
        for test_dt in [dt, 0.0] {
            for &bq in &bad_quats {
                let mut sp = AnimSpringBone::new("child", Vec3::NEG_Y * 0.3);
                sp.initialized = true;
                sp.tip_rel = Vec3::NEG_Y * 0.3;
                sp.tip_pos = Vec3::new(0.5, -0.3, 0.0);
                sp.prev_origin = Vec3::new(0.5, 0.0, 0.0);

                // Bad body_rot
                let mut l = chain.bind_local_pose();
                let mut m = ModelPose::default();
                chain.eval_model_pose(&l, &mut m);
                let snap = (l.clone(), m.clone(), sp.clone());
                let err = step_spring_bone(
                    &chain,
                    &mut l,
                    &mut m,
                    1,
                    Vec3::ZERO,
                    bq,
                    &mut sp,
                    test_dt,
                    3,
                )
                .unwrap_err();
                assert_eq!(err.code, "E-ANIM");
                assert!(err.message.contains("body_rot"), "{}", err.message);
                assert_eq!((l, m, sp.clone()), snap);

                // Bad bone rotation
                let mut l = chain.bind_local_pose();
                let mut m = ModelPose::default();
                chain.eval_model_pose(&l, &mut m);
                m.bones[1].rotation = bq;
                let (l0, m0, sp0) = (l.clone(), m.clone(), sp.clone());
                let err = step_spring_bone(
                    &chain,
                    &mut l,
                    &mut m,
                    1,
                    Vec3::ZERO,
                    Quat::IDENTITY,
                    &mut sp,
                    test_dt,
                    3,
                )
                .unwrap_err();
                assert_eq!(err.code, "E-ANIM");
                assert!(
                    err.message.contains("model bone rotation"),
                    "{}",
                    err.message
                );
                assert_eq!(l, l0);
                assert_eq!(sp, sp0);
                assert!(m.bones.iter().zip(&m0.bones).all(|(a, b)| trs_bit_eq(a, b)));

                // Bad parent rotation
                let mut l = chain.bind_local_pose();
                let mut m = ModelPose::default();
                chain.eval_model_pose(&l, &mut m);
                m.bones[0].rotation = bq;
                let (l0, m0, sp0) = (l.clone(), m.clone(), sp.clone());
                let err = step_spring_bone(
                    &chain,
                    &mut l,
                    &mut m,
                    1,
                    Vec3::ZERO,
                    Quat::IDENTITY,
                    &mut sp,
                    test_dt,
                    3,
                )
                .unwrap_err();
                assert_eq!(err.code, "E-ANIM");
                assert!(
                    err.message.contains("parent model bone rotation"),
                    "{}",
                    err.message
                );
                assert_eq!(l, l0);
                assert_eq!(sp, sp0);
                assert!(m.bones.iter().zip(&m0.bones).all(|(a, b)| trs_bit_eq(a, b)));
            }
        }
    }

    // 7. Full ECS Sim snapshot/restore mid-motion + paused `Time::paused = true` with moving
    //    `Transform` + `AnimSpringBone` reflection JSON get/set & `E-RANGE` bounds.
    {
        let app = anim_app(30);
        let mut lib = AnimLibrary::new();
        lib.add_skeleton(sk.clone()).unwrap();
        lib.add_clip(AnimClip::new("idle", 1.0, None, vec![], vec![]).unwrap())
            .unwrap();

        let make_sim = || {
            let mut sim = default_sim(&app);
            sim.world
                .try_opaque_mut::<AnimLibrary>()
                .unwrap()
                .replace(lib.clone());
            let e = sim.world.spawn();
            sim.world.insert(e, Transform::default());
            sim.world.insert(e, AnimPlayer::new("bar", "idle"));
            let mut sb = AnimSpringBone::new("rod", Vec3::NEG_Y * 0.4);
            sb.gravity = Vec3::ZERO;
            sb.stiffness = 320.0;
            sb.damping = 16.0;
            sim.world.insert(e, sb);
            (sim, e)
        };

        let (mut full, e_full) = make_sim();
        let (mut split, e_split) = make_sim();
        for k in 0..40 {
            let y = (k as f32) * dt;
            full.world
                .try_column_mut::<Transform>()
                .unwrap()
                .get_mut(e_full)
                .unwrap()
                .translation
                .y = y;
            full.step().unwrap();
        }
        for k in 0..20 {
            let y = (k as f32) * dt;
            split
                .world
                .try_column_mut::<Transform>()
                .unwrap()
                .get_mut(e_split)
                .unwrap()
                .translation
                .y = y;
            split.step().unwrap();
        }
        let snap = split.snapshot();
        let (mut restored, _) = make_sim();
        restored.restore(&snap).unwrap();
        for k in 20..40 {
            let y = (k as f32) * dt;
            restored
                .world
                .try_column_mut::<Transform>()
                .unwrap()
                .get_mut(e_split)
                .unwrap()
                .translation
                .y = y;
            restored.step().unwrap();
        }
        assert_eq!(restored.hash().unwrap(), full.hash().unwrap());
        let sb_full = full
            .world
            .try_column::<AnimSpringBone>()
            .unwrap()
            .get(e_full)
            .unwrap()
            .clone();
        let sb_rest = restored
            .world
            .try_column::<AnimSpringBone>()
            .unwrap()
            .get(e_split)
            .unwrap()
            .clone();
        assert_eq!(sb_rest, sb_full);
        assert!(
            sb_full.tip_vel.is_finite() && (sb_full.tip_vel - Vec3::Y).length() < 1e-4,
            "ECS moving spring tip_vel must track +Y velocity, got {:?}",
            sb_full.tip_vel
        );

        // Paused ECS tick leaves spring state unchanged even if Transform moves while paused.
        full.world.try_resource_mut::<Time>().unwrap().paused = true;
        full.world
            .try_column_mut::<Transform>()
            .unwrap()
            .get_mut(e_full)
            .unwrap()
            .translation
            .y += 1.0;
        full.step().unwrap();
        let sb_paused = full
            .world
            .try_column::<AnimSpringBone>()
            .unwrap()
            .get(e_full)
            .unwrap()
            .clone();
        assert_eq!(sb_paused, sb_full);

        // Reflected JSON get/set and E-RANGE check on `prev_origin` and `tip_rel`.
        let mut rsb = AnimSpringBone::new("rod", Vec3::NEG_Y * 0.4);
        rsb.set("prev_origin", &json!([100_000.5, 0.0, 0.0]))
            .unwrap();
        assert_eq!(
            rsb.get("prev_origin").unwrap(),
            json!([100_000.5, 0.0, 0.0])
        );
        assert_eq!(
            rsb.set("prev_origin", &json!([2_000_000_000.0, 0.0, 0.0]))
                .unwrap_err()
                .code,
            "E-RANGE"
        );
        assert_eq!(
            rsb.set("tip_rel", &json!([25.0, 0.0, 0.0]))
                .unwrap_err()
                .code,
            "E-RANGE"
        );
    }

    // 8. Pass 1 P1 #1 boundary coordinates (`MAX_ANIM_COORD = 100_000 m`), tiny `1 mm` tip at
    //    large coordinates, `MAX_POSE_COORD` explicit rejection, and teleport + post-teleport settling.
    {
        // Exact Pass 1 P1 #1 counterexample: stationary at `(100_000.0, 0, 0)` with `tip_offset = (0.4, -0.3, 0)`
        // and `max_angle_deg = 10.0`: zero phantom velocity, exact 0.5 m rod length, and 0° deflection.
        let mut spring = AnimSpringBone::new("rod", Vec3::new(0.4, -0.3, 0.0));
        spring.gravity = Vec3::ZERO;
        spring.stiffness = 320.0;
        spring.damping = 16.0;
        spring.max_angle_deg = 10.0;
        let boundary = Vec3::new(100_000.0, 0.0, 0.0);
        for _ in 0..=20 {
            let mut local = sk.bind_local_pose();
            let mut model = ModelPose::default();
            sk.eval_model_pose(&local, &mut model);
            step_spring_bone(
                &sk,
                &mut local,
                &mut model,
                0,
                boundary,
                Quat::IDENTITY,
                &mut spring,
                dt,
                3,
            )
            .unwrap();
        }
        assert!(
            spring.tip_vel.length() < 1e-6,
            "stationary boundary bone must have zero tip_vel, got {:?}",
            spring.tip_vel
        );
        assert!(
            (spring.tip_rel.length() - 0.5).abs() < 1e-5,
            "boundary bone must preserve 0.5 m rod length, got {}",
            spring.tip_rel.length()
        );
        let rest_dir = Vec3::new(0.4, -0.3, 0.0).normalize();
        assert!(
            spring.tip_rel.normalize().dot(rest_dir)
                >= scrim_math::dmath::cos(10.0_f32.to_radians()),
            "boundary bone violated 10 deg cone limit: rel={:?}",
            spring.tip_rel
        );

        // Moving ALONG the large X axis across `100_000.0 -> 100_004.0` with a tiny `1 mm` tip:
        // `tip_rel` preserves exact `1 mm` length without `f32` collapse and `tip_vel` tracks +X.
        let mut tiny = AnimSpringBone::new("rod", Vec3::new(0.001, 0.0, 0.0));
        tiny.gravity = Vec3::ZERO;
        tiny.stiffness = 320.0;
        tiny.damping = 16.0;
        for k in 0..=60 {
            // Move by 1/8 m per tick (exact in f32 at 100_000 m, speed = 3.75 m/s).
            let base = Vec3::new(100_000.0 + (k as f32) * 0.125, 0.0, 0.0);
            let mut local = sk.bind_local_pose();
            let mut model = ModelPose::default();
            sk.eval_model_pose(&local, &mut model);
            step_spring_bone(
                &sk,
                &mut local,
                &mut model,
                0,
                base,
                Quat::IDENTITY,
                &mut tiny,
                dt,
                3,
            )
            .unwrap();
        }
        assert!(
            (tiny.tip_rel.length() - 0.001).abs() < 1e-6,
            "1 mm tip at 100_000 m must not collapse, got {}",
            tiny.tip_rel.length()
        );
        assert!(
            (tiny.tip_vel - Vec3::new(3.75, 0.0, 0.0)).length() < 1e-3,
            "large-X moving tip_vel must track 3.75 m/s along +X, got {:?}",
            tiny.tip_vel
        );

        // Exceeding exact `f64` `MAX_POSE_COORD - tip_len` fails loudly and atomically with E-ANIM
        // (including `f32`-absorbed `(1e9, 0, 0) + (10, 10, 10)` and `(999_999_872, 0, 0) + (0, 160, 0)`).
        for (pos_oob, off_oob) in [
            (Vec3::new(2e9, 0.0, 0.0), Vec3::new(0.001, 0.0, 0.0)),
            (Vec3::new(1e9, 0.0, 0.0), Vec3::new(10.0, 10.0, 10.0)),
            (
                Vec3::new(999_999_872.0, 0.0, 0.0),
                Vec3::new(0.0, 160.0, 0.0),
            ),
        ] {
            let mut local = sk.bind_local_pose();
            let mut model = ModelPose::default();
            sk.eval_model_pose(&local, &mut model);
            let mut sp = AnimSpringBone::new("rod", off_oob);
            let snap = (local.clone(), model.clone(), sp.clone());
            let err = step_spring_bone(
                &sk,
                &mut local,
                &mut model,
                0,
                pos_oob,
                Quat::IDENTITY,
                &mut sp,
                dt,
                3,
            )
            .unwrap_err();
            assert_eq!(err.code, "E-ANIM");
            assert_eq!((local, model, sp), snap);
        }

        // Instantaneous 1000 m teleport clamps velocity <= 500 m/s, conserves rod length,
        // and settles smoothly on subsequent ticks `k + 1..`.
        let mut tele = AnimSpringBone::new("rod", Vec3::NEG_Y * 0.4);
        tele.gravity = Vec3::ZERO;
        tele.stiffness = 320.0;
        tele.damping = 16.0;
        let tele_start = Vec3::new(50_000.0, 0.0, 0.0);
        let mut l = sk.bind_local_pose();
        let mut m = ModelPose::default();
        sk.eval_model_pose(&l, &mut m);
        step_spring_bone(
            &sk,
            &mut l,
            &mut m,
            0,
            tele_start,
            Quat::IDENTITY,
            &mut tele,
            dt,
            3,
        )
        .unwrap();

        let tele_end = Vec3::new(51_000.0, 1.0, 0.0);
        for step_i in 0..=60 {
            l = sk.bind_local_pose();
            sk.eval_model_pose(&l, &mut m);
            step_spring_bone(
                &sk,
                &mut l,
                &mut m,
                0,
                tele_end,
                Quat::IDENTITY,
                &mut tele,
                dt,
                3,
            )
            .unwrap();
            assert!(
                tele.tip_vel.is_finite() && tele.tip_vel.length() <= 500.0 + 1e-3,
                "post-teleport step {step_i}: tip_vel must stay clamped <= 500 m/s, got {:?}",
                tele.tip_vel
            );
            assert!(
                (tele.tip_rel.length() - 0.4).abs() < 1e-5,
                "post-teleport step {step_i}: rod length must stay 0.4 m, got {}",
                tele.tip_rel.length()
            );
        }
        assert!(
            tele.tip_vel.length() < 0.05,
            "post-teleport spring must settle smoothly, got {:?}",
            tele.tip_vel
        );

        // `AnimSpringBone::validate` rejects out-of-range `prev_origin` and `tip_rel`.
        let mut bad_sb = AnimSpringBone::new("rod", Vec3::NEG_Y * 0.4);
        bad_sb.prev_origin = Vec3::new(2e9, 0.0, 0.0);
        assert_eq!(
            bad_sb
                .validate(scrim_core::Entity {
                    index: 0,
                    generation: 0,
                })
                .unwrap_err()
                .code,
            "E-ANIM"
        );
        bad_sb.prev_origin = Vec3::ZERO;
        bad_sb.tip_rel = Vec3::new(25.0, 0.0, 0.0);
        assert_eq!(
            bad_sb
                .validate(scrim_core::Entity {
                    index: 0,
                    generation: 0,
                })
                .unwrap_err()
                .code,
            "E-ANIM"
        );
    }
}
