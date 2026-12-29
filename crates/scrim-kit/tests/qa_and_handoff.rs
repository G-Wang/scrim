#![forbid(unsafe_code)]

use scrim_anim::{
    AttachmentSampleSphere, Bone, ModelPose, MotionAnalyzer, MotionFrame, Skeleton, SkinPalette,
    Trs,
};
use scrim_core::glam::{Quat, Vec3};
use scrim_core::{App, Config, Ctx, Error, Transform};
use scrim_kit::handoff::{
    HandoffMode, PropHandoffState, ReleaseConfig, bone_world_pose, finite_difference_twist,
    record_attached_sample, release_attached_body, world_point_velocity,
};
use scrim_kit::rig::{LandmarkSurfaceSpec, audit_contact_pads_against_landmarks};
use scrim_kit::sdf_qa::PointSdfClearanceAccumulator;
use scrim_math::dmath::max_f64;
use scrim_math::sdf::{SdfNode, SdfPrimitive};
use scrim_math::spatial::{quat_from_axis_angle, quat_mul, quat_rotate_vec3};
use scrim_physics::{ANGULAR_PLUGIN, AngularBody, BodyKind, Collider, PhysicsConfig, RigidBody};
use scrim_render_ir::{
    Camera, Frame, Instance, Material, Primitive, SkinInfluence, TierADeformParams, Vertex,
    skin_vertices_dqs_into,
};

const FIXTURE_TICK_HZ: u32 = 60;
const FIXTURE_DT: f64 = 1.0 / (FIXTURE_TICK_HZ as f64);
const FIXTURE_RELEASE_TICK: u64 = 5;
const PARENT_P0: Vec3 = Vec3::new(1.0, 1.2, -0.5);
const PARENT_V: Vec3 = Vec3::new(1.5, 0.25, -0.4);
const PARENT_OMEGA_Y: f32 = 2.4;
const GRIP_OFFSET: Vec3 = Vec3::new(0.08, 0.14, -0.06);

fn two_bone_arm() -> Skeleton {
    Skeleton::new(
        "two_bone_arm",
        vec![
            Bone::new("shoulder", None, Trs::from_translation(Vec3::ZERO)),
            Bone::new(
                "wrist",
                Some(0),
                Trs::from_translation(Vec3::new(0.40, 0.0, 0.0)),
            ),
        ],
    )
    .expect("2-bone arm skeleton")
}

fn eval_parent_and_wrist(tick: u64) -> (Vec3, Quat, ModelPose, SkinPalette) {
    let t = (tick as f64) * FIXTURE_DT;
    let p_pos = PARENT_P0 + PARENT_V * (t as f32);
    let p_rot = quat_from_axis_angle(Vec3::Y, (f64::from(PARENT_OMEGA_Y) * t) as f32);
    let skel = two_bone_arm();
    let mut local = skel.bind_local_pose();
    // Constant posed elbow bend so the weapon sits off-axis in parent space.
    local.bones[1].rotation = quat_from_axis_angle(Vec3::Z, 0.55);
    let mut model = ModelPose::default();
    let mut palette = SkinPalette::default();
    skel.eval_model_pose(&local, &mut model);
    skel.eval_skin_palette(&model, &mut palette);
    (p_pos, p_rot, model, palette)
}

fn grip_local_rot() -> Quat {
    quat_from_axis_angle(Vec3::Z, 0.35)
}

/// Reflected pure simulation system driving attached weapon sampling & once-only release.
fn drive_handoff_system(ctx: &mut Ctx<'_>) -> Result<(), Error> {
    let tick = ctx.tick();
    let (p_pos, p_rot, model, _) = eval_parent_and_wrist(tick);
    let (w_pos, w_rot) =
        bone_world_pose(p_pos, p_rot, model.bones[1], GRIP_OFFSET, grip_local_rot())?;

    let mut states = ctx.write::<PropHandoffState>()?;
    let mut tfs = ctx.write::<Transform>()?;
    let mut rbs = ctx.write::<RigidBody>()?;
    let mut angs = ctx.write::<AngularBody>()?;

    for (entity, mut st) in states.iter_mut() {
        if st.mode == HandoffMode::Attached {
            record_attached_sample(&mut st, tick, w_pos, w_rot)?;
            if let Some(mut tf) = tfs.get_mut(entity) {
                tf.translation = w_pos;
                tf.rotation = w_rot;
                tf.scale = Vec3::ONE;
            }
        }
        // Deliberately keep invoking release on tick >= FIXTURE_RELEASE_TICK to prove once-only idempotency!
        if tick >= FIXTURE_RELEASE_TICK
            && let (Some(mut tf), Some(mut rb), Some(mut ang)) = (
                tfs.get_mut(entity),
                rbs.get_mut(entity),
                angs.get_mut(entity),
            )
        {
            let release_cfg = ReleaseConfig {
                mass: 1.25,
                gravity_scale: 1.0,
                // Perpendicular lever arm (+X = 0.15 m) with +Y impulse (0.5 N*s) -> r x J = +0.075 N*m*s around +Z.
                extra_impulse: Some((Vec3::new(0.0, 0.5, 0.0), w_pos + Vec3::new(0.15, 0.0, 0.0))),
            };
            let _ = release_attached_body(
                &mut st,
                tick,
                FIXTURE_DT,
                &mut tf,
                &mut rb,
                &mut ang,
                &release_cfg,
            )?;
        }
    }
    Ok(())
}

/// Flagship cross-crate acceptance fixture requested in #181 (exercising #124 + #143 together):
/// - Weapon held off-axis under a rotated, translating parent (linear + angular velocity).
/// - Snapshot on the tick before release AND right after release.
/// - Verifies world-space anchor AND blade-tip velocities (including parent angular `ω × r`),
///   exactly one release across rollback/replay, zero re-trigger after post-release rollback,
///   and a second camera render during hit-stop that neither advances the previous sample nor
///   releases the prop again, while checking deformed vertices against the weapon SDF.
#[test]
fn off_axis_weapon_handoff_snapshot_rollback_hitstop_dual_camera_and_dqs_sdf_qa() {
    const TICK_HZ: u32 = FIXTURE_TICK_HZ;
    const DT: f64 = FIXTURE_DT;
    const RELEASE_TICK: u64 = FIXTURE_RELEASE_TICK;

    let parent_p0 = PARENT_P0;
    let parent_v = PARENT_V;
    let parent_omega_y = PARENT_OMEGA_Y;
    let parent_omega = Vec3::new(0.0, parent_omega_y, 0.0);
    let grip_offset = GRIP_OFFSET;
    let grip_local_rot = grip_local_rot();
    let tip_local_offset = Vec3::new(0.0, 0.65, 0.0);

    let mut app = App::new();
    app.tick_hz = TICK_HZ;
    app.plugin(&ANGULAR_PLUGIN);
    app.component::<PropHandoffState>();
    app.system("kit::handoff", drive_handoff_system)
        .writes::<PropHandoffState>()
        .writes::<Transform>()
        .writes::<RigidBody>()
        .writes::<AngularBody>();
    app.schedule(
        r#"
        [[tick]]
        name = "kit::handoff"
        before = ["physics::step"]
        "#,
    )
    .unwrap();

    let mut sim = app.build(&Config::default()).unwrap();
    sim.world
        .try_resource_mut::<PhysicsConfig>()
        .unwrap()
        .floor_y = Some(-5.0);

    let weapon = sim.world.spawn();
    let (init_pos, init_rot, _, _) = eval_parent_and_wrist(0);
    let (w0, r0) = bone_world_pose(
        init_pos,
        init_rot,
        two_bone_arm().bones()[1].bind_local,
        grip_offset,
        grip_local_rot,
    )
    .unwrap();
    sim.world.insert(
        weapon,
        Transform {
            translation: w0,
            rotation: r0,
            scale: Vec3::ONE,
        },
    );
    sim.world.insert(weapon, RigidBody::kinematic());
    sim.world
        .insert(weapon, AngularBody::solid_cylinder_y(1.25, 0.03, 0.35));
    sim.world.insert(weapon, Collider::cylinder(0.03, 0.35));
    sim.world.insert(weapon, PropHandoffState::default());

    // Step 5 times (executes ctx.tick() = 0..=4; sim.tick() advances to 5, immediately BEFORE release at ctx.tick() = 5).
    for _ in 0..5 {
        sim.step().unwrap();
    }
    assert_eq!(sim.tick(), 5);
    let pre_state = sim
        .world
        .try_column::<PropHandoffState>()
        .unwrap()
        .get(weapon)
        .unwrap()
        .clone();
    assert_eq!(pre_state.mode, HandoffMode::Attached);
    assert!(pre_state.has_prev_sample);
    assert_eq!(pre_state.last_sample_tick, 4);
    assert_eq!(pre_state.prev_sample_tick, 3);

    // Hit-stop check right before release: render from TWO distinct cameras AND re-invoke record_attached_sample
    // at frozen tick 4 -> must neither mutate prev_world_pos nor release the prop nor perturb Sim::hash!
    let pre_hash = sim.hash();
    let pre_release_snap = sim.snapshot();
    {
        let mut hitstop_state = pre_state.clone();
        let advanced = record_attached_sample(
            &mut hitstop_state,
            4,
            Vec3::new(999.0, 999.0, 999.0),
            Quat::IDENTITY,
        )
        .unwrap();
        assert!(
            !advanced,
            "hit-stop same-tick call must not advance previous sample"
        );
        assert_eq!(hitstop_state, pre_state);

        let build_cam_frame = |eye: Vec3| -> Frame {
            let tf = sim
                .world
                .try_column::<Transform>()
                .unwrap()
                .get(weapon)
                .unwrap()
                .clone();
            let mut f = Frame::from_sim(&sim).unwrap();
            f.camera = Camera {
                eye,
                target: tf.translation,
                up: Vec3::Y,
                fov_y_deg: 45.0,
                near: 0.1,
                far: 50.0,
            };
            f.instances.push(Instance::new(
                1,
                "weapon",
                Primitive::capsule(0.03, 0.35),
                tf.translation,
                Material::default(),
            ));
            f
        };
        let hash_cam_a = build_cam_frame(Vec3::new(3.0, 2.0, 3.0)).ir_hash().unwrap();
        let hash_cam_b = build_cam_frame(Vec3::new(-2.0, 2.5, 4.0))
            .ir_hash()
            .unwrap();
        assert_ne!(
            hash_cam_a, hash_cam_b,
            "two distinct cameras produce distinct Frame IR"
        );
        assert_eq!(
            sim.hash(),
            pre_hash,
            "dual-camera hit-stop render must not perturb Sim::hash"
        );
    }

    // Verify exact world-space anchor and blade-tip velocities at release tick 5 BEFORE physics integration:
    // compute expected chordal & analytic `v_p + omega_p x r` velocities across ticks 4 -> 5.
    let (p4, r4, m4, _) = eval_parent_and_wrist(4);
    let (w4, q4) = bone_world_pose(p4, r4, m4.bones[1], grip_offset, grip_local_rot).unwrap();
    let (p5, r5, m5, pal5) = eval_parent_and_wrist(5);
    let (w5, q5) = bone_world_pose(p5, r5, m5.bones[1], grip_offset, grip_local_rot).unwrap();
    let twist = finite_difference_twist(
        &scrim_kit::handoff::WorldPoseSample {
            tick: 4,
            translation: w4,
            rotation: q4,
        },
        &scrim_kit::handoff::WorldPoseSample {
            tick: 5,
            translation: w5,
            rotation: q5,
        },
        DT,
    )
    .unwrap();

    // Analytic instantaneous velocity at midpoint t = 4.5 * DT: v_parent + omega_parent x (p - parent_pos).
    let t_mid = 4.5 * DT;
    let p_mid = parent_p0 + parent_v * (t_mid as f32);
    let r_mid = quat_from_axis_angle(Vec3::Y, (f64::from(parent_omega_y) * t_mid) as f32);
    let (w_mid, q_mid) =
        bone_world_pose(p_mid, r_mid, m5.bones[1], grip_offset, grip_local_rot).unwrap();
    let analytic_anchor_v = parent_v + parent_omega.cross(w_mid - p_mid);
    let tip_world_mid = w_mid + quat_rotate_vec3(q_mid, tip_local_offset);
    let analytic_tip_v = parent_v + parent_omega.cross(tip_world_mid - p_mid);

    let tip_world_5 = w5 + quat_rotate_vec3(q5, tip_local_offset);
    let measured_anchor_v = world_point_velocity(twist, w5, w5);
    let measured_tip_v = world_point_velocity(twist, w5, tip_world_5);

    assert!(
        (twist.angular - parent_omega).length() < 1e-3,
        "angular velocity {:?} should match parent omega {:?}",
        twist.angular,
        parent_omega
    );
    assert!(
        (measured_anchor_v - analytic_anchor_v).length() < 0.02,
        "anchor velocity {:?} vs analytic {:?}",
        measured_anchor_v,
        analytic_anchor_v
    );
    assert!(
        (measured_tip_v - analytic_tip_v).length() < 0.05,
        "off-axis tip velocity {:?} vs analytic {:?} (must include parent rotation omega x r!)",
        measured_tip_v,
        analytic_tip_v
    );

    // Step across release tick 5 (advancing sim.tick() to 6), verify transferred linear + angular
    // velocity AND off-center angular impulse, save post-release snapshot, and step 4 more ticks.
    sim.step().unwrap();
    assert_eq!(sim.tick(), 6);
    let post_state = sim
        .world
        .try_column::<PropHandoffState>()
        .unwrap()
        .get(weapon)
        .unwrap()
        .clone();
    assert_eq!(post_state.mode, HandoffMode::Released);
    assert_eq!(post_state.release_tick, RELEASE_TICK);
    let post_rb = sim
        .world
        .try_column::<RigidBody>()
        .unwrap()
        .get(weapon)
        .unwrap()
        .clone();
    let post_ang = sim
        .world
        .try_column::<AngularBody>()
        .unwrap()
        .get(weapon)
        .unwrap()
        .clone();
    assert_eq!(post_rb.kind, BodyKind::Dynamic);
    assert_eq!(post_rb.mass, 1.25);
    assert_eq!(post_rb.gravity_scale, 1.0);
    assert_eq!(post_rb.impulse, Vec3::ZERO);
    assert_eq!(post_ang.angular_impulse, Vec3::ZERO);
    let expected_lin_y =
        (twist.linear.y + 0.5 / 1.25 - 9.81 * (DT as f32)) / (1.0 + 0.05 * (DT as f32));
    assert!(
        (post_rb.velocity.x - twist.linear.x).abs() < 0.05
            && (post_rb.velocity.y - expected_lin_y).abs() < 0.05
            && (post_rb.velocity.z - twist.linear.z).abs() < 0.05,
        "post-release linear velocity {:?} must reflect transferred twist {:?} + +Y impulse + gravity",
        post_rb.velocity,
        twist.linear
    );
    // Exact 3D anisotropic angular-momentum conservation across Euler gyroscopic precession:
    // L_expected = (I_world(q5) * twist.angular + r x J) / (1 + damping * dt),
    // L_post     = I_world(tf_post.rotation) * post_ang.angular_velocity.
    let ang_imp = Vec3::new(0.15, 0.0, 0.0).cross(Vec3::new(0.0, 0.5, 0.0));
    let world_angular_momentum = |rot: Quat, omega: Vec3| -> Vec3 {
        let local_w = quat_rotate_vec3(rot.conjugate(), omega);
        let local_l = Vec3::new(
            local_w.x * post_ang.inertia.x,
            local_w.y * post_ang.inertia.y,
            local_w.z * post_ang.inertia.z,
        );
        quat_rotate_vec3(rot, local_l)
    };
    let post_tf = sim
        .world
        .try_column::<Transform>()
        .unwrap()
        .get(weapon)
        .unwrap()
        .clone();
    let expected_l =
        (world_angular_momentum(q5, twist.angular) + ang_imp) / (1.0 + 0.05 * (DT as f32));
    let measured_l = world_angular_momentum(post_tf.rotation, post_ang.angular_velocity);
    assert!(
        (measured_l - expected_l).length() < 1e-3,
        "post-release angular momentum {:?} must match conserved (I*omega_0 + r x J) {:?}",
        measured_l,
        expected_l
    );
    assert!(
        post_ang.angular_velocity.z > 1.0 && post_ang.angular_velocity.length() > 10.0,
        "off-center impulse r x J = {ang_imp:?} must impart strong 6-DOF spin (got {:?})",
        post_ang.angular_velocity
    );
    let post_release_snap = sim.snapshot();

    for _ in 0..4 {
        sim.step().unwrap();
    }
    let final_hash_a = sim.hash();

    // Rollback to pre-release snapshot -> replay 5 ticks -> bit-exact identical hash and single release!
    sim.restore(&pre_release_snap).unwrap();
    assert_eq!(sim.hash(), pre_hash);
    for _ in 0..5 {
        sim.step().unwrap();
    }
    assert_eq!(
        sim.hash(),
        final_hash_a,
        "rollback before release must reproduce bit-exact trajectory"
    );

    // Rollback to post-release snapshot -> replay 4 ticks -> zero duplicate release or double impulse!
    sim.restore(&post_release_snap).unwrap();
    for _ in 0..4 {
        sim.step().unwrap();
    }
    assert_eq!(
        sim.hash(),
        final_hash_a,
        "rollback right after release must not re-release or double-apply impulse"
    );
    let final_state = sim
        .world
        .try_column::<PropHandoffState>()
        .unwrap()
        .get(weapon)
        .unwrap()
        .clone();
    assert_eq!(final_state.release_tick, RELEASE_TICK);

    // Feed the exact same posed skeleton (`pal5`) into DQS skinning + PointSdfClearanceAccumulator
    // against the held weapon SDF (exercising #143 alongside #124!):
    // - Vertex 0 sits at wrist + grip_offset in bind space and rotates rigidly with bone 1 directly
    //   onto the weapon capsule center (`signed_distance == -radius == -0.03 m` -> violation).
    // - Vertex 1 sits well outside the weapon capsule (`signed_distance > +0.20 m` -> clear).
    let bind_verts = vec![
        Vertex::new(
            [0.40 + grip_offset.x, grip_offset.y, grip_offset.z],
            [0.0, 1.0, 0.0],
            [0.0, 0.0],
        ),
        Vertex::new([0.05, -0.25, 0.25], [0.0, 1.0, 0.0], [1.0, 0.0]),
    ];
    let infs = vec![SkinInfluence::rigid(1), SkinInfluence::rigid(0)];
    let mut deformed = bind_verts.clone();
    skin_vertices_dqs_into(
        &bind_verts,
        &infs,
        &pal5.matrices,
        &TierADeformParams::default(),
        &mut deformed,
    )
    .unwrap();
    let weapon_node = SdfNode::Transform {
        translation: [f64::from(w5.x), f64::from(w5.y), f64::from(w5.z)],
        rotation_xyzw: [
            f64::from(q5.x),
            f64::from(q5.y),
            f64::from(q5.z),
            f64::from(q5.w),
        ],
        child: Box::new(SdfNode::Primitive(SdfPrimitive::Capsule {
            a: [0.0, -0.35, 0.0],
            b: [0.0, 0.35, 0.0],
            radius: 0.03,
        })),
    };
    let weapon_sdf = weapon_node.prepare().unwrap();
    let mut qa = PointSdfClearanceAccumulator::new(0.0).unwrap();
    let count = qa
        .push_deformed_vertices(5, p5, r5, Vec3::ONE, &deformed, &weapon_sdf)
        .unwrap();
    assert_eq!(count, 2);
    let qa_report = qa.finish();
    assert_eq!(qa_report.evaluated_samples, 2);
    assert_eq!(qa_report.violation_count, 1);
    let worst = qa_report.worst.expect("worst weapon-SDF vertex");
    assert_eq!(worst.frame_index, 5);
    assert_eq!(worst.sample_id, 0);
    assert!(
        (worst.signed_distance_m - (-0.03)).abs() < 1e-4,
        "grip-embedded vertex must report -0.03 m signed distance inside weapon capsule, got {}",
        worst.signed_distance_m
    );
}

/// Reproduces #143's exact `+3.0 mm` rigid probe vs `-16.0 mm` DQS-blended vertex gap
/// and verifies tolerance boundaries, TwoSum large-coordinate precision, tie-breaking,
/// and negative validation errors on `PointSdfClearanceAccumulator`.
#[test]
fn sdf_qa_catches_dqs_penetration_missed_by_rigid_probe_and_enforces_bounds() {
    // 2-bone elbow bent 90 deg around +Z; obstacle sphere positioned near the elbow crease
    // so the rigid bone-1 attachment probe sits at +3.0 mm clearance while a 50/50 DQS-blended
    // sleeve vertex swings into the sphere by ~16.0 mm.
    let skel = Skeleton::new(
        "elbow",
        vec![
            Bone::new("upper", None, Trs::from_translation(Vec3::ZERO)),
            Bone::new(
                "forearm",
                Some(0),
                Trs::from_translation(Vec3::new(0.30, 0.0, 0.0)),
            ),
        ],
    )
    .unwrap();
    let mut local = skel.bind_local_pose();
    local.bones[1].rotation = quat_from_axis_angle(Vec3::Z, std::f32::consts::FRAC_PI_2);
    let mut model = ModelPose::default();
    let mut palette = SkinPalette::default();
    skel.eval_model_pose(&local, &mut model);
    skel.eval_skin_palette(&model, &mut palette);

    // Rigid probe mounted on forearm (`bone 1`) at local `(0.0, 0.04, 0.0)` -> rotated 90 deg CCW -> `(0.26, 0.0, 0.0)`.
    // Blended vertex starts at bind `(0.30, 0.04, 0.0)` with 50/50 weights between bone 0 and bone 1:
    // bone 0 keeps it at `(0.30, 0.04, 0.0)`, bone 1 moves it to `(0.26, 0.0, 0.0)`.
    // DQS blends the 90 deg rotation to 45 deg, pushing the blended vertex outward toward `(0.2717, 0.0283, 0.0)`!
    let rigid_probe = AttachmentSampleSphere {
        bone_index: 1,
        local_point: Vec3::new(0.0, 0.04, 0.0),
        radius: 0.0,
    };
    let bind_verts = vec![
        Vertex::new([0.30, 0.04, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0]), // 50/50 DQS crease vertex
        Vertex::new([0.30, 0.04, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0]), // rigid bone-1 vertex
    ];
    let infs = vec![
        SkinInfluence::from_two(0, 0.5, 1, 0.5).unwrap(),
        SkinInfluence::rigid(1),
    ];
    let mut deformed = bind_verts.clone();
    skin_vertices_dqs_into(
        &bind_verts,
        &infs,
        &palette.matrices,
        &TierADeformParams::default(),
        &mut deformed,
    )
    .unwrap();

    // Place a sphere centered on the DQS vertex's side so rigid vertex is at +0.003 m clearance
    // while the DQS vertex penetrates ~-0.016 m!
    let p_rigid = Vec3::from_array(deformed[1].position);
    let p_dqs = Vec3::from_array(deformed[0].position);
    let dir = (p_dqs - p_rigid).normalize();
    let gap = (p_dqs - p_rigid).length();
    assert!(
        gap > 0.025,
        "DQS vs rigid separation {gap} m must exceed 25 mm"
    );
    let sphere_radius = 0.05_f64;
    let sphere_center = p_rigid + dir * ((sphere_radius as f32) + 0.003);
    let obstacle_node = SdfNode::Transform {
        translation: [
            f64::from(sphere_center.x),
            f64::from(sphere_center.y),
            f64::from(sphere_center.z),
        ],
        rotation_xyzw: [0.0, 0.0, 0.0, 1.0],
        child: Box::new(SdfNode::Primitive(SdfPrimitive::Sphere {
            radius: sphere_radius,
        })),
    };
    let obstacle_sdf = obstacle_node.prepare().unwrap();

    // 1. Rigid attachment probe reports POSITIVE +3.0 mm clearance!
    let mframe = MotionFrame {
        dt: 1.0 / 60.0,
        body_pos: Vec3::ZERO,
        body_rot: Quat::IDENTITY,
        model_bones: model.bones.clone(),
        local_bones: Some(local.bones.clone()),
    };
    let rigid_report = MotionAnalyzer::attachment_sdf_clearance(
        &[mframe],
        &[rigid_probe],
        &[Some(&obstacle_node)],
    )
    .unwrap();
    let rigid_clear = rigid_report.min_signed_clearance_m.unwrap();
    assert!(
        (rigid_clear - 0.003).abs() < 1e-4,
        "rigid probe expected +3.0 mm clearance, got {rigid_clear}"
    );
    assert_eq!(rigid_report.penetration_count, 0);

    // 2. PointSdfClearanceAccumulator catches the DQS vertex penetration (~-27 mm < -16 mm)!
    let mut qa = PointSdfClearanceAccumulator::new(0.0).unwrap();
    qa.push_deformed_vertices(
        0,
        Vec3::ZERO,
        Quat::IDENTITY,
        Vec3::ONE,
        &deformed,
        &obstacle_sdf,
    )
    .unwrap();
    let rep = qa.finish();
    assert_eq!(rep.evaluated_samples, 2);
    assert_eq!(rep.violation_count, 1);
    let worst = rep.worst.unwrap();
    assert_eq!(worst.frame_index, 0);
    assert_eq!(worst.sample_id, 0);
    assert!(
        worst.signed_distance_m < -0.016,
        "DQS vertex expected deep penetration (< -16 mm), got {}",
        worst.signed_distance_m
    );

    // 3. Large world translation (10,000 m) preserves millimeter accuracy + exact tolerance boundary + tie-breaking!
    let far_center = [10_000.0, 0.0, 0.0];
    let far_node = SdfNode::Transform {
        translation: far_center,
        rotation_xyzw: [0.0, 0.0, 0.0, 1.0],
        child: Box::new(SdfNode::Primitive(SdfPrimitive::Sphere { radius: 1.0 })),
    };
    let far_sdf = far_node.prepare().unwrap();
    // Exact binary dyadic tolerance (1/512 m = 0.001953125 m) so `10_000.0 + (1.0 - tol)` is bit-exact in f64!
    let exact_tol = 1.0_f64 / 512.0;
    let boundary_x = 10_000.0 + (1.0 - exact_tol);
    let mut qa_tol = PointSdfClearanceAccumulator::new(exact_tol).unwrap();
    // Exact boundary `-exact_tol`: NOT a violation; push twice to verify first-occurrence tie-break!
    let d1 = qa_tol
        .push_sample(1, 10, [boundary_x, 0.0, 0.0], &far_sdf)
        .unwrap();
    assert_eq!(d1, -exact_tol);
    let _ = qa_tol
        .push_sample(2, 20, [boundary_x, 0.0, 0.0], &far_sdf)
        .unwrap();
    assert_eq!(qa_tol.report().violation_count, 0);
    assert_eq!(qa_tol.report().worst.unwrap().frame_index, 1);
    assert_eq!(qa_tol.report().worst.unwrap().sample_id, 10);
    // Deeper (`-0.0025 < -exact_tol`): counts as violation via `push_points_frame`!
    let pushed_pts = qa_tol
        .push_points_frame(
            3,
            [(30, [10_000.997_5, 0.0, 0.0]), (31, [10_001.25, 0.0, 0.0])],
            &far_sdf,
        )
        .unwrap();
    assert_eq!(pushed_pts, 2);
    // Exercise TwoSum residual path in `push_deformed_vertices` at MAX_QA_COORD (100,000 m) with exact dyadic f32 offset!
    let max_far_node = SdfNode::Transform {
        translation: [99_999.0, 0.0, 0.0],
        rotation_xyzw: [0.0, 0.0, 0.0, 1.0],
        child: Box::new(SdfNode::Primitive(SdfPrimitive::Sphere { radius: 1.0 })),
    };
    let max_far_sdf = max_far_node.prepare().unwrap();
    let dyadic_offset: f32 = 1.0 - 3.0 / 1024.0; // exact in f32: -3/1024 = -0.0029296875 m inside radius 1.0
    let far_vert = [Vertex::new(
        [dyadic_offset, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 0.0],
    )];
    qa_tol
        .push_deformed_vertices(
            4,
            Vec3::new(99_999.0, 0.0, 0.0),
            Quat::IDENTITY,
            Vec3::ONE,
            &far_vert,
            &max_far_sdf,
        )
        .unwrap();
    let tol_rep = qa_tol.finish();
    assert_eq!(tol_rep.evaluated_samples, 5);
    assert_eq!(tol_rep.violation_count, 2);
    assert_eq!(tol_rep.worst.unwrap().frame_index, 4);
    assert_eq!(tol_rep.worst.unwrap().sample_id, 0);
    let expected_dyadic_dist = -(3.0_f64 / 1024.0);
    assert!(
        (tol_rep.worst.unwrap().signed_distance_m - expected_dyadic_dist).abs() < 1e-12,
        "TwoSum large-coord (99,999 m) vertex must preserve exact dyadic precision (got {}, expected {expected_dyadic_dist})",
        tol_rep.worst.unwrap().signed_distance_m
    );

    // 4. Empty accumulator and negative validation checks.
    let empty_rep = PointSdfClearanceAccumulator::new(0.0).unwrap().finish();
    assert_eq!(empty_rep.evaluated_samples, 0);
    assert_eq!(empty_rep.min_signed_distance_m, None);
    assert_eq!(empty_rep.worst, None);

    assert_eq!(
        PointSdfClearanceAccumulator::new(-0.001).unwrap_err().code,
        "E-RANGE"
    );
    assert_eq!(
        PointSdfClearanceAccumulator::new(f64::NAN)
            .unwrap_err()
            .code,
        "E-RANGE"
    );
    let mut qa_bad = PointSdfClearanceAccumulator::new(0.0).unwrap();
    assert_eq!(
        qa_bad
            .push_sample(0, 0, [f64::INFINITY, 0.0, 0.0], &far_sdf)
            .unwrap_err()
            .code,
        "E-RANGE"
    );
    assert_eq!(
        qa_bad
            .push_deformed_vertices(
                0,
                Vec3::ZERO,
                Quat::from_xyzw(0.0, 0.0, 0.0, 0.0),
                Vec3::ONE,
                &deformed,
                &far_sdf
            )
            .unwrap_err()
            .code,
        "E-RANGE"
    );
}

/// Reproduces #134's stale-pad failure (changing visible mesh thickness at fixed bone length)
/// and verifies landmark-driven pad derivation, drift auditing, and witness probes.
#[test]
fn rig_landmarks_derive_consistent_pads_and_detect_stale_thickness_drift() {
    let lm_initial = LandmarkSurfaceSpec {
        bone_idx: 1,
        local_anchor: Vec3::new(0.04, 0.0, 0.0),
        local_outward_normal: Vec3::new(0.0, -2.0, 0.0), // intentionally unnormalized
        surface_thickness_m: 0.007,
        target_depth_m: -0.001,
        seat_weight: 10.0,
        pen_weight: 20.0,
        align_weight: 2.0,
        friction_mu: 0.7,
        opposition_strength: 1.0,
        contact_enabled: true,
    };
    let pad_initial = lm_initial.to_contact_pad().unwrap();
    let witness_initial = lm_initial.to_witness_probe(0.0).unwrap();
    assert_eq!(pad_initial.local_point, witness_initial.local_point);
    assert!((pad_initial.local_normal - Vec3::new(0.0, -1.0, 0.0)).length() < 1e-6);

    // Fresh pad matches its landmark with zero position and normal drift.
    let ok_rep =
        audit_contact_pads_against_landmarks(&[pad_initial], &[lm_initial], 1e-4, 2.0).unwrap();
    assert_eq!(ok_rep.checked_pads, 1);
    assert_eq!(ok_rep.stale_count, 0);
    assert!(ok_rep.max_drift_m < 1e-6);
    assert!(ok_rep.max_normal_drift_deg < 1e-4);
    assert!(!ok_rep.diagnostics[0].normal_non_unit);
    assert!(!ok_rep.diagnostics[0].contact_enabled_mismatch);

    // Mesh surface thickens by +5 mm (0.007 -> 0.012 m) at fixed bone length while pad stays stale!
    let lm_thicker = LandmarkSurfaceSpec {
        surface_thickness_m: 0.012,
        ..lm_initial
    };
    let stale_rep =
        audit_contact_pads_against_landmarks(&[pad_initial], &[lm_thicker], 0.0005, 2.0).unwrap();
    assert_eq!(stale_rep.stale_count, 1);
    assert!(stale_rep.diagnostics[0].stale);
    assert!(
        (stale_rep.diagnostics[0].normal_drift_m - (-0.005)).abs() < 1e-5,
        "stale pad should read -5 mm buried along outward normal, got {}",
        stale_rep.diagnostics[0].normal_drift_m
    );
    assert!(stale_rep.diagnostics[0].tangential_drift_m < 1e-6);

    // P1-4 + P2-7: flipped normal, zero normal, non-unit normal, contact_enabled mismatch, NaN normal, out-of-range point.
    let mut flipped_pad = pad_initial;
    flipped_pad.local_normal = -pad_initial.local_normal;
    let flip_rep =
        audit_contact_pads_against_landmarks(&[flipped_pad], &[lm_initial], 1.0, 5.0).unwrap();
    assert_eq!(flip_rep.stale_count, 1);
    assert!(flip_rep.diagnostics[0].stale);
    assert!((flip_rep.diagnostics[0].normal_angle_drift_deg - 180.0).abs() < 1e-4);

    let mut zero_n_pad = pad_initial;
    zero_n_pad.local_normal = Vec3::ZERO;
    let zero_rep =
        audit_contact_pads_against_landmarks(&[zero_n_pad], &[lm_initial], 1.0, 5.0).unwrap();
    assert_eq!(zero_rep.stale_count, 1);
    assert!(zero_rep.diagnostics[0].normal_non_unit);
    assert_eq!(zero_rep.diagnostics[0].normal_angle_drift_deg, 180.0);

    let mut scaled_n_pad = pad_initial;
    scaled_n_pad.local_normal = pad_initial.local_normal * 1.1;
    let scaled_rep =
        audit_contact_pads_against_landmarks(&[scaled_n_pad], &[lm_initial], 1.0, 5.0).unwrap();
    assert_eq!(scaled_rep.stale_count, 1);
    assert!(scaled_rep.diagnostics[0].normal_non_unit);

    let mut disabled_pad = pad_initial;
    disabled_pad.contact_enabled = false;
    let dis_rep =
        audit_contact_pads_against_landmarks(&[disabled_pad], &[lm_initial], 1.0, 5.0).unwrap();
    assert_eq!(dis_rep.stale_count, 1);
    assert!(dis_rep.diagnostics[0].contact_enabled_mismatch);

    let mut nan_n_pad = pad_initial;
    nan_n_pad.local_normal = Vec3::new(f32::NAN, -1.0, 0.0);
    assert_eq!(
        audit_contact_pads_against_landmarks(&[nan_n_pad], &[lm_initial], 1.0, 5.0)
            .unwrap_err()
            .code,
        "E-ANIM"
    );
    let mut huge_p_pad = pad_initial;
    huge_p_pad.local_point = Vec3::new(100_000.0, 0.0, 0.0);
    assert_eq!(
        audit_contact_pads_against_landmarks(&[huge_p_pad], &[lm_initial], 1.0, 5.0)
            .unwrap_err()
            .code,
        "E-ANIM"
    );

    // Independent witness probe on the thicker surface catches the exact 5 mm penetration when the
    // old pad sits flush with a floor plane at y = -0.007 m!
    let plane_sdf = SdfNode::Primitive(SdfPrimitive::Plane {
        normal: [0.0, 1.0, 0.0],
        offset: -0.007,
    });
    let frame = MotionFrame {
        dt: 1.0 / 60.0,
        body_pos: Vec3::ZERO,
        body_rot: Quat::IDENTITY,
        model_bones: vec![Trs::IDENTITY, Trs::IDENTITY],
        local_bones: None,
    };
    let witness_thicker = lm_thicker.to_witness_probe(0.0).unwrap();
    let clear_old = MotionAnalyzer::attachment_sdf_clearance(
        std::slice::from_ref(&frame),
        &[witness_initial],
        &[Some(&plane_sdf)],
    )
    .unwrap();
    let clear_new = MotionAnalyzer::attachment_sdf_clearance(
        std::slice::from_ref(&frame),
        &[witness_thicker],
        &[Some(&plane_sdf)],
    )
    .unwrap();
    assert!(clear_old.min_signed_clearance_m.unwrap().abs() < 1e-6);
    assert!((clear_new.min_signed_clearance_m.unwrap() - (-0.005)).abs() < 1e-5);

    // Negative validations (length mismatch, zero normal, negative thickness, wrong bone_idx).
    assert_eq!(
        audit_contact_pads_against_landmarks(&[pad_initial], &[], 1e-3, 2.0)
            .unwrap_err()
            .code,
        "E-ANIM"
    );
    let mut wrong_bone_pad = pad_initial;
    wrong_bone_pad.bone_idx = 0;
    let wb_rep =
        audit_contact_pads_against_landmarks(&[wrong_bone_pad], &[lm_initial], 1.0, 5.0).unwrap();
    assert_eq!(wb_rep.stale_count, 1);

    let bad_lm = LandmarkSurfaceSpec {
        local_outward_normal: Vec3::ZERO,
        ..lm_initial
    };
    assert_eq!(bad_lm.to_contact_pad().unwrap_err().code, "E-ANIM");
    let bad_thick = LandmarkSurfaceSpec {
        surface_thickness_m: -0.01,
        ..lm_initial
    };
    assert_eq!(bad_thick.to_contact_pad().unwrap_err().code, "E-ANIM");

    // Verify finite_difference_twist rejects non-advancing ticks and invalid dt, and handles
    // antipodal quaternion hemispheres cleanly (including exact 180-degree `w == 0.0` ties).
    let q_a = quat_from_axis_angle(Vec3::Y, 0.2);
    let q_b = quat_mul(quat_from_axis_angle(Vec3::Y, 0.1), q_a);
    let q_b_neg = Quat::from_xyzw(-q_b.x, -q_b.y, -q_b.z, -q_b.w);
    let v_pos = finite_difference_twist(
        &scrim_kit::handoff::WorldPoseSample {
            tick: 1,
            translation: Vec3::ZERO,
            rotation: q_a,
        },
        &scrim_kit::handoff::WorldPoseSample {
            tick: 2,
            translation: Vec3::ZERO,
            rotation: q_b,
        },
        1.0 / 60.0,
    )
    .unwrap();
    let v_neg = finite_difference_twist(
        &scrim_kit::handoff::WorldPoseSample {
            tick: 1,
            translation: Vec3::ZERO,
            rotation: q_a,
        },
        &scrim_kit::handoff::WorldPoseSample {
            tick: 2,
            translation: Vec3::ZERO,
            rotation: q_b_neg,
        },
        1.0 / 60.0,
    )
    .unwrap();
    assert_eq!(
        v_pos, v_neg,
        "antipodal quaternions must produce bit-identical angular velocity"
    );
    assert!(max_f64(f64::from((v_pos.angular.y - 6.0).abs()), 0.0) < 1e-3);
    assert_eq!(
        finite_difference_twist(
            &scrim_kit::handoff::WorldPoseSample {
                tick: 5,
                translation: Vec3::ZERO,
                rotation: Quat::IDENTITY,
            },
            &scrim_kit::handoff::WorldPoseSample {
                tick: 5,
                translation: Vec3::ZERO,
                rotation: Quat::IDENTITY,
            },
            1.0 / 60.0,
        )
        .unwrap_err()
        .code,
        "E-PHYSICS"
    );
}

/// Dedicated regression tests covering P1-1 (stale Kinematic force/impulse/torque/grounded reset
/// and atomic `r x J` overflow rejection), P1-2 (180-degree `w == 0.0` lexicographic quaternion
/// canonicalization), P1-3 (unconditional `tick_dt_s` validation and `tick >= last_sample_tick`),
/// and P2-6 (non-positive `bone_model_trs.scale` rejection).
#[test]
fn handoff_hardening_clears_stale_kinematic_queues_canonicalizes_180_deg_and_validates_atomically()
{
    // P1-2: 180-degree (`w == 0.0`) antipodal quaternions produce bit-identical stored rotations and twists!
    let q_180_pos = Quat::from_xyzw(0.0, 1.0, 0.0, 0.0);
    let q_180_neg = Quat::from_xyzw(0.0, -1.0, 0.0, 0.0);
    let mut s_pos = PropHandoffState::default();
    let mut s_neg = PropHandoffState::default();
    assert!(record_attached_sample(&mut s_pos, 1, Vec3::ZERO, q_180_pos).unwrap());
    assert!(record_attached_sample(&mut s_neg, 1, Vec3::ZERO, q_180_neg).unwrap());
    assert_eq!(
        s_pos.last_world_rot.to_array().map(f32::to_bits),
        s_neg.last_world_rot.to_array().map(f32::to_bits),
        "180-degree antipodal quaternions must canonicalize to identical bit patterns"
    );
    let twist_180_a = finite_difference_twist(
        &scrim_kit::handoff::WorldPoseSample {
            tick: 0,
            translation: Vec3::ZERO,
            rotation: Quat::IDENTITY,
        },
        &scrim_kit::handoff::WorldPoseSample {
            tick: 1,
            translation: Vec3::ZERO,
            rotation: q_180_pos,
        },
        1.0 / 60.0,
    )
    .unwrap();
    let twist_180_b = finite_difference_twist(
        &scrim_kit::handoff::WorldPoseSample {
            tick: 0,
            translation: Vec3::ZERO,
            rotation: Quat::IDENTITY,
        },
        &scrim_kit::handoff::WorldPoseSample {
            tick: 1,
            translation: Vec3::ZERO,
            rotation: q_180_neg,
        },
        1.0 / 60.0,
    )
    .unwrap();
    assert_eq!(
        twist_180_a, twist_180_b,
        "180-degree antipodal delta rotations must yield bit-identical angular velocity"
    );

    // P1-3: Single-sample release must still reject invalid `tick_dt_s` AND out-of-order `tick < last_sample_tick` atomically!
    let mut st1 = PropHandoffState::default();
    record_attached_sample(&mut st1, 10, Vec3::new(1.0, 2.0, 3.0), Quat::IDENTITY).unwrap();
    let mut tf = Transform::default();
    let mut rb = RigidBody::kinematic();
    let mut ang = AngularBody::default();
    for bad_dt in [f64::NAN, 0.0, -0.01, 2.5] {
        let err = release_attached_body(
            &mut st1,
            10,
            bad_dt,
            &mut tf,
            &mut rb,
            &mut ang,
            &ReleaseConfig::default(),
        )
        .unwrap_err();
        assert_eq!(err.code, "E-PHYSICS");
        assert_eq!(st1.mode, HandoffMode::Attached);
        assert_eq!(rb.kind, BodyKind::Kinematic);
    }
    let err_order = release_attached_body(
        &mut st1,
        9,
        1.0 / 60.0,
        &mut tf,
        &mut rb,
        &mut ang,
        &ReleaseConfig::default(),
    )
    .unwrap_err();
    assert_eq!(err_order.code, "E-PHYSICS");
    assert!(err_order.message.contains("precedes"));
    assert_eq!(st1.mode, HandoffMode::Attached);

    // P1-1b: Huge lever arm (`r x J` exceeding ±1_000_000.0) fails atomically BEFORE mutating state or body!
    let mut st_far = PropHandoffState::default();
    record_attached_sample(
        &mut st_far,
        1,
        Vec3::new(100_000.0, 0.0, 0.0),
        Quat::IDENTITY,
    )
    .unwrap();
    let huge_cfg = ReleaseConfig {
        mass: 1.0,
        gravity_scale: 1.0,
        extra_impulse: Some((
            Vec3::new(0.0, 1_000_000.0, 0.0),
            Vec3::new(-100_000.0, 0.0, 0.0),
        )),
    };
    let err_torq = release_attached_body(
        &mut st_far,
        1,
        1.0 / 60.0,
        &mut tf,
        &mut rb,
        &mut ang,
        &huge_cfg,
    )
    .unwrap_err();
    assert_eq!(err_torq.code, "E-PHYSICS");
    assert!(err_torq.message.contains("r x J"));
    assert_eq!(st_far.mode, HandoffMode::Attached);
    assert_eq!(rb.kind, BodyKind::Kinematic);

    // P1-1a: Stale Kinematic force/impulse/torque/angular_impulse/grounded MUST be cleared on release!
    let mut st_dirty = PropHandoffState::default();
    record_attached_sample(&mut st_dirty, 1, Vec3::new(0.0, 1.0, 0.0), Quat::IDENTITY).unwrap();
    record_attached_sample(&mut st_dirty, 2, Vec3::new(1.0, 1.0, 0.0), Quat::IDENTITY).unwrap();
    rb.force = Vec3::new(0.0, 500.0, 0.0);
    rb.impulse = Vec3::new(100.0, 0.0, 0.0);
    rb.grounded = true;
    ang.torque = Vec3::new(0.0, 0.0, 200.0);
    ang.angular_impulse = Vec3::new(0.0, 50.0, 0.0);
    let outcome = release_attached_body(
        &mut st_dirty,
        2,
        1.0 / 60.0,
        &mut tf,
        &mut rb,
        &mut ang,
        &ReleaseConfig::default(),
    )
    .unwrap()
    .expect("first release succeeds");
    assert_eq!(outcome.tick, 2);
    assert_eq!(rb.kind, BodyKind::Dynamic);
    assert_eq!(rb.force, Vec3::ZERO);
    assert_eq!(rb.impulse, Vec3::ZERO);
    assert!(!rb.grounded);
    assert_eq!(ang.torque, Vec3::ZERO);
    assert_eq!(ang.angular_impulse, Vec3::ZERO);
    assert!((rb.velocity.x - 60.0).abs() < 1e-3);

    // P2-6: bone_world_pose rejects zero or negative bone_model_trs.scale!
    for bad_scale in [Vec3::ZERO, Vec3::new(1.0, -1.0, 1.0)] {
        let mut trs = Trs::IDENTITY;
        trs.scale = bad_scale;
        let err =
            bone_world_pose(Vec3::ZERO, Quat::IDENTITY, trs, Vec3::X, Quat::IDENTITY).unwrap_err();
        assert_eq!(err.code, "E-PHYSICS");
        assert!(err.message.contains("strictly positive"));
    }
}
