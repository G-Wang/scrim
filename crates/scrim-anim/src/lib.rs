//! Clean-room, bit-exact cross-architecture (`x86_64 == arm64`, `dev == release`)
//! deterministic 3D skeletal animation, blending, IK, secondary-motion springs, and
//! agent-first motion-quality telemetry crate for **Scrim**.
//!
//! # Design, Scope & Guarantees
//! - `#![forbid(unsafe_code)]`, zero GPU/window/audio dependencies, zero
//!   `HashMap`/`HashSet`, and zero mutable process-wide or thread-local globals.
//! - All math flows strictly through `scrim-math` (`dmath`, `spatial`, scalar
//!   `glam`) under the workspace `clippy.toml` bans.
//! - **Flat topological skeletons ([`skeleton`]):** [`Skeleton`] validates
//!   `parent < child` order so forward kinematics (`LocalPose -> ModelPose -> SkinPalette`)
//!   runs in a single cache-friendly linear pass with bit-exact scalar 4×4 matrix multiplication.
//! - **Keyframe clips, blending & opaque library ([`clip`]):** [`AnimClip`] supports
//!   `Once`/`Loop`/`PingPong` playback (forward & reverse), smooth `Linear`/`Smoothstep`/`Inertial`
//!   cross-fades, phase-synced 1D locomotion blending, subtree-masked additive layers,
//!   exact loop-aware root-motion extraction, and timed event markers — all stored in Scrim's
//!   snapshot-persisted opaque `"anim::library"` store ([`AnimLibrary`]).
//! - **Clean-room procedural pose modifiers ([`ik`]):** Exact law-of-cosines 2-bone IK
//!   ([`AnimTwoBoneIk`]), fixed-orientation, paired rigid-grip, reach-pivoting, and
//!   end-swing-bounded socket fitting ([`solve_two_bone_socket_ik`],
//!   [`solve_two_bone_paired_socket_ik`], [`solve_two_bone_socket_pivot_ik`],
//!   [`solve_two_bone_socket_swing_ik`]),
//!   yaw/pitch-clamped look-at ([`AnimLookAt`]), and fixed-substep
//!   cone-clamped spring bones ([`AnimSpringBone`]).
//! - **Offline angular QA ([`angle_qa`], [`metrics`]):** [`MotionAnalyzer::analyze_joint_angles`]
//!   checks signed twist and swing against static bounds, [`MotionAnalyzer::measure_joint_angles`]
//!   exposes every measurable unclamped `(twist_deg, flex_deg, lateral_deg)` sample for
//!   pose-conditioned coupled bounds without mutating poses, and
//!   [`MotionAnalyzer::analyze_angular_motion`] reports peak angular speed (`rad/s`), vector
//!   velocity change (`rad/s`), and midpoint-spaced acceleration (`rad/s²`) for body,
//!   body-relative model bones, and world bones.
//! - **Deterministic retargeting, joint constraints & contact fitting ([`retarget`]):**
//!   Canonical basis-aligned skeleton/clip retargeting ([`retarget::adapter`]),
//!   anatomical/mechanical joint limits & unilateral linear couplings ([`retarget::constraints`]),
//!   quantile capsule fitting, stateless lever-arm SDF seating, and sign-flip-invariant
//!   windowed smoothing ([`retarget::fit`]), coupled reduced-coordinate multi-contact
//!   Levenberg–Marquardt optimization, block projected Gauss–Seidel Coulomb friction-cone
//!   equilibrium, and Ferrari–Canny force-closure QA ([`retarget::contact`]), viscoelastic
//!   soft-pad Hertz/Hunt–Crossley/Ciocarlie/bulge mechanics, 1D Hill MTU equilibrium, and
//!   Layer 4 contact shading channels ([`retarget::soft_pad`]), plus quarter-frame sub-frame
//!   contact scanning, fail-loud chain validation, and clip-stitch continuity QA
//!   ([`retarget::contact_qa`]).
//! - **Motion-quality telemetry & assertions ([`metrics`], [`PLUGIN`]):** Snapshot-persisted
//!   opaque `"anim::poses"` store ([`AnimPoseStore`]), standalone [`MotionAnalyzer`], rich
//!   [`AnimTelemetry`] (`bind_pose_frames`, `peak_bone_jerk`, `peak_foot_slide`,
//!   `peak_ik_stretch`), and built-in scenario assertions (`anim::no_bind_flash`,
//!   `anim::max_jerk`, `anim::max_foot_slide`, `anim::no_ik_stretch`).

#![forbid(unsafe_code)]

pub mod angle_qa;
pub mod clip;
pub mod ik;
pub mod metrics;
pub mod retarget;
pub mod skeleton;
pub mod system;
pub mod types;

pub use angle_qa::{
    AmbiguousAngle, AmbiguousReason, AngleAxis, AngleViolation, EffectorOverride, JointAngleLimit,
    JointAngleMeasurementReport, JointAngleReport, JointAngleSample, JointFrame, JointReference,
};
pub use clip::{
    AnimClip, AnimLibrary, AnimMarker, BoneTrack, CursorStep, Keyframe, MAX_ANIM_MARKERS_PER_STEP,
    MAX_CLIP_MARKERS, MAX_CLIP_TRACKS, MAX_LIBRARY_CLIPS, MAX_LIBRARY_SKELETONS, MAX_NAME_LEN,
    MAX_TRACK_KEYS, MIN_CLIP_DURATION, advance_cursor, collect_crossed_markers, eval_blend_curve,
    fold_sample_time,
};
pub use ik::{
    EndSwingLimit, IkSolveResult, SocketIkResult, SocketIkTarget, SocketSwingIkResult,
    TwoSocketIkResult, WristTwistLimit, solve_look_at, solve_two_bone_ik,
    solve_two_bone_paired_socket_ik, solve_two_bone_socket_ik, solve_two_bone_socket_pivot_ik,
    solve_two_bone_socket_swing_ik, step_spring_bone,
};
pub use metrics::{
    AngularMotionReport, AngularPeakEvent, AnimPoseStore, AnnotatedMotionSummary,
    AttachmentClearanceReport, AttachmentSamplePoint, AttachmentSampleSphere, BodyAngularSummary,
    BoneAngularPeakEvent, BoneAngularSummary, ContactPhase, ContactSlipReport, EntityPoseState,
    FootContactAnnotation, FootSide, FrameFootContacts, MAX_POSE_COORD, MAX_POSE_ENTITIES,
    MAX_POSE_SCALE, MIN_POSE_SCALE, MotionAnalyzer, MotionFrame, MotionSummary, SdfClearanceReport,
    SlipSource, SupportKind, SupportPlane, WorstClearanceEvent, WorstContactEvent,
    WorstSdfClearanceEvent,
};
pub use retarget::{
    AmbiguousBoneMatch, BoneCapsuleSpec, BoneFrameHint, BoneMatchConfig, BoneMatchReport, BoneSide,
    BoneStitchMismatch, ClipStitchReport, ContactObjectiveSample, ContactPadSpec,
    ContactShadingChannels, ContactSolveReport, ContactSolverConfig, CouplingMode,
    DEFAULT_STITCH_DOT_TOL, FittedCapsule, ForceClosureReport, HC_BISECTION_ITERS,
    HC_MIN_RESTITUTION_FLOOR, HILL_MAX_PENNATION_SIN, HILL_MAX_REST_PENNATION_RAD, HillMuscleEval,
    HillMusclePathPoint, HillMuscleSpec, JointAxisKind, JointLimitSpec, LeverArmSeatConfig,
    LeverArmSeatReport, LinearJointCoupling, LocalRotationJacobian, MAX_ACTIVE_DOFS,
    MAX_CAPSULE_SPECS, MAX_CONTACT_PADS, MAX_COUPLING_ROWS, MAX_FORCE_CLOSURE_DIRECTIONS,
    MAX_FRICTION_ITERS, MAX_HILL_ITERS, MAX_LEVER_ARM_ITERS, MAX_LM_ITERS, MAX_LM_RETRIES,
    MAX_MUSCLES, MAX_QA_FRAMES, MAX_SELF_COLLISION_PAIRS, MAX_SMOOTH_HALF_WINDOW, MAX_SOFT_PADS,
    MAX_VIA_POINTS, MuscleShadingChannel, PadContactDiagnostic, PadShadingChannel,
    QUARTER_FRAME_OFFSETS, QuarterFrameContactReport, QuarterFrameSample, RetargetAdapter,
    RetargetClipConfig, RetargetConfig, SmoothingKernel, SoftPadEvalInput, SoftPadEvalOutput,
    SoftPadMaterial, SoftPadMaterialSpec, WindowEdgeMode, WindowSmoothConfig, apply_couplings_q,
    apply_q_to_pose, build_contact_shading_channels, check_clip_stitch_continuity,
    coupling_residual_and_weight, enforce_hemisphere_continuity, eval_hill_mtu_length,
    evaluate_contact_objective, evaluate_ferrari_canny_epsilon, evaluate_hill_muscles,
    evaluate_soft_pad, evaluate_soft_pad_clip_step, evaluate_soft_pads, fit_capsule_from_samples,
    hill_active_force_length, hill_force_velocity, hill_passive_force_length,
    hill_tendon_force_strain, match_bone_names, pad_annular_bulge_profile, pad_palmar_mask,
    require_chain_bones, sample_quarter_frame_contacts, seat_chain_lever_arm_sdf,
    smooth_quat_window, smooth_vec3_window, solve_friction_cone_forces, solve_hill_mtu_equilibrium,
    solve_multi_contact_lm, validate_coupling_system,
};
pub use skeleton::{
    Bone, LocalPose, MAX_SKELETON_BONES, ModelPose, Skeleton, SkinPalette, Trs, mat4_mul_scalar,
};
pub use types::{
    AnimConfig, AnimEvent, AnimEventKind, AnimLookAt, AnimPlayer, AnimSpringBone, AnimTelemetry,
    AnimTwoBoneIk, BlendCurve, LoopMode, MAX_ANIM_COORD, MAX_BONE_SCALE, MIN_BONE_SCALE,
    validate_anim_transform,
};

use scrim_core::{App, Assertion, Error, Plugin, Sim, Transform, Value};
use serde_json::json;

/// Constructs a prescriptive `E-ANIM` error.
#[inline]
pub fn anim_err(msg: impl Into<String>) -> Error {
    Error::new("E-ANIM", msg)
}

fn reject_unknown_params(
    assertion_name: &str,
    params: &Value,
    allowed: &[&str],
) -> Result<(), Error> {
    let Some(obj) = params.as_object() else {
        return Err(Error::path(format!(
            "{assertion_name} params must be a JSON object, got {params}"
        )));
    };
    for key in obj.keys() {
        if !allowed.contains(&key.as_str()) {
            return Err(Error::path(format!(
                "{assertion_name} received unknown parameter `{key}` (allowed: {allowed:?})"
            )));
        }
    }
    Ok(())
}

fn parse_non_neg_f32(assertion_name: &str, params: &Value, field: &str) -> Result<f32, Error> {
    let raw = params.get(field).ok_or_else(|| {
        Error::path(format!(
            "{assertion_name} requires float parameter `{field}`"
        ))
    })?;
    let v = raw.as_f64().ok_or_else(|| {
        Error::path(format!(
            "{assertion_name} `{field}` must be a number, got {raw}"
        ))
    })? as f32;
    if !v.is_finite() || v < 0.0 {
        return Err(Error::path(format!(
            "{assertion_name} `{field}` = {v} must be finite and >= 0.0"
        )));
    }
    Ok(if v == 0.0 { 0.0 } else { v })
}

fn assert_no_bind_flash(sim: &Sim, params: &Value) -> Result<Value, Error> {
    reject_unknown_params("anim::no_bind_flash", params, &[])?;
    let tel = sim.world.try_resource::<AnimTelemetry>()?;
    let pass = tel.steps > 0 && tel.active_players > 0 && tel.bind_pose_frames == 0;
    Ok(json!({
        "pass": pass,
        "steps": tel.steps,
        "active_players": tel.active_players,
        "bind_pose_frames": tel.bind_pose_frames,
    }))
}

fn assert_max_jerk(sim: &Sim, params: &Value) -> Result<Value, Error> {
    reject_unknown_params("anim::max_jerk", params, &["max"])?;
    let max_allowed = parse_non_neg_f32("anim::max_jerk", params, "max")?;
    let tel = sim.world.try_resource::<AnimTelemetry>()?;
    let pass = tel.steps > 0
        && tel.active_players > 0
        && tel.jerk_samples > 0
        && tel.peak_bone_jerk <= max_allowed;
    Ok(json!({
        "pass": pass,
        "steps": tel.steps,
        "active_players": tel.active_players,
        "jerk_samples": tel.jerk_samples,
        "peak_bone_jerk": tel.peak_bone_jerk,
        "max_bone_jerk": tel.max_bone_jerk,
        "max_allowed": max_allowed,
    }))
}

fn assert_max_foot_slide(sim: &Sim, params: &Value) -> Result<Value, Error> {
    reject_unknown_params("anim::max_foot_slide", params, &["max"])?;
    let max_allowed = parse_non_neg_f32("anim::max_foot_slide", params, "max")?;
    let tel = sim.world.try_resource::<AnimTelemetry>()?;
    let pass = tel.steps > 0
        && tel.tracked_foot_players > 0
        && tel.foot_slide_samples > 0
        && tel.peak_foot_slide <= max_allowed;
    Ok(json!({
        "pass": pass,
        "steps": tel.steps,
        "tracked_foot_players": tel.tracked_foot_players,
        "foot_slide_samples": tel.foot_slide_samples,
        "peak_foot_slide": tel.peak_foot_slide,
        "max_foot_slide": tel.max_foot_slide,
        "max_allowed": max_allowed,
    }))
}

fn assert_no_ik_stretch(sim: &Sim, params: &Value) -> Result<Value, Error> {
    reject_unknown_params("anim::no_ik_stretch", params, &["max"])?;
    let max_allowed = parse_non_neg_f32("anim::no_ik_stretch", params, "max")?;
    let tel = sim.world.try_resource::<AnimTelemetry>()?;
    let pass = tel.steps > 0 && tel.active_ik_solves > 0 && tel.peak_ik_stretch <= max_allowed;
    Ok(json!({
        "pass": pass,
        "steps": tel.steps,
        "active_ik_solves": tel.active_ik_solves,
        "peak_ik_stretch": tel.peak_ik_stretch,
        "max_ik_stretch": tel.max_ik_stretch,
        "max_allowed": max_allowed,
    }))
}

static ASSERTIONS: &[Assertion] = &[
    Assertion {
        name: "no_bind_flash",
        params: "{}",
        doc: "Assert anim stepped at least once with >= 1 active player and zero unexpected rest bind-pose flashes",
        f: assert_no_bind_flash,
    },
    Assertion {
        name: "max_jerk",
        params: "{ max: f32 }",
        doc: "Assert anim recorded >= 1 bone jerk sample (>= 3 stepped ticks) and historical peak bone jerk stayed <= `max` m/s",
        f: assert_max_jerk,
    },
    Assertion {
        name: "max_foot_slide",
        params: "{ max: f32 }",
        doc: "Assert anim recorded >= 1 foot-slide sample (>= 2 stepped ticks) and historical peak planted foot slide stayed <= `max` m/s",
        f: assert_max_foot_slide,
    },
    Assertion {
        name: "no_ik_stretch",
        params: "{ max: f32 }",
        doc: "Assert anim ran >= 1 active weighted 2-bone IK solve and historical peak bone-length stretch error stayed <= `max` meters",
        f: assert_no_ik_stretch,
    },
];

fn build_plugin(app: &mut App) {
    app.component::<AnimPlayer>()
        .component::<AnimTwoBoneIk>()
        .component::<AnimLookAt>()
        .component::<AnimSpringBone>()
        .resource(AnimConfig::default())
        .resource(AnimTelemetry::default())
        .event::<AnimEvent>()
        .opaque(
            "anim::library",
            |_| AnimLibrary::new(),
            AnimLibrary::to_bytes,
            |bytes, _| AnimLibrary::from_bytes(bytes),
        )
        .opaque(
            "anim::poses",
            |_| AnimPoseStore::new(),
            AnimPoseStore::to_bytes,
            |bytes, _| AnimPoseStore::from_bytes(bytes),
        );

    app.system("anim::step", system::step_anim)
        .doc("deterministic skeletal clip playback, blending, IK, look-at, spring bones, and motion telemetry")
        .reads::<AnimConfig>()
        .reads::<AnimLookAt>()
        .reads_opaque::<AnimLibrary>()
        .writes::<Transform>()
        .writes::<AnimPlayer>()
        .writes::<AnimTwoBoneIk>()
        .writes::<AnimSpringBone>()
        .writes_opaque::<AnimPoseStore>()
        .writes::<AnimTelemetry>()
        .emits::<AnimEvent>();

    app.schedule(
        r#"
        [[tick]]
        name = "anim::step"
        "#,
    )
    .expect("valid scrim-anim schedule");
}

/// Core `anim` simulation plugin registering reflected skeletal animation components,
/// opaque `"anim::library"` and `"anim::poses"` stores, `anim::step`, and built-in
/// motion-quality assertions (`anim::no_bind_flash`, `anim::max_jerk`,
/// `anim::max_foot_slide`, `anim::no_ik_stretch`).
pub static PLUGIN: Plugin = Plugin {
    name: "anim",
    doc: "Clean-room deterministic 3D skeletal animation, clip blending, 2-bone IK, look-at, spring bones, and motion telemetry",
    build: build_plugin,
    methods: &[],
    assertions: ASSERTIONS,
};
