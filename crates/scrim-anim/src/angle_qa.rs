//! Offline checks for angular motion, including equipment fitted after IK.
//! A valid hand position alone says nothing about the rotation of a glove.
//! All axes, neutral offsets and budgets belong to the caller's rig.
use crate::{
    MAX_POSE_COORD, MAX_POSE_SCALE, MAX_SKELETON_BONES, MIN_POSE_SCALE, MotionAnalyzer,
    MotionFrame, Trs, anim_err,
    skeleton::{quat_conjugate, try_normalize_vec3, vec3_cross, vec3_dot, vec3_len},
    types::canon_f32,
};
use scrim_core::Error;
use scrim_math::{
    dmath,
    glam::{Mat3, Quat, Vec3},
    spatial::{dot4, is_normalized4, normalize4, orthonormalized, quat_mul, rotation},
};

/// Unit axes in the joint's neutral coordinates. `long × flex = lateral`.
/// Flex and lateral are axes of rotation, not directions of displacement.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct JointFrame {
    pub long_axis: Vec3,
    pub flex_axis: Vec3,
    pub lateral_axis: Vec3,
}

/// Index into `MotionFrame::model_bones` with two reference conventions.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum JointReference {
    /// Compare the final orientation of `child` to the orientation of `parent`.
    BoneParent { parent: usize, child: usize },
    /// Map the long axis to mid → distal, and the flex axis toward proximal
    /// projected perpendicular to it. Flip both transverse axes for the other
    /// handedness. `min_bend_deg` excludes poses within this angle of either
    /// collinear configuration. No arbitrary fallback roll is ever assumed.
    FlexionPlane {
        proximal: usize,
        mid: usize,
        distal: usize,
        child: usize,
        min_bend_deg: f32,
        flip_normal: bool,
    },
}

/// Signed inclusive ranges in degrees, within [-180, 180].
/// Twist wraps to (-180°, 180°]. Both exact half turns measure +180°.
/// Overshoots up to 0.0001° are ignored to absorb f32 rotation roundoff.
/// A reported overshoot always uses the supplied bound without that tolerance.
/// `neutral_offset` is the child's rest rotation in the reference frame.
/// `twist_singularity_eps` thresholds the norm of the unnormalized twist
/// quaternion. Set it in [1e-6, 1) to stay above f32 dot product noise.
/// For example, 1e-5 rejects unstable half turns.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct JointAngleLimit {
    pub reference: JointReference,
    pub frame: JointFrame,
    pub neutral_offset: Quat,
    pub twist_deg: [f32; 2],
    pub flex_deg: [f32; 2],
    pub lateral_deg: [f32; 2],
    pub twist_singularity_eps: f32,
}

/// Final rotation in model space, already expressed in the child's joint
/// convention. Only this limit uses the override. Other checks on the
/// same bone can still inspect the unmodified skeleton.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EffectorOverride {
    pub limit_index: usize,
    pub rotation_model: Quat,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AngleAxis {
    Twist,
    Flex,
    Lateral,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AngleViolation {
    pub frame_index: usize,
    pub limit_index: usize,
    pub joint: usize,
    pub axis: AngleAxis,
    pub measured_deg: f32,
    pub min_deg: f32,
    pub max_deg: f32,
    pub overshoot_deg: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AmbiguousReason {
    DegenerateLink,
    CollinearFlexionPlane,
    TwistSingularity,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AmbiguousAngle {
    pub frame_index: usize,
    pub limit_index: usize,
    pub joint: usize,
    pub reason: AmbiguousReason,
}

/// A sample is one (frame, limit) pair. A measured violation is still a
/// valid sample. Zero valid samples provide no evidence about a pose.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct JointAngleReport {
    pub total_frames: usize,
    /// Frames without a single measurable limit, including empty limit lists.
    pub skipped_frames: usize,
    pub valid_samples: usize,
    pub ambiguous_samples: usize,
    /// Ordered by frame, limit input order, then Twist, Flex, Lateral.
    pub violations: Vec<AngleViolation>,
    pub ambiguous: Vec<AmbiguousAngle>,
}

/// One unclamped signed twist/swing measurement for a measurable `(frame, limit)` pair,
/// expressed in degrees using the exact twist-then-swing decomposition of
/// [`MotionAnalyzer::analyze_joint_angles`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct JointAngleSample {
    pub frame_index: usize,
    pub limit_index: usize,
    pub joint: usize,
    /// Signed twist about `frame.long_axis` in `(-180.0, 180.0]` degrees (canonical `+0.0`).
    pub twist_deg: f32,
    /// Signed exponential-map swing about `frame.flex_axis` in `[-180.0, 180.0]` degrees (canonical `+0.0`).
    pub flex_deg: f32,
    /// Signed exponential-map swing about `frame.lateral_axis` in `[-180.0, 180.0]` degrees (canonical `+0.0`).
    pub lateral_deg: f32,
}

impl JointAngleSample {
    /// Returns the measured angle in degrees for the requested [`AngleAxis`].
    #[must_use]
    pub const fn axis_deg(&self, axis: AngleAxis) -> f32 {
        match axis {
            AngleAxis::Twist => self.twist_deg,
            AngleAxis::Flex => self.flex_deg,
            AngleAxis::Lateral => self.lateral_deg,
        }
    }
}

/// Read-only unclamped joint-angle measurements across `(frame, limit)` pairs.
///
/// Unlike [`JointAngleReport`], every measurable `(frame, limit)` sample is retained
/// whether or not it exceeds the authored bounds on [`JointAngleLimit`], letting callers
/// evaluate pose-conditioned coupled bounds on top of `scrim-anim` without duplicating
/// twist/swing decomposition.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct JointAngleMeasurementReport {
    pub total_frames: usize,
    /// Frames without a single measurable limit, including empty limit lists.
    pub skipped_frames: usize,
    pub valid_samples: usize,
    pub ambiguous_samples: usize,
    /// Ordered by frame index, then limit input order.
    pub samples: Vec<JointAngleSample>,
    /// Ordered by frame index, then limit input order.
    pub ambiguous: Vec<AmbiguousAngle>,
}

fn unit(q: Quat) -> Quat {
    // Pick the same representative even for an exact half turn.
    let q = normalize4(q);
    let negative = [q.w, q.x, q.y, q.z]
        .into_iter()
        .find(|v| *v != 0.)
        .is_some_and(|v| v < 0.);
    let q = if negative { -q } else { q };
    Quat::from_xyzw(
        canon_f32(q.x),
        canon_f32(q.y),
        canon_f32(q.z),
        canon_f32(q.w),
    )
}

impl JointReference {
    fn child(self) -> usize {
        match self {
            Self::BoneParent { child, .. } | Self::FlexionPlane { child, .. } => child,
        }
    }

    fn orientation(self, bones: &[Trs], basis: JointFrame) -> Result<Quat, AmbiguousReason> {
        let (proximal, mid, distal, min_bend_deg, flip_normal) = match self {
            Self::BoneParent { parent, .. } => return Ok(unit(bones[parent].rotation)),
            Self::FlexionPlane {
                proximal,
                mid,
                distal,
                min_bend_deg,
                flip_normal,
                ..
            } => (proximal, mid, distal, min_bend_deg, flip_normal),
        };
        let origin = bones[mid].translation;
        let link = |i: usize| {
            try_normalize_vec3(bones[i].translation - origin).ok_or(AmbiguousReason::DegenerateLink)
        };
        let long = link(distal)?;
        let toward = link(proximal)?;
        let cross = vec3_cross(long, toward);
        // atan2 stays well-conditioned near straight and folded poses.
        let bend = dmath::atan2(vec3_len(cross), vec3_dot(long, toward).abs()).to_degrees();
        if bend <= min_bend_deg {
            return Err(AmbiguousReason::CollinearFlexionPlane);
        }
        let normal = try_normalize_vec3(cross).ok_or(AmbiguousReason::CollinearFlexionPlane)?;
        let lateral = if flip_normal { -normal } else { normal };
        let flex = vec3_cross(lateral, long);
        let model = rotation(Mat3::from_cols(long, flex, lateral)).to_glam();
        let axes = rotation(Mat3::from_cols(
            basis.long_axis,
            basis.flex_axis,
            basis.lateral_axis,
        ))
        .to_glam();
        Ok(unit(quat_mul(model, quat_conjugate(axes))))
    }
}

impl JointAngleLimit {
    fn validate(self, count: usize) -> Result<(), Error> {
        let in_bounds = match self.reference {
            JointReference::BoneParent { parent, child } => {
                parent < count && child < count && parent != child
            }
            JointReference::FlexionPlane {
                proximal,
                mid,
                distal,
                child,
                min_bend_deg,
                ..
            } => {
                if !(0.0..90.).contains(&min_bend_deg) {
                    return Err(anim_err("min_bend_deg must be in [0, 90)"));
                }
                [proximal, mid, distal, child].iter().all(|i| *i < count)
                    && proximal != mid
                    && mid != distal
                    && proximal != distal
            }
        };
        if !in_bounds {
            return Err(anim_err(
                "reference indices must be in bounds and links distinct",
            ));
        }
        let JointFrame {
            long_axis: a,
            flex_axis: b,
            lateral_axis: c,
        } = self.frame;
        if ![a, b, c]
            .into_iter()
            .all(|v| v.is_finite() && (vec3_dot(v, v) - 1.).abs() <= 1e-4)
            || vec3_dot(a, b).abs() > 1e-4
            || vec3_len(vec3_cross(a, b) - c) > 1e-4
        {
            return Err(anim_err(
                "joint axes must form a right-handed orthonormal frame",
            ));
        }
        if !is_normalized4(self.neutral_offset) {
            return Err(anim_err("neutral_offset must be a unit rotation"));
        }
        for [lo, hi] in [self.twist_deg, self.flex_deg, self.lateral_deg] {
            if !(-180. <= lo && lo <= hi && hi <= 180.) {
                return Err(anim_err("angles require -180 <= min <= max <= 180"));
            }
        }
        if !(1e-6..1.).contains(&self.twist_singularity_eps) {
            return Err(anim_err(
                "twist_singularity_eps must be in [1e-6, 1) above f32 dot product noise",
            ));
        }
        Ok(())
    }

    fn measure(self, bones: &[Trs], child: Quat) -> Result<[f32; 3], AmbiguousReason> {
        let reference = self.reference.orientation(bones, self.frame)?;
        let rest = quat_mul(reference, unit(self.neutral_offset));
        let child = unit(child);
        let mut delta = quat_mul(quat_conjugate(rest), child);
        // This scalar is the dot product. The paired sum cancels exactly
        // for a half turn about any coordinate axis in a rotated frame.
        // An unpaired sum may leave a tiny negative scalar at the seam.
        delta.w = dot4(rest, child);
        let q = unit(delta);
        // Accept small input rounding errors, but measure in the same unit
        // frame that rotation() uses to construct the flexion reference.
        let axes = orthonormalized(Mat3::from_cols(
            self.frame.long_axis,
            self.frame.flex_axis,
            self.frame.lateral_axis,
        ));
        let long = axes.x_axis;
        let axial = vec3_dot(Vec3::new(q.x, q.y, q.z), long);
        let mag = dmath::hypot(axial, q.w);
        if mag <= self.twist_singularity_eps {
            return Err(AmbiguousReason::TwistSingularity);
        }
        let xyz = long * (axial / mag);
        let twist = Quat::from_xyzw(xyz.x, xyz.y, xyz.z, q.w / mag);
        // Parent twist first. Removing it on the left keeps the swing
        // axes in the neutral frame even after forearm pronation.
        let swing = unit(quat_mul(quat_conjugate(twist), q));
        let vector = Vec3::new(swing.x, swing.y, swing.z);
        let len = vec3_len(vector);
        let k = if len < 1e-6 {
            2.
        } else {
            2. * dmath::atan2(len, swing.w) / len
        };
        let degrees = |radians: f32| canon_f32(dmath::clamp(radians.to_degrees(), -180., 180.));
        // Keep the side of the seam even if a near half turn rounds to
        // 180 in degrees. Only an exact half turn uses the canonical +180.
        let turn = if q.w == 0. {
            180.
        } else if axial.abs() > q.w {
            let abs_turn = 180. - degrees(2. * dmath::atan2(q.w, axial.abs()));
            dmath::min(abs_turn, 180f32.next_down()).copysign(axial)
        } else {
            degrees(2. * dmath::atan2(axial, q.w))
        };
        Ok([
            turn,
            degrees(k * vec3_dot(vector, axes.y_axis)),
            degrees(k * vec3_dot(vector, axes.z_axis)),
        ])
    }
}

fn validate_frame(frame: &MotionFrame, count: usize) -> Result<(), Error> {
    if !(frame.dt.is_finite() && frame.dt > 0.) {
        return Err(anim_err("dt must be positive and finite"));
    }
    if frame.model_bones.len() != count
        || frame
            .local_bones
            .as_ref()
            .is_some_and(|bones| bones.len() != count)
    {
        return Err(anim_err("inconsistent bone buffers"));
    }
    let check = |t: Trs| {
        if !is_normalized4(t.rotation) {
            return Err(anim_err("expected a unit quaternion"));
        }
        t.validated_with_bounds(MAX_POSE_COORD, MIN_POSE_SCALE, MAX_POSE_SCALE, "transform")
            .map(|_| ())
    };
    if !is_normalized4(frame.body_rot) {
        return Err(anim_err("body_rot must be a unit quaternion"));
    }
    check(Trs::from_tr(frame.body_pos, Quat::IDENTITY))
        .map_err(|e| anim_err(format!("body_pos: {}", e.message)))?;
    for (kind, bones) in [
        ("model", frame.model_bones.as_slice()),
        ("local", frame.local_bones.as_deref().unwrap_or_default()),
    ] {
        for (i, trs) in bones.iter().enumerate() {
            check(*trs).map_err(|e| anim_err(format!("{kind} bone {i}: {}", e.message)))?;
        }
    }
    Ok(())
}

struct JointAnglePassSummary {
    total_frames: usize,
    skipped_frames: usize,
    valid_samples: usize,
    ambiguous: Vec<AmbiguousAngle>,
}

fn run_joint_angle_pass(
    frames: &[MotionFrame],
    limits: &[JointAngleLimit],
    overrides: &[&[EffectorOverride]],
    mut on_sample: impl FnMut(&JointAngleLimit, JointAngleSample),
) -> Result<JointAnglePassSummary, Error> {
    if !overrides.is_empty() && overrides.len() != frames.len() {
        return Err(anim_err(
            "expected one override slice per frame or an empty list",
        ));
    }
    let count = frames
        .first()
        .map_or(MAX_SKELETON_BONES, |f| f.model_bones.len());
    if count == 0 || count > MAX_SKELETON_BONES {
        return Err(anim_err(format!(
            "frame 0: model_bones length {count} must be in 1..={MAX_SKELETON_BONES}"
        )));
    }
    for (i, limit) in limits.iter().enumerate() {
        limit
            .validate(count)
            .map_err(|e| anim_err(format!("joint limit {i}: {}", e.message)))?;
    }
    let mut slots = vec![None; limits.len()];
    for (i, f) in frames.iter().enumerate() {
        validate_frame(f, count).map_err(|e| anim_err(format!("frame {i}: {}", e.message)))?;
        for o in overrides.get(i).copied().unwrap_or_default() {
            let label = || format!("frame {i} override for limit {}", o.limit_index);
            let slot = slots
                .get_mut(o.limit_index)
                .ok_or_else(|| anim_err(format!("{} out of range", label())))?;
            if slot.replace(i) == Some(i) {
                return Err(anim_err(format!("duplicate {}", label())));
            }
            if !is_normalized4(o.rotation_model) {
                return Err(anim_err(format!("{} needs a unit quaternion", label())));
            }
        }
    }
    let mut skipped_frames = 0usize;
    let mut valid_samples = 0usize;
    let mut ambiguous = Vec::new();
    let mut rotations = vec![None; limits.len()];
    for (frame_index, f) in frames.iter().enumerate() {
        rotations.fill(None);
        for o in overrides.get(frame_index).copied().unwrap_or_default() {
            rotations[o.limit_index] = Some(o.rotation_model);
        }
        let old = valid_samples;
        for (limit_index, limit) in limits.iter().enumerate() {
            let joint = limit.reference.child();
            let child = rotations[limit_index].unwrap_or(f.model_bones[joint].rotation);
            let [twist_deg, flex_deg, lateral_deg] = match limit.measure(&f.model_bones, child) {
                Ok(a) => a,
                Err(reason) => {
                    ambiguous.push(AmbiguousAngle {
                        frame_index,
                        limit_index,
                        joint,
                        reason,
                    });
                    continue;
                }
            };
            valid_samples += 1;
            on_sample(
                limit,
                JointAngleSample {
                    frame_index,
                    limit_index,
                    joint,
                    twist_deg,
                    flex_deg,
                    lateral_deg,
                },
            );
        }
        if valid_samples == old {
            skipped_frames += 1;
        }
    }
    Ok(JointAnglePassSummary {
        total_frames: frames.len(),
        skipped_frames,
        valid_samples,
        ambiguous,
    })
}

impl MotionAnalyzer {
    /// Report joint angles outside authored budgets, without mutating a pose.
    ///
    /// `overrides` is empty or contains one slice for each frame. An empty
    /// slice keeps all sampled rotations. Within each frame supply at most
    /// one override per limit, in any order. Pass `&[]` for bone-only QA.
    /// Every transform is validated, even for an overridden or unused bone.
    /// Each frame's `dt` must be finite and greater than zero.
    pub fn analyze_joint_angles(
        frames: &[MotionFrame],
        limits: &[JointAngleLimit],
        overrides: &[&[EffectorOverride]],
    ) -> Result<JointAngleReport, Error> {
        let mut violations = Vec::new();
        let summary = run_joint_angle_pass(frames, limits, overrides, |limit, sample| {
            let axes = [
                (AngleAxis::Twist, limit.twist_deg, sample.twist_deg),
                (AngleAxis::Flex, limit.flex_deg, sample.flex_deg),
                (AngleAxis::Lateral, limit.lateral_deg, sample.lateral_deg),
            ];
            for (axis, [lo, hi], measured_deg) in axes {
                let excess = (measured_deg - dmath::clamp(measured_deg, lo, hi)).abs();
                if excess > 0.0001 {
                    violations.push(AngleViolation {
                        frame_index: sample.frame_index,
                        limit_index: sample.limit_index,
                        joint: sample.joint,
                        axis,
                        measured_deg,
                        min_deg: canon_f32(lo),
                        max_deg: canon_f32(hi),
                        overshoot_deg: excess,
                    });
                }
            }
        })?;
        let ambiguous_samples = summary.ambiguous.len();
        Ok(JointAngleReport {
            total_frames: summary.total_frames,
            skipped_frames: summary.skipped_frames,
            valid_samples: summary.valid_samples,
            ambiguous_samples,
            violations,
            ambiguous: summary.ambiguous,
        })
    }

    /// Measure unclamped signed twist and swing angles for every measurable `(frame, limit)` pair,
    /// without mutating a pose.
    ///
    /// Shares identical upfront `E-ANIM` validation, `EffectorOverride` semantics, twist-then-swing
    /// decomposition, and ambiguity classification with [`Self::analyze_joint_angles`]. Authored
    /// `[min, max]` ranges on each [`JointAngleLimit`] are still validated to lie in
    /// `-180 <= min <= max <= 180` (pass `[-180.0, 180.0]` when using a limit solely as a
    /// measurement frame), but do not filter or clamp the emitted [`JointAngleSample`]s.
    pub fn measure_joint_angles(
        frames: &[MotionFrame],
        limits: &[JointAngleLimit],
        overrides: &[&[EffectorOverride]],
    ) -> Result<JointAngleMeasurementReport, Error> {
        let mut samples = Vec::new();
        let summary = run_joint_angle_pass(frames, limits, overrides, |_limit, sample| {
            samples.push(sample);
        })?;
        let ambiguous_samples = summary.ambiguous.len();
        Ok(JointAngleMeasurementReport {
            total_frames: summary.total_frames,
            skipped_frames: summary.skipped_frames,
            valid_samples: summary.valid_samples,
            ambiguous_samples,
            samples,
            ambiguous: summary.ambiguous,
        })
    }
}
