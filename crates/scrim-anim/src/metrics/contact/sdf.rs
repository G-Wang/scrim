//! Geometric checks on finished poses. A probe is independent of any
//! optimization pad, collision capsule or skinning implementation.
use super::{
    MAX_POSE_COORD, MotionAnalyzer, MotionFrame, anim_err, attachment_bone_count,
    attachment_offset, attachment_transforms, vec3_in_range,
};
use scrim_core::Error;
use scrim_math::{
    bits::canonical_f64,
    glam::{DVec3, Vec3},
    sdf::SdfNode,
};

/// A rigid probe attached to a bone. Set `radius` to zero for a point.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AttachmentSampleSphere {
    /// Index into each frame's model bones.
    pub bone_index: usize,
    /// Centre in bone coordinates, before the bone's scale and rotation.
    pub local_point: Vec3,
    /// Nonnegative **world** radius in metres. Scaling moves the centre
    /// but does not turn the probe into an ellipsoid.
    pub radius: f32,
}

/// First occurrence of the minimum, in frame then sample order.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WorstSdfClearanceEvent {
    pub frame_index: usize,
    pub sample_index: usize,
    pub bone_index: usize,
    /// World-space centre of the probe, in metres.
    pub world_center: [f64; 3],
    /// World-space closest point returned by the SDF query, in metres.
    /// Inside overlapping members of a union this is a witness on the
    /// selected child and may be inside another child.
    pub closest_point: [f64; 3],
    /// Signed distance at the centre minus the world radius, in metres.
    pub signed_clearance_m: f64,
}

/// Signed clearance at the supplied samples. No tolerance is applied.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SdfClearanceReport {
    /// Number of sample/frame pairs queried, excluding absent surfaces.
    pub evaluated_samples: usize,
    /// Strictly negative clearances. Exact contact does not count.
    pub penetration_count: usize,
    /// `None` for no comparisons, `Some(0.0)` for grazing contact.
    pub min_signed_clearance_m: Option<f64>,
    /// Present whenever at least one sample was evaluated, even for a gap.
    pub worst: Option<WorstSdfClearanceEvent>,
}

// Call only after prepare() has checked the entire tree, including the
// depth bound. The math crate also accepts dimensions beyond the pose
// domain, where even metres may disappear when translating a witness.
fn in_pose_domain(node: &SdfNode) -> bool {
    use scrim_math::sdf::SdfPrimitive::*;
    let bounded = |x: f64| x.abs() <= f64::from(MAX_POSE_COORD);
    let xyz = |p: [f64; 3]| p.into_iter().all(bounded);
    match node {
        SdfNode::Transform {
            child, translation, ..
        } => xyz(*translation) && in_pose_domain(child),
        SdfNode::Union(children) => children.iter().all(in_pose_domain),
        SdfNode::SmoothUnion { k, children } => bounded(*k) && children.iter().all(in_pose_domain),
        SdfNode::SmoothSubtract { k, base, subtract } => {
            bounded(*k) && in_pose_domain(base) && in_pose_domain(subtract)
        }
        SdfNode::Primitive(shape) => match *shape {
            Sphere { radius } => bounded(radius),
            Capsule { a, b, radius } => xyz(a) && xyz(b) && bounded(radius),
            Box { half_extents } => xyz(half_extents),
            RoundedBox {
                half_extents,
                radius,
            } => xyz(half_extents) && bounded(radius),
            Cylinder {
                half_height,
                radius,
            } => bounded(half_height) && bounded(radius),
            Plane { offset, .. } => bounded(offset),
        },
    }
}

// Component-wise TwoSum. Keep the rounding residual when a probe is
// millimetres away from a joint or shape at a large world translation.
// Inputs have already passed the bounded pose checks.
fn split_sum(a: DVec3, b: DVec3) -> (DVec3, DVec3) {
    let sum = a + b;
    let from_b = sum - a;
    (sum, (a - (sum - from_b)) + (b - from_b))
}

impl MotionAnalyzer {
    /// Check final model-space transforms against one world-space analytical
    /// SDF per frame. Use `None` where the object is absent. A single field can
    /// contain multiple shapes via [`SdfNode::Union`].
    ///
    /// Like [`MotionAnalyzer::attachment_clearance`], this uses only the body
    /// transform and model bones. It does not consult or change solver settings,
    /// contact targets, or enabled pads. Local points, probe radii,
    /// SDF translations and primitive dimensions/offsets must be
    /// finite and bounded in magnitude by [`MAX_POSE_COORD`]. Transform,
    /// query and ranking arithmetic use `f64`.
    ///
    /// A negative value flags overlap. Sparse samples cannot certify a whole
    /// triangle mesh, deformation between samples or continuous swept motion.
    /// A union uses the minimum child distance, not a penetration depth for
    /// the entire union.
    ///
    /// ```
    /// use scrim_anim::{AttachmentSampleSphere, MotionAnalyzer, MotionFrame, Trs};
    /// use scrim_math::{glam::{Quat, Vec3}, sdf::{SdfNode, SdfPrimitive}};
    /// let frame = MotionFrame {
    ///     dt: 1.0 / 60.0, body_pos: Vec3::ZERO, body_rot: Quat::IDENTITY,
    ///     model_bones: vec![Trs::IDENTITY], local_bones: None,
    /// };
    /// let ball = SdfNode::Primitive(SdfPrimitive::Sphere { radius: 0.25 });
    /// let probe = AttachmentSampleSphere {
    ///     bone_index: 0, local_point: Vec3::X * 0.375, radius: 0.125,
    /// };
    /// let report = MotionAnalyzer::attachment_sdf_clearance(
    ///     &[frame], &[probe], &[Some(&ball)]
    /// ).unwrap();
    /// assert_eq!(report.min_signed_clearance_m, Some(0.0));
    /// assert_eq!(report.worst.unwrap().closest_point, [0.25, 0.0, 0.0]);
    /// ```
    pub fn attachment_sdf_clearance(
        frames: &[MotionFrame],
        samples: &[AttachmentSampleSphere],
        surfaces: &[Option<&SdfNode>],
    ) -> Result<SdfClearanceReport, Error> {
        const LABEL: &str = "attachment_sdf_clearance";
        if frames.len() != surfaces.len() {
            return Err(anim_err(format!(
                "{LABEL}: {} frames but {} surfaces",
                frames.len(),
                surfaces.len()
            )));
        }
        let count = attachment_bone_count(frames, LABEL)?;
        for (i, s) in samples.iter().enumerate() {
            if s.bone_index >= count {
                return Err(anim_err(format!(
                    "{LABEL} sample {i}: bone {} outside 0..{count}",
                    s.bone_index
                )));
            }
            if !vec3_in_range(s.local_point, -MAX_POSE_COORD, MAX_POSE_COORD) {
                return Err(anim_err(format!(
                    "{LABEL} sample {i}: local_point must be finite within ±{MAX_POSE_COORD}"
                )));
            }
            if !(0.0..=MAX_POSE_COORD).contains(&s.radius) {
                return Err(anim_err(format!(
                    "{LABEL} sample {i}: radius must be finite in 0..={MAX_POSE_COORD}"
                )));
            }
        }
        let mut report = SdfClearanceReport::default();
        let mut bones = Vec::with_capacity(count);
        for (frame_index, (frame, &surface)) in frames.iter().zip(surfaces).enumerate() {
            let error = |why: &str| anim_err(format!("{LABEL} frame {frame_index}: {why}"));
            let body = attachment_transforms(frame, count, &mut bones, &error)?;
            let Some(surface) = surface else {
                continue;
            };
            let sdf = surface
                .prepare()
                .map_err(|e| error(&format!("surface: {e}")))?;
            if !in_pose_domain(surface) {
                return Err(error(&format!(
                    "surface: SDF coordinates and dimensions must be within ±{MAX_POSE_COORD}"
                )));
            }
            // Use checked transforms for validation, but normalize the source
            // rotations directly in f64. Rounding a nearly unit quaternion
            // through f32 first can reverse a small signed clearance.
            let rotation = frame.body_rot.as_dquat().normalize();
            report.evaluated_samples = report
                .evaluated_samples
                .checked_add(samples.len())
                .ok_or_else(|| error("sample count overflow"))?;
            for (sample_index, s) in samples.iter().enumerate() {
                let bone = frame.model_bones[s.bone_index];
                let (origin, joint_error) = split_sum(
                    body.translation.as_dvec3(),
                    rotation * bone.translation.as_dvec3(),
                );
                let (center, local_error) =
                    split_sum(origin, rotation * attachment_offset(bone, s.local_point));
                let world_center = center.to_array().map(canonical_f64);
                let hit = sdf
                    .query_with_offset(world_center, (joint_error + local_error).to_array())
                    .map_err(|e| error(&format!("sample {sample_index}: {e}")))?;
                let distance = canonical_f64(hit.signed_distance - f64::from(s.radius));
                if !distance.is_finite() || !hit.closest_point.iter().all(|v| v.is_finite()) {
                    return Err(error(&format!(
                        "sample {sample_index}: non-finite SDF result"
                    )));
                }
                report.penetration_count += usize::from(distance < 0.);
                if report
                    .min_signed_clearance_m
                    .is_none_or(|min| distance < min)
                {
                    report.min_signed_clearance_m = Some(distance);
                    report.worst = Some(WorstSdfClearanceEvent {
                        frame_index,
                        sample_index,
                        bone_index: s.bone_index,
                        world_center,
                        closest_point: hit.closest_point.map(canonical_f64),
                        signed_clearance_m: distance,
                    });
                }
            }
        }
        Ok(report)
    }
}
