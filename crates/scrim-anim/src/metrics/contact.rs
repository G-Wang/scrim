//! Offline contact QA. The controller labels support changes and the point
//! touching the support. The analyzer measures the final, solved transforms.
use super::{
    MAX_POSE_COORD, MAX_POSE_SCALE, MIN_POSE_SCALE, MotionAnalyzer, MotionFrame, MotionSummary,
    Skeleton, Trs,
};
use crate::{
    anim_err,
    skeleton::MAX_SKELETON_BONES,
    types::{canon_f32, vec3_in_range},
};
use scrim_core::Error;
use scrim_math::{
    glam::{DVec3, Vec3},
    spatial::is_normalized4,
};
use std::collections::BTreeMap;

/// Feet are evaluated left to right at each sample.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FootSide {
    Left,
    Right,
}

/// A pivot keeps a contact even though the ankle may travel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ContactPhase {
    Swing,
    Stance,
    Pivot,
}

impl ContactPhase {
    /// Whether adjoining samples can form a measured pair.
    pub fn is_planted(self) -> bool {
        matches!(self, Self::Stance | Self::Pivot)
    }
}

/// A diagnostic label. Use the support ID to distinguish two stairs or props.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SupportKind {
    StaticGround,
    Slope,
    Stair,
    MovingPlatform,
    Prop,
    Custom(u16),
}

/// Expected contact for one foot at a particular tick.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FootContactAnnotation {
    /// Use `Swing` to explicitly mark an unplanted sample.
    pub phase: ContactPhase,
    /// Point on the sole, relative to the foot bone, e.g. a heel or toe.
    pub local_point: Vec3,
    /// Stable identity of the surface. An ID has one kind across the full trace.
    pub support_id: u64,
    /// Label reported with the worst pair.
    pub support_kind: SupportKind,
    /// Support-local to world. Use identity for fixed world geometry.
    /// Displacements use the current sample's scale to recover metres.
    pub support_transform: Trs,
    /// Unit normal in support space. Length tolerance is 0.001.
    pub support_normal_local: Vec3,
}

/// The two feet can have independent phases and supports.
/// Missing annotations interrupt a run on the corresponding side.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FrameFootContacts {
    pub left: Option<FootContactAnnotation>,
    pub right: Option<FootContactAnnotation>,
}

/// Describes the evidence available to the caller.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SlipSource {
    /// At least one consecutive planted pair on the same support.
    Annotated,
    /// Only the original heuristic in `AnnotatedMotionSummary::motion` is available.
    HeuristicFallback,
    /// The caller supplied annotations, but no usable pair.
    NoSamples,
}

/// First maximum in frame order, left side first on an exact tie.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WorstContactEvent {
    /// Zero-based index of the second sample in the pair.
    pub frame_index: usize,
    pub side: FootSide,
    pub support_id: u64,
    pub support_kind: SupportKind,
    pub value_m: f32,
}

/// All peak values and events are `None` if there are no measured pairs.
/// A measured zero instead has `Some(0.0)` and a corresponding first event.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ContactSlipReport {
    pub source: SlipSource,
    /// Counted per side, including both feet in double support.
    pub evaluated_pairs: usize,
    pub declared_planted_samples: usize,
    /// Maximum one-step displacement of the same sole point projected
    /// against the current sample's support normal.
    pub peak_tangential_slip_m: Option<f32>,
    /// Maximum net drift over an uninterrupted plant, measured in its onset plane.
    /// Each step tracks the current sole point through both poses. A heel-to-toe
    /// switch contributes only the new point's motion and preserves prior drift.
    pub peak_anchor_slip_m: Option<f32>,
    /// Unsigned lift or penetration relative to the support's onset
    /// plane. Changing from heel to toe does not reset this plane.
    pub peak_normal_separation_m: Option<f32>,
    pub worst_slip: Option<WorstContactEvent>,
    pub worst_anchor_slip: Option<WorstContactEvent>,
    pub worst_separation: Option<WorstContactEvent>,
}

/// Both reports are computed independently from the same samples.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AnnotatedMotionSummary {
    /// The original [`MotionAnalyzer::analyze`] output, including its slide ratios.
    pub motion: MotionSummary,
    pub contacts: ContactSlipReport,
}

// Keep large translations separate until they cancel. Rounding the sum of a
// large origin and the sole before differencing adds a small systematic error
// on every direction reversal when the contact label changes.
#[derive(Clone, Copy, Default)]
struct SupportPoint {
    root: DVec3,
    joint: DVec3,
    sole: DVec3,
}

impl SupportPoint {
    fn delta(self, previous: Self) -> DVec3 {
        (self.root - previous.root) + (self.joint - previous.joint) + (self.sole - previous.sole)
    }
}

#[derive(Clone, Copy)]
struct Plant {
    body: Trs,
    bone: Trs,
    support: Trs,
    id: u64,
    net_delta: DVec3,
    plane_origin: SupportPoint,
    onset_normal: DVec3,
}

fn attachment_offset(bone: Trs, point: Vec3) -> DVec3 {
    bone.rotation.as_dquat().normalize() * (bone.scale.as_dvec3() * point.as_dvec3())
}

impl Plant {
    fn point(&self, p: Vec3) -> SupportPoint {
        let basis = self.support.rotation.as_dquat().normalize().conjugate();
        let scale = self.support.scale.as_dvec3();
        let body = self.body.rotation.as_dquat().normalize();
        let bone = self.bone;
        let local = attachment_offset(bone, p);
        let offset = self.body.translation.as_dvec3() - self.support.translation.as_dvec3();
        SupportPoint {
            root: (basis * offset) / scale,
            joint: (basis * (body * bone.translation.as_dvec3())) / scale,
            sole: (basis * (body * local)) / scale,
        }
    }

    // Transport the previous support point to the current surface.
    // In the support's rotated axes vectors scale by S and normals by
    // inverse transpose. A further rotation would preserve dot products.
    fn measure(&self, d: DVec3, n: DVec3) -> (f32, f32) {
        let scale = self.support.scale.as_dvec3();
        let delta = scale * d;
        let unit = (n / scale).normalize();
        let normal = delta.dot(unit);
        (
            canon_f32((delta - unit * normal).length() as f32),
            canon_f32(normal.abs() as f32),
        )
    }
}

fn checked(trs: Trs, label: &str) -> Result<Trs, Error> {
    if !is_normalized4(trs.rotation) {
        return Err(anim_err(format!(
            "{label} rotation must be a finite unit quaternion"
        )));
    }
    trs.validated_with_bounds(MAX_POSE_COORD, MIN_POSE_SCALE, MAX_POSE_SCALE, label)
}

impl ContactSlipReport {
    fn new(source: SlipSource) -> Self {
        Self {
            source,
            evaluated_pairs: 0,
            declared_planted_samples: 0,
            peak_tangential_slip_m: None,
            peak_anchor_slip_m: None,
            peak_normal_separation_m: None,
            worst_slip: None,
            worst_anchor_slip: None,
            worst_separation: None,
        }
    }

    fn observe(
        &mut self,
        frame_index: usize,
        side: FootSide,
        c: FootContactAnnotation,
        body: Trs,
        bone: Trs,
        last: Option<Plant>,
    ) -> Result<Option<Plant>, Error> {
        if !vec3_in_range(c.local_point, -MAX_POSE_COORD, MAX_POSE_COORD) {
            return Err(anim_err(format!(
                "local_point must be finite within ±{MAX_POSE_COORD}"
            )));
        }
        let n = c.support_normal_local.as_dvec3();
        if !n.is_finite() || (n.length() - 1.).abs() > 1e-3 {
            return Err(anim_err(
                "support_normal_local must be a finite unit vector",
            ));
        }
        let support = checked(c.support_transform, "support_transform")?;
        if !c.phase.is_planted() {
            return Ok(None);
        }
        self.declared_planted_samples += 1;
        let mut here = Plant {
            body,
            bone,
            support,
            id: c.support_id,
            net_delta: DVec3::ZERO,
            plane_origin: SupportPoint::default(),
            onset_normal: n,
        };
        let point = here.point(c.local_point);
        if !point.root.is_finite() || !point.joint.is_finite() || !point.sole.is_finite() {
            return Err(anim_err("contact in support space is not finite"));
        }
        let Some(prev) = last.filter(|p| p.id == c.support_id) else {
            here.plane_origin = point;
            return Ok(Some(here));
        };
        // The support plane survives a heel-to-toe pivot, even when
        // the new contact is already above or below it.
        here.plane_origin = prev.plane_origin;
        here.onset_normal = prev.onset_normal;
        // Transport the anchor with the selected material on both stance
        // and pivot ticks. Differencing the same point across poses cancels
        // label motion exactly, even on a scaled foot. Summing signed
        // support-local steps retains earlier slip and lets a return trip
        // cancel it. For a fixed point this telescopes to point - onset.
        let step = point.delta(prev.point(c.local_point));
        here.net_delta = prev.net_delta + step;
        let (slip, _) = here.measure(step, n);
        let (drift, _) = here.measure(here.net_delta, here.onset_normal);
        let (_, lift) = here.measure(point.delta(here.plane_origin), here.onset_normal);
        if !slip.is_finite() || !drift.is_finite() || !lift.is_finite() {
            return Err(anim_err("non-finite displacement in support frame"));
        }
        self.source = SlipSource::Annotated;
        self.evaluated_pairs += 1;
        let event = |value_m| WorstContactEvent {
            frame_index,
            side,
            support_id: c.support_id,
            support_kind: c.support_kind,
            value_m,
        };
        if self.peak_tangential_slip_m.is_none_or(|v| slip > v) {
            self.peak_tangential_slip_m = Some(slip);
            self.worst_slip = Some(event(slip));
        }
        if self.peak_normal_separation_m.is_none_or(|v| lift > v) {
            self.peak_normal_separation_m = Some(lift);
            self.worst_separation = Some(event(lift));
        }
        if self.peak_anchor_slip_m.is_none_or(|v| drift > v) {
            self.peak_anchor_slip_m = Some(drift);
            self.worst_anchor_slip = Some(event(drift));
        }
        Ok(Some(here))
    }
}

impl MotionAnalyzer {
    /// Analyze annotated foot slip in each support's frame. `feet` holds
    /// left and right model bone indices. Supply one optional entry per
    /// frame, including missing samples. A gap, swing or change of support
    /// ends the previous run. The first planted sample sets the anchor.
    ///
    /// An all-`None` stream still validates the frames and returns the
    /// original heuristic. Use two distinct foot indices when supplied.
    /// Frame 0 permits +0.0 duration. Every later duration must be positive.
    /// Invalid transforms, counts, annotations or tolerances return `E-ANIM`.
    pub fn analyze_with_contacts(
        frames: &[MotionFrame],
        contacts: &[Option<FrameFootContacts>],
        feet: Option<[usize; 2]>,
        skeleton: Option<&Skeleton>,
        bind_eps: f32,
    ) -> Result<AnnotatedMotionSummary, Error> {
        if frames.len() != contacts.len() {
            return Err(anim_err(format!(
                "analyze_with_contacts: {} frames but {} contact samples",
                frames.len(),
                contacts.len()
            )));
        }
        if !bind_eps.is_finite() || bind_eps < 0. {
            return Err(anim_err(format!(
                "analyze_with_contacts: invalid bind_eps={bind_eps}"
            )));
        }
        let count = skeleton
            .map(Skeleton::bone_count)
            .or_else(|| frames.first().map(|f| f.model_bones.len()))
            .unwrap_or(MAX_SKELETON_BONES);
        if count > MAX_SKELETON_BONES {
            return Err(anim_err(format!(
                "analyze_with_contacts: {count} bones exceed {MAX_SKELETON_BONES}"
            )));
        }
        if let Some([l, r]) = feet
            && (l == r || l >= count || r >= count)
        {
            return Err(anim_err(format!(
                "analyze_with_contacts: distinct foot indices required in 0..{count}, got [{l}, {r}]"
            )));
        }
        let mut report = ContactSlipReport::new(SlipSource::HeuristicFallback);
        let mut prev = [None; 2];
        let mut kinds = BTreeMap::new();
        for (i, (frame, record)) in frames.iter().zip(contacts).enumerate() {
            let error = |why: &str| anim_err(format!("analyze_with_contacts frame {i}: {why}"));
            if !frame.dt.is_finite() || frame.dt.is_sign_negative() || (i > 0 && frame.dt == 0.) {
                return Err(error(&format!("invalid dt={}", frame.dt)));
            }
            let body = checked(Trs::from_tr(frame.body_pos, frame.body_rot), "body")
                .map_err(|e| error(&e.message))?;
            // The heuristic reads non-foot bones as well. Reject malformed
            // streams before handing them to either measurement path.
            for (kind, bones) in [
                ("model", Some(&frame.model_bones)),
                ("local", frame.local_bones.as_ref()),
            ] {
                let Some(bones) = bones else {
                    continue;
                };
                if bones.len() != count {
                    return Err(error(&format!(
                        "expected {count} {kind} bones, found {}",
                        bones.len()
                    )));
                }
                for (j, bone) in bones.iter().enumerate() {
                    checked(*bone, kind).map_err(|e| error(&format!("bone {j}: {}", e.message)))?;
                }
            }
            let Some(c) = record else {
                prev = [None; 2];
                continue;
            };
            let indices =
                feet.ok_or_else(|| error("annotations require left and right foot indices"))?;
            if report.source == SlipSource::HeuristicFallback {
                report.source = SlipSource::NoSamples;
            }
            for (slot, side, a) in [(0, FootSide::Left, c.left), (1, FootSide::Right, c.right)] {
                let Some(a) = a else {
                    prev[slot] = None;
                    continue;
                };
                if *kinds.entry(a.support_id).or_insert(a.support_kind) != a.support_kind {
                    return Err(error(&format!(
                        "{side:?} support {} changed kind to {:?}",
                        a.support_id, a.support_kind
                    )));
                }
                let index = indices[slot];
                prev[slot] = report
                    .observe(i, side, a, body, frame.model_bones[index], prev[slot])
                    .map_err(|e| error(&format!("{side:?} bone {index}: {}", e.message)))?;
            }
        }
        Ok(AnnotatedMotionSummary {
            motion: Self::analyze(frames, feet, skeleton, bind_eps),
            contacts: report,
        })
    }
}

/// One oriented plane in the support's own coordinates. The positive side
/// of the plane is free space. Points on the plane have zero clearance.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SupportPlane {
    /// Stable across samples, even when the support moves.
    pub support_id: u64,
    pub support_kind: SupportKind,
    /// Local to world. Use identity to author a plane in world coordinates.
    pub support_transform: Trs,
    pub plane_point_local: Vec3,
    /// Unit normal before applying the support transform.
    pub support_normal_local: Vec3,
}

mod sdf;
pub use sdf::{AttachmentSampleSphere, SdfClearanceReport, WorstSdfClearanceEvent};

// Plane and SDF measurements accept exactly the same pose domain, even
// when the current frame has no surface or the list of samples is empty.
fn attachment_bone_count(frames: &[MotionFrame], label: &str) -> Result<usize, Error> {
    let count = frames
        .first()
        .map_or(MAX_SKELETON_BONES, |frame| frame.model_bones.len());
    if count > MAX_SKELETON_BONES {
        return Err(anim_err(format!(
            "{label}: {count} bones exceed {MAX_SKELETON_BONES}"
        )));
    }
    Ok(count)
}

fn attachment_transforms(
    frame: &MotionFrame,
    count: usize,
    bones: &mut Vec<Trs>,
    error: &dyn Fn(&str) -> Error,
) -> Result<Trs, Error> {
    let body = checked(Trs::from_tr(frame.body_pos, frame.body_rot), "body")
        .map_err(|e| error(&e.message))?;
    if frame.model_bones.len() != count {
        return Err(error(&format!(
            "expected {count} model bones, found {}",
            frame.model_bones.len()
        )));
    }
    bones.clear();
    for (i, b) in frame.model_bones.iter().enumerate() {
        bones.push(checked(*b, "model").map_err(|e| error(&format!("bone {i}: {}", e.message)))?);
    }
    Ok(body)
}

/// A rigid attachment sample, such as the end of a boot or a sword tip.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AttachmentSamplePoint {
    pub bone_index: usize,
    /// Position relative to this bone, before the bone's scale and rotation.
    pub local_point: Vec3,
}

/// First occurrence of the minimum signed distance across all point-plane pairs.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WorstClearanceEvent {
    pub frame_index: usize,
    pub point_index: usize,
    /// Index within this frame's plane slice. A support can have several planes.
    pub plane_index: usize,
    pub bone_index: usize,
    pub support_id: u64,
    pub support_kind: SupportKind,
    pub signed_clearance_m: f32,
}

/// Plane clearance of sampled geometry, independent of plant phase and slip.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct AttachmentClearanceReport {
    /// Number of point-plane pairs measured across all frames.
    pub evaluated_samples: usize,
    /// Negative means penetration. None means no pair was evaluated.
    pub min_signed_clearance_m: Option<f32>,
    pub penetration_count: usize,
    /// Present even when the minimum is positive. Equal values keep the
    /// first sample in frame, point, then support order. Ranking uses f64
    /// before rounding the reported distance to f32.
    pub worst: Option<WorstClearanceEvent>,
}

impl MotionAnalyzer {
    /// Measure each attached point against the planes supplied for its frame.
    /// Use one slice of planes per frame, including an empty slice where a
    /// support is absent. Planes are infinite. Supply only surfaces relevant
    /// to this attachment, e.g. the tread under this foot.
    ///
    /// This is an offline geometric query over body and model transforms.
    /// It does not use velocities, local bone poses or stance annotations.
    /// Sampling a deformed mesh requires providing its updated points in
    /// bone coordinates for each frame (call with one frame at a time).
    pub fn attachment_clearance(
        frames: &[MotionFrame],
        points: &[AttachmentSamplePoint],
        supports: &[&[SupportPlane]],
    ) -> Result<AttachmentClearanceReport, Error> {
        if frames.len() != supports.len() {
            return Err(anim_err(format!(
                "attachment_clearance: {} frames but {} support slices",
                frames.len(),
                supports.len()
            )));
        }
        let count = attachment_bone_count(frames, "attachment_clearance")?;
        for (i, p) in points.iter().enumerate() {
            if p.bone_index >= count {
                return Err(anim_err(format!(
                    "attachment_clearance point {i}: bone {} outside 0..{count}",
                    p.bone_index
                )));
            }
            if !vec3_in_range(p.local_point, -MAX_POSE_COORD, MAX_POSE_COORD) {
                return Err(anim_err(format!(
                    "attachment_clearance point {i}: local_point must be finite within ±{MAX_POSE_COORD}"
                )));
            }
        }
        let mut report = AttachmentClearanceReport::default();
        let mut minimum = f64::INFINITY;
        let mut kinds = BTreeMap::new();
        let mut bones = Vec::with_capacity(count);
        let mut planes = Vec::new();
        for (frame_index, (frame, &surfaces)) in frames.iter().zip(supports).enumerate() {
            let error =
                |why: &str| anim_err(format!("attachment_clearance frame {frame_index}: {why}"));
            let body = attachment_transforms(frame, count, &mut bones, &error)?;
            planes.clear();
            for (i, plane) in surfaces.iter().enumerate() {
                let invalid =
                    |why: &str| error(&format!("plane {i} (support {}): {why}", plane.support_id));
                if *kinds.entry(plane.support_id).or_insert(plane.support_kind)
                    != plane.support_kind
                {
                    return Err(invalid("support kind changed"));
                }
                if !vec3_in_range(plane.plane_point_local, -MAX_POSE_COORD, MAX_POSE_COORD) {
                    return Err(invalid("plane_point_local is not a finite in-range point"));
                }
                let n = plane.support_normal_local.as_dvec3();
                if !n.is_finite() || (n.length() - 1.).abs() > 1e-3 {
                    return Err(invalid("support_normal_local must be a finite unit vector"));
                }
                let trs = checked(plane.support_transform, "support_transform")
                    .map_err(|e| invalid(&e.message))?;
                // Project each plane once into the body's axes. This is the
                // same inverse-transpose normal as Plant::measure. Keep
                // distances in metres: dividing and multiplying a point by
                // the support scale can turn exact contact into penetration.
                // Multiply the plane equation by det(S) > 0. This is
                // (n / scale) * det(S) without any rounded reciprocals.
                // Normalize once at the end, after cancellation.
                let s = trs.scale.as_dvec3();
                let determinant = s.x * s.y * s.z;
                let normal = n * DVec3::new(s.y * s.z, s.x * s.z, s.x * s.y);
                let length = normal.length();
                let rotation = trs.rotation.as_dquat().normalize();
                let offset = body.translation.as_dvec3() - trs.translation.as_dvec3();
                let origin = plane.plane_point_local.as_dvec3().dot(n) * determinant;
                let height = (rotation.conjugate() * offset).dot(normal) - origin;
                let body_normal = if body.rotation == trs.rotation {
                    normal
                } else {
                    (body.rotation.as_dquat().normalize().conjugate() * rotation) * normal
                };
                planes.push((plane, height, body_normal, length));
            }
            if planes.is_empty() {
                continue;
            }
            let pairs = points
                .len()
                .checked_mul(planes.len())
                .and_then(|n| report.evaluated_samples.checked_add(n))
                .ok_or_else(|| error("sample count overflow"))?;
            report.evaluated_samples = pairs;
            for (point_index, p) in points.iter().enumerate() {
                let bone = bones[p.bone_index];
                let point = attachment_offset(bone, p.local_point);
                for (plane_index, &(plane, height, normal, length)) in planes.iter().enumerate() {
                    // Keep the small sole offset separate from both origins.
                    let distance =
                        (height + bone.translation.as_dvec3().dot(normal) + point.dot(normal))
                            / length;
                    let d = canon_f32(distance as f32);
                    if !d.is_finite() {
                        return Err(error(&format!("point {point_index}: non-finite clearance")));
                    }
                    report.penetration_count += usize::from(distance < 0.);
                    if distance < minimum {
                        minimum = distance;
                        report.min_signed_clearance_m = Some(d);
                        report.worst = Some(WorstClearanceEvent {
                            frame_index,
                            point_index,
                            plane_index,
                            bone_index: p.bone_index,
                            support_id: plane.support_id,
                            support_kind: plane.support_kind,
                            signed_clearance_m: d,
                        });
                    }
                }
            }
        }
        Ok(report)
    }
}
