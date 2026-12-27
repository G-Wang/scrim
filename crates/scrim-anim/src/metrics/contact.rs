//! Offline contact QA. The controller labels support changes and the point
//! touching the support. The analyzer measures the final, solved transforms.
use super::{
    MAX_POSE_COORD, MAX_POSE_SCALE, MIN_POSE_SCALE, MotionAnalyzer, MotionFrame, MotionSummary,
    Skeleton, Trs,
};
use crate::{
    anim_err,
    skeleton::{try_normalize_vec3, vec3_dot, vec3_len},
    types::canon_f32,
};
use scrim_core::Error;
use scrim_math::{glam::Vec3, spatial::is_normalized4};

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
    /// Stable identity of the surface for the length of a support run.
    pub support_id: u64,
    /// Label reported with the worst pair.
    pub support_kind: SupportKind,
    /// Support-local to world. Use identity for fixed world geometry.
    /// Distances are reported in support units, so provide a metric frame.
    pub support_transform: Trs,
    /// Surface normal in support space. Normalized during analysis.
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
    /// Maximum tangential displacement of the current sole point in one step.
    pub peak_tangential_slip_m: Option<f32>,
    /// Maximum tangential distance from the run's first contact. A heel
    /// to toe transfer can advance this footprint even with zero slip.
    pub peak_anchor_slip_m: Option<f32>,
    /// Absolute displacement along the support normal from the onset plane.
    pub peak_normal_separation_m: Option<f32>,
    pub worst_slip: Option<WorstContactEvent>,
    pub worst_separation: Option<WorstContactEvent>,
}

/// Both reports are computed independently from the same samples.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AnnotatedMotionSummary {
    /// The original [`MotionAnalyzer::analyze`] output, including its slide ratios.
    pub motion: MotionSummary,
    pub contacts: ContactSlipReport,
}

#[derive(Clone, Copy)]
struct Plant {
    body: Trs,
    bone: Trs,
    support: Trs,
    id: u64,
    anchor: Vec3,
    onset_normal: Vec3,
}

impl Plant {
    fn point(&self, p: Vec3) -> Vec3 {
        // Cancel the shared world origin before adding small bone offsets.
        // Adding a centimetre to a large f32 world position can erase it.
        let body = Trs {
            translation: self.body.translation - self.support.translation,
            ..self.body
        };
        let support = Trs {
            translation: Vec3::ZERO,
            ..self.support
        };
        support.inverse_transform_point(body.transform_point(self.bone.transform_point(p)))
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
        if !c.local_point.is_finite() {
            return Err(anim_err("local_point must be finite"));
        }
        // Rescale before squaring so a very large or small finite normal
        // still describes a valid direction.
        let raw = c.support_normal_local;
        let largest = scrim_math::dmath::max(
            raw.x.abs(),
            scrim_math::dmath::max(raw.y.abs(), raw.z.abs()),
        );
        if !raw.is_finite() || largest == 0. {
            return Err(anim_err("support_normal_local must be finite and nonzero"));
        }
        let n = try_normalize_vec3(Vec3::new(raw.x / largest, raw.y / largest, raw.z / largest))
            .ok_or_else(|| anim_err("support_normal_local must be finite and nonzero"))?;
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
            anchor: Vec3::ZERO,
            onset_normal: n,
        };
        let point = here.point(c.local_point);
        if !point.is_finite() {
            return Err(anim_err("contact in support space is not finite"));
        }
        let Some(prev) = last.filter(|p| p.id == c.support_id) else {
            here.anchor = point;
            return Ok(Some(here));
        };
        here.anchor = prev.anchor;
        here.onset_normal = prev.onset_normal;
        // Compare the *same physical point* on both frames. An ankle
        // rising about its toe is allowed to move without slipping.
        let tangent = |d: Vec3, n: Vec3| canon_f32(vec3_len(d - n * vec3_dot(d, n)));
        let slip = tangent(point - prev.point(c.local_point), n);
        // A changing surface normal can rotate the instantaneous tangent,
        // but the onset plane stays fixed for the entire run.
        let drift = tangent(point - prev.anchor, prev.onset_normal);
        let lift = canon_f32(vec3_dot(point - prev.anchor, prev.onset_normal).abs());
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
    /// An all-`None` stream calls the original analyzer unmodified. With
    /// annotations, bad indices, points, normals or transforms return `E-ANIM`.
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
        let mut report = ContactSlipReport::new(SlipSource::HeuristicFallback);
        if contacts.iter().any(Option::is_some) {
            let indices = feet.ok_or_else(|| {
                anim_err("analyze_with_contacts: annotations require left and right foot indices")
            })?;
            report.source = SlipSource::NoSamples;
            let mut prev = [None; 2];
            for (i, (frame, record)) in frames.iter().zip(contacts).enumerate() {
                let body =
                    checked(Trs::from_tr(frame.body_pos, frame.body_rot), "body").map_err(|e| {
                        anim_err(format!("analyze_with_contacts frame {i}: {}", e.message))
                    })?;
                let c = record.unwrap_or_default();
                for (slot, side, a) in [(0, FootSide::Left, c.left), (1, FootSide::Right, c.right)]
                {
                    let index = indices[slot];
                    let error = |why: &str| {
                        anim_err(format!(
                            "analyze_with_contacts frame {i} {side:?} bone {index}: {why}"
                        ))
                    };
                    let bone = frame
                        .model_bones
                        .get(index)
                        .filter(|_| skeleton.is_none_or(|s| index < s.bone_count()))
                        .ok_or_else(|| error("foot index out of bounds"))?;
                    let bone = checked(*bone, "foot").map_err(|e| error(&e.message))?;
                    prev[slot] = match a {
                        None => None,
                        Some(a) => report
                            .observe(i, side, a, body, bone, prev[slot])
                            .map_err(|e| error(&e.message))?,
                    };
                }
            }
        }
        Ok(AnnotatedMotionSummary {
            motion: Self::analyze(frames, feet, skeleton, bind_eps),
            contacts: report,
        })
    }
}
