//! Snapshot-persisted opaque [`AnimPoseStore`] and deterministic agent-first
//! [`MotionAnalyzer`] for foot slide, swing, lift, cadence, bone jerk, bind-pose
//! flashes, zig-zag jitter, and offline angular-motion telemetry.

mod angular;
pub use angular::{
    AngularMotionReport, AngularPeakEvent, BodyAngularSummary, BoneAngularPeakEvent,
    BoneAngularSummary,
};
mod contact;
pub use contact::{
    AnnotatedMotionSummary, AttachmentClearanceReport, AttachmentSamplePoint,
    AttachmentSampleSphere, ContactPhase, ContactSlipReport, FootContactAnnotation, FootSide,
    FrameFootContacts, SdfClearanceReport, SlipSource, SupportKind, SupportPlane,
    WorstClearanceEvent, WorstContactEvent, WorstSdfClearanceEvent,
};

use std::collections::BTreeMap;

use scrim_core::{Entity, Error};
use scrim_math::dmath;
use scrim_math::glam::{Quat, Vec3};
use scrim_math::spatial::quat_rotate_vec3;

use crate::clip::{
    put_f32, put_str, put_trs, put_vec3, take_bytes, take_f32, take_str, take_trs, take_u16,
    take_u32, take_vec3,
};
use crate::skeleton::{
    LocalPose, MAX_SKELETON_BONES, ModelPose, Skeleton, SkinPalette, Trs, vec3_len,
};
use crate::types::vec3_in_range;

/// Maximum animated entities stored in a single [`AnimPoseStore`] snapshot.
pub const MAX_POSE_ENTITIES: usize = 65_536;

/// Generous finite coordinate headroom (`m`) for composed model-space poses and world foot positions
/// stored in [`AnimPoseStore`] snapshots (larger than per-bone local [`MAX_ANIM_COORD`](crate::MAX_ANIM_COORD)).
pub const MAX_POSE_COORD: f32 = 1e9;

/// Minimum finite positive scale for composed model-space bone transforms in [`AnimPoseStore`].
pub const MIN_POSE_SCALE: f32 = 1e-6;

/// Maximum finite positive scale for composed model-space bone transforms in [`AnimPoseStore`].
pub const MAX_POSE_SCALE: f32 = 1e9;

const POSE_MAGIC: [u8; 4] = *b"SAMP";
const POSE_FORMAT_VERSION: u32 = 1;

/// Per-entity evaluated pose buffers and previous-frame motion history stored in [`AnimPoseStore`].
#[derive(Clone, Debug, PartialEq)]
pub struct EntityPoseState {
    /// Skeleton name used to evaluate these buffers.
    pub skeleton: String,
    /// Evaluated local-space bone transforms after blending, IK, look-at, and springs.
    pub local: LocalPose,
    /// Evaluated model-space (skeleton-space) bone transforms.
    pub model: ModelPose,
    /// Column-major 4×4 skinning palette (`model_mat[i] * inv_bind_mat[i]`).
    pub skin: SkinPalette,
    /// Number of prior frames recorded (`0`, `1`, or `2` capped) for 2-frame velocity/jerk calculation.
    pub frame_count: u8,
    /// Previous tick model-space bone positions (`m`).
    pub prev_model_positions: Vec<Vec3>,
    /// Previous tick model-space bone velocities (`m/s`).
    pub prev_model_velocities: Vec<Vec3>,
    /// Previous tick world-space left foot position (`m`).
    pub prev_left_foot_world: Option<Vec3>,
    /// Previous tick world-space right foot position (`m`).
    pub prev_right_foot_world: Option<Vec3>,
    /// Whether the left foot was lower on the previous tracked frame (for `FootPlant` hysteresis).
    pub prev_left_lower: Option<bool>,
}

/// Snapshot-persisted opaque `"anim::poses"` store holding evaluated poses & skin palettes
/// for every active [`AnimPlayer`](crate::AnimPlayer) entity.
///
/// Rendering extractors and gameplay systems can read [`AnimPoseStore::model_pose`] and
/// [`AnimPoseStore::skin_palette`] deterministically without re-running animation evaluation.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct AnimPoseStore {
    entries: BTreeMap<Entity, EntityPoseState>,
}

impl AnimPoseStore {
    /// Creates an empty [`AnimPoseStore`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Number of stored entity pose records.
    #[inline]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` if no entity poses are stored.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Looks up the full pose state for `entity`.
    #[inline]
    pub fn get(&self, entity: Entity) -> Option<&EntityPoseState> {
        self.entries.get(&entity)
    }

    /// Looks up the evaluated [`LocalPose`] for `entity`.
    #[inline]
    pub fn local_pose(&self, entity: Entity) -> Option<&LocalPose> {
        self.entries.get(&entity).map(|e| &e.local)
    }

    /// Looks up the evaluated [`ModelPose`] for `entity`.
    #[inline]
    pub fn model_pose(&self, entity: Entity) -> Option<&ModelPose> {
        self.entries.get(&entity).map(|e| &e.model)
    }

    /// Looks up the evaluated [`SkinPalette`] (`[f32; 16]` per bone) for `entity`.
    #[inline]
    pub fn skin_palette(&self, entity: Entity) -> Option<&SkinPalette> {
        self.entries.get(&entity).map(|e| &e.skin)
    }

    /// Looks up one bone's model-space [`Trs`] for `entity`.
    #[inline]
    pub fn bone_model_trs(&self, entity: Entity, bone_index: usize) -> Option<Trs> {
        self.entries
            .get(&entity)
            .and_then(|e| e.model.bones.get(bone_index).copied())
    }

    /// Inserts or replaces an entity's evaluated pose state.
    pub(crate) fn insert(&mut self, entity: Entity, state: EntityPoseState) {
        self.entries.insert(entity, state);
    }

    /// Retains only entries matching `keep`.
    pub(crate) fn retain<F: FnMut(&Entity, &mut EntityPoseState) -> bool>(&mut self, keep: F) {
        self.entries.retain(keep);
    }

    /// Encodes all pose states into canonical little-endian bytes for `Sim::snapshot()` / `Sim::hash()`.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(64 + self.entries.len() * 256);
        out.extend_from_slice(&POSE_MAGIC);
        out.extend_from_slice(&POSE_FORMAT_VERSION.to_le_bytes());
        out.extend_from_slice(&(self.entries.len() as u32).to_le_bytes());

        for (ent, st) in &self.entries {
            out.extend_from_slice(&ent.index.to_le_bytes());
            out.extend_from_slice(&ent.generation.to_le_bytes());
            put_str(&mut out, &st.skeleton);
            let n = st.local.bones.len() as u16;
            out.extend_from_slice(&n.to_le_bytes());
            for &t in &st.local.bones {
                put_trs(&mut out, t);
            }
            for &t in &st.model.bones {
                put_trs(&mut out, t);
            }
            for mat in &st.skin.matrices {
                for &x in mat {
                    put_f32(&mut out, x);
                }
            }
            out.push(st.frame_count);
            out.extend_from_slice(&(st.prev_model_positions.len() as u16).to_le_bytes());
            for &p in &st.prev_model_positions {
                put_vec3(&mut out, p);
            }
            out.extend_from_slice(&(st.prev_model_velocities.len() as u16).to_le_bytes());
            for &v in &st.prev_model_velocities {
                put_vec3(&mut out, v);
            }
            put_opt_vec3(&mut out, st.prev_left_foot_world);
            put_opt_vec3(&mut out, st.prev_right_foot_world);
            out.push(match st.prev_left_lower {
                None => 0,
                Some(false) => 1,
                Some(true) => 2,
            });
        }
        out
    }

    /// Decodes an [`AnimPoseStore`] strictly from canonical bytes (DoS-safe, rejecting malformed
    /// or truncated payloads with `E-SNAPSHOT` BEFORE allocating).
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, Error> {
        let mut cur = bytes;
        let magic = take_bytes(&mut cur, 4)?;
        if magic != POSE_MAGIC {
            return Err(Error::snapshot(format!(
                "AnimPoseStore snapshot bad magic {magic:?}"
            )));
        }
        let fmt_ver = take_u32(&mut cur)?;
        if fmt_ver != POSE_FORMAT_VERSION {
            return Err(Error::snapshot(format!(
                "AnimPoseStore snapshot unsupported format version {fmt_ver}"
            )));
        }
        let count = take_u32(&mut cur)? as usize;
        if count > MAX_POSE_ENTITIES {
            return Err(Error::snapshot(format!(
                "AnimPoseStore snapshot entity count {count} exceeds {MAX_POSE_ENTITIES}"
            )));
        }
        // Minimum per-entity size (n >= 1):
        // 8 (entity) + 3 (skel str) + 2 (n) + 144 (1 bone local+model+skin) + 1 (frame) + 4 (prev lens) + 3 (opts) = 165 bytes.
        if cur.len() < count.saturating_mul(165) {
            return Err(Error::snapshot("AnimPoseStore snapshot truncated"));
        }

        let mut entries = BTreeMap::new();
        for _ in 0..count {
            let index = take_u32(&mut cur)?;
            let generation = take_u32(&mut cur)?;
            let ent = Entity { index, generation };
            let skeleton = take_str(&mut cur)?;
            let n = take_u16(&mut cur)? as usize;
            if n == 0 || n > MAX_SKELETON_BONES {
                return Err(Error::snapshot(format!(
                    "AnimPoseStore snapshot entity {}:{} bone count {n} out of range",
                    ent.index, ent.generation
                )));
            }
            // Pre-validate local(40) + model(40) + skin(64) = 144 bytes per bone before allocating.
            if cur.len() < n.saturating_mul(144) {
                return Err(Error::snapshot(
                    "AnimPoseStore snapshot truncated inside bone buffers",
                ));
            }
            let mut local_bones = Vec::with_capacity(n);
            for bi in 0..n {
                let t = take_trs(&mut cur)?
                    .validated_with_bounds(
                        MAX_POSE_COORD,
                        MIN_POSE_SCALE,
                        MAX_POSE_SCALE,
                        &format!("AnimPoseStore local[{bi}]"),
                    )
                    .map_err(|e| Error::snapshot(e.message))?;
                local_bones.push(t);
            }
            let mut model_bones = Vec::with_capacity(n);
            for bi in 0..n {
                let t = take_trs(&mut cur)?
                    .validated_with_bounds(
                        MAX_POSE_COORD,
                        MIN_POSE_SCALE,
                        MAX_POSE_SCALE,
                        &format!("AnimPoseStore model[{bi}]"),
                    )
                    .map_err(|e| Error::snapshot(e.message))?;
                model_bones.push(t);
            }
            let mut matrices = Vec::with_capacity(n);
            for _ in 0..n {
                let mut m = [0.0_f32; 16];
                for slot in &mut m {
                    let v = take_f32(&mut cur)?;
                    if !v.is_finite() {
                        return Err(Error::snapshot(
                            "AnimPoseStore snapshot contains non-finite skin matrix",
                        ));
                    }
                    *slot = v;
                }
                matrices.push(m);
            }

            let frame_count = take_bytes(&mut cur, 1)?[0];
            if frame_count > 2 {
                return Err(Error::snapshot(format!(
                    "AnimPoseStore snapshot invalid frame_count {frame_count}"
                )));
            }
            let prev_pos_len = take_u16(&mut cur)? as usize;
            if (prev_pos_len != 0 && prev_pos_len != n)
                || (frame_count >= 1 && prev_pos_len != n)
                || cur.len() < prev_pos_len.saturating_mul(12)
            {
                return Err(Error::snapshot(
                    "AnimPoseStore snapshot invalid prev_model_positions",
                ));
            }
            let mut prev_model_positions = Vec::with_capacity(prev_pos_len);
            for _ in 0..prev_pos_len {
                let v = take_vec3(&mut cur)?;
                if !vec3_in_range(v, -MAX_POSE_COORD, MAX_POSE_COORD) {
                    return Err(Error::snapshot(
                        "AnimPoseStore snapshot out-of-range prev_model_position",
                    ));
                }
                prev_model_positions.push(v);
            }

            let prev_vel_len = take_u16(&mut cur)? as usize;
            if (prev_vel_len != 0 && prev_vel_len != n)
                || (frame_count >= 2 && prev_vel_len != n)
                || cur.len() < prev_vel_len.saturating_mul(12)
            {
                return Err(Error::snapshot(
                    "AnimPoseStore snapshot invalid prev_model_velocities",
                ));
            }
            let mut prev_model_velocities = Vec::with_capacity(prev_vel_len);
            for _ in 0..prev_vel_len {
                let v = take_vec3(&mut cur)?;
                if !vec3_in_range(v, -MAX_POSE_COORD, MAX_POSE_COORD) {
                    return Err(Error::snapshot(
                        "AnimPoseStore snapshot non-finite or out-of-range prev_model_velocity",
                    ));
                }
                prev_model_velocities.push(v);
            }

            let prev_left_foot_world = take_opt_vec3(&mut cur)?;
            let prev_right_foot_world = take_opt_vec3(&mut cur)?;
            let prev_left_lower = match take_bytes(&mut cur, 1)?[0] {
                0 => None,
                1 => Some(false),
                2 => Some(true),
                other => {
                    return Err(Error::snapshot(format!(
                        "AnimPoseStore snapshot invalid prev_left_lower tag {other}"
                    )));
                }
            };

            if entries.contains_key(&ent) {
                return Err(Error::snapshot(format!(
                    "AnimPoseStore snapshot duplicate entity {}:{}",
                    ent.index, ent.generation
                )));
            }
            entries.insert(
                ent,
                EntityPoseState {
                    skeleton,
                    local: LocalPose { bones: local_bones },
                    model: ModelPose { bones: model_bones },
                    skin: SkinPalette { matrices },
                    frame_count,
                    prev_model_positions,
                    prev_model_velocities,
                    prev_left_foot_world,
                    prev_right_foot_world,
                    prev_left_lower,
                },
            );
        }

        if !cur.is_empty() {
            return Err(Error::snapshot(format!(
                "AnimPoseStore snapshot has {} trailing unread bytes",
                cur.len()
            )));
        }

        Ok(Self { entries })
    }
}

fn put_opt_vec3(out: &mut Vec<u8>, v: Option<Vec3>) {
    match v {
        None => out.push(0),
        Some(p) => {
            out.push(1);
            put_vec3(out, p);
        }
    }
}

fn take_opt_vec3(cur: &mut &[u8]) -> Result<Option<Vec3>, Error> {
    match take_bytes(cur, 1)?[0] {
        0 => Ok(None),
        1 => {
            let v = take_vec3(cur)?;
            if !vec3_in_range(v, -MAX_POSE_COORD, MAX_POSE_COORD) {
                return Err(Error::snapshot(
                    "AnimPoseStore snapshot out-of-range foot world position",
                ));
            }
            Ok(Some(v))
        }
        other => Err(Error::snapshot(format!(
            "AnimPoseStore snapshot invalid Option<Vec3> tag {other}"
        ))),
    }
}

/// One sampled frame fed into [`MotionAnalyzer::analyze`] for offline/scenario motion QA.
#[derive(Clone, Debug)]
pub struct MotionFrame {
    /// Fixed step duration (`s`) separating the previous frame from this frame.
    pub dt: f32,
    /// World-space actor translation (`m`).
    pub body_pos: Vec3,
    /// World-space actor unit rotation.
    pub body_rot: Quat,
    /// Model-space bone transforms (`model.bones`).
    pub model_bones: Vec<Trs>,
    /// Optional local-space bone transforms for bind-pose flash checks.
    pub local_bones: Option<Vec<Trs>>,
}

/// Quantitative locomotion & quality report computed by [`MotionAnalyzer::analyze`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct MotionSummary {
    /// Total frames analyzed.
    pub frames: usize,
    /// Mean horizontal world body speed (`m/s`).
    pub body_speed: f32,
    /// Peak local fore-aft/lateral foot swing range (`m`; `~0` flags gliding statue legs).
    pub foot_swing: f32,
    /// Peak world vertical foot lift range (`m`).
    pub foot_lift: f32,
    /// Overall slower-foot horizontal displacement divided by body horizontal displacement (falls back to raw slower-foot displacement in `m` when body horizontal displacement `<= 1e-5 m`).
    pub slide_ratio: f32,
    /// Planted-frame slower-foot slide ratio (frames within `4 cm` of 15th-percentile foot clearance; falls back to raw planted-foot displacement in `m` when planted body displacement `<= 1e-5 m`).
    pub planted_slide_ratio: f32,
    /// Estimated footfalls per second (`Hz`, `2 cm` lower-foot alternation hysteresis).
    pub cadence_hz: f32,
    /// Worst one-frame relative bone velocity discontinuity (`m/s`).
    pub peak_bone_jerk: f32,
    /// Count of frames where all local bones sat within `bind_eps` of the skeleton's rest bind pose.
    pub bind_pose_frames: usize,
    /// Worst per-channel double-reversal zig-zag vibration count inside any `0.5 s` sliding window.
    pub max_zigzag_jitter: u32,
}

/// Clean-room deterministic motion-quality analyzer over sampled [`MotionFrame`] streams.
pub struct MotionAnalyzer;

impl MotionAnalyzer {
    /// Computes locomotion swing/lift/slide/cadence, bone jerk, bind-pose flashes, and
    /// zig-zag jitter over `frames`.
    pub fn analyze(
        frames: &[MotionFrame],
        feet: Option<[usize; 2]>,
        skeleton: Option<&Skeleton>,
        bind_eps: f32,
    ) -> MotionSummary {
        let mut summary = MotionSummary {
            frames: frames.len(),
            ..MotionSummary::default()
        };
        if frames.is_empty() {
            return summary;
        }

        // 1. Bind-pose flash count.
        if let Some(skel) = skeleton {
            for f in frames {
                if let Some(ref lb) = f.local_bones
                    && lb.len() == skel.bone_count()
                {
                    let lp = LocalPose { bones: lb.clone() };
                    if skel.max_deviation_from_bind(&lp) <= bind_eps {
                        summary.bind_pose_frames += 1;
                    }
                }
            }
        }

        if frames.len() < 2 {
            return summary;
        }

        let bone_count = frames[0].model_bones.len();

        // 2. Bone jerk (worst one-frame relative velocity discontinuity in m/s).
        if frames.len() >= 3 && bone_count > 0 {
            for w in frames.windows(3) {
                let dt1 = w[1].dt;
                let dt2 = w[2].dt;
                if dt1 <= 1e-6
                    || dt2 <= 1e-6
                    || w[0].model_bones.len() != bone_count
                    || w[1].model_bones.len() != bone_count
                    || w[2].model_bones.len() != bone_count
                {
                    continue;
                }
                for bi in 0..bone_count {
                    let v1 =
                        (w[1].model_bones[bi].translation - w[0].model_bones[bi].translation) / dt1;
                    let v2 =
                        (w[2].model_bones[bi].translation - w[1].model_bones[bi].translation) / dt2;
                    summary.peak_bone_jerk = dmath::max(summary.peak_bone_jerk, vec3_len(v2 - v1));
                }
            }
        }

        // 3. Sliding 0.5s zig-zag jitter across model-space bone XYZ channels.
        if frames.len() >= 4 && bone_count > 0 {
            let mut times = Vec::with_capacity(frames.len());
            let mut acc_t = 0.0_f32;
            times.push(0.0);
            for f in &frames[1..] {
                acc_t += dmath::max(f.dt, 0.0);
                times.push(acc_t);
            }
            for bi in 0..bone_count {
                for axis in 0..3 {
                    let mut zig_times: Vec<f32> = Vec::new();
                    let mut prev_sign = 0i8;
                    let mut prev_flipped = false;
                    for i in 1..frames.len() {
                        if frames[i].model_bones.len() != bone_count
                            || frames[i - 1].model_bones.len() != bone_count
                        {
                            continue;
                        }
                        let a = axis_of(frames[i - 1].model_bones[bi].translation, axis);
                        let b = axis_of(frames[i].model_bones[bi].translation, axis);
                        let delta = b - a;
                        if delta.abs() <= 1e-4 {
                            continue;
                        }
                        let sign = if delta > 0.0 { 1i8 } else { -1i8 };
                        if prev_sign != 0 && sign != prev_sign {
                            if prev_flipped {
                                zig_times.push(times[i]);
                            }
                            prev_flipped = true;
                        } else {
                            prev_flipped = false;
                        }
                        prev_sign = sign;
                    }
                    // Sliding 0.5s window peak.
                    let mut left = 0usize;
                    for right in 0..zig_times.len() {
                        while zig_times[right] - zig_times[left] > 0.5 {
                            left += 1;
                        }
                        let count = (right - left + 1) as u32;
                        if count > summary.max_zigzag_jitter {
                            summary.max_zigzag_jitter = count;
                        }
                    }
                }
            }
        }

        // 4. Locomotion foot metrics (swing, lift, slide, planted slide, cadence).
        if let Some([fl, fr]) = feet
            && frames.len() >= 4
            && frames
                .iter()
                .all(|f| fl < f.model_bones.len() && fr < f.model_bones.len())
        {
            let world_bone = |f: &MotionFrame, idx: usize| -> Vec3 {
                f.body_pos + quat_rotate_vec3(f.body_rot, f.model_bones[idx].translation)
            };

            let mut duration = 0.0_f32;
            for f in &frames[1..] {
                duration += dmath::max(f.dt, 0.0);
            }

            let mut swing = 0.0_f32;
            let mut lift = 0.0_f32;
            for &fi in &[fl, fr] {
                let (mut min_x, mut max_x) = (f32::INFINITY, f32::NEG_INFINITY);
                let (mut min_z, mut max_z) = (f32::INFINITY, f32::NEG_INFINITY);
                let (mut min_y, mut max_y) = (f32::INFINITY, f32::NEG_INFINITY);
                for f in frames {
                    let loc = f.model_bones[fi].translation;
                    min_x = dmath::min(min_x, loc.x);
                    max_x = dmath::max(max_x, loc.x);
                    min_z = dmath::min(min_z, loc.z);
                    max_z = dmath::max(max_z, loc.z);
                    let wy = world_bone(f, fi).y;
                    min_y = dmath::min(min_y, wy);
                    max_y = dmath::max(max_y, wy);
                }
                swing = dmath::max(swing, dmath::max(max_x - min_x, max_z - min_z));
                lift = dmath::max(lift, max_y - min_y);
            }
            summary.foot_swing = swing;
            summary.foot_lift = lift;

            let mut clearances: Vec<f32> = frames
                .iter()
                .map(|f| dmath::min(world_bone(f, fl).y, world_bone(f, fr).y))
                .collect();
            clearances.sort_by(f32::total_cmp);
            let p15_idx = ((clearances.len() as f32) * 0.15) as usize;
            let floor_y = clearances[p15_idx.min(clearances.len() - 1)];

            let mut total_slide = 0.0_f32;
            let mut total_body = 0.0_f32;
            let mut planted_slide = 0.0_f32;
            let mut planted_body = 0.0_f32;
            let mut left_lower = world_bone(&frames[0], fl).y <= world_bone(&frames[0], fr).y;
            let mut plants = 0u32;

            for w in frames.windows(2) {
                let a = &w[0];
                let b = &w[1];
                let lf_a = world_bone(a, fl);
                let lf_b = world_bone(b, fl);
                let rf_a = world_bone(a, fr);
                let rf_b = world_bone(b, fr);

                let dl = horiz_len(lf_b - lf_a);
                let dr = horiz_len(rf_b - rf_a);
                let slowest = dmath::min(dl, dr);
                let step = horiz_len(b.body_pos - a.body_pos);

                total_slide += slowest;
                total_body += step;
                if dmath::min(lf_b.y, rf_b.y) <= floor_y + 0.04 {
                    planted_slide += slowest;
                    planted_body += step;
                }

                let dy = lf_b.y - rf_b.y;
                if (left_lower && dy > 0.02) || (!left_lower && dy < -0.02) {
                    left_lower = !left_lower;
                    plants += 1;
                }
            }

            if duration > 1e-6 {
                summary.body_speed = total_body / duration;
                summary.cadence_hz = (plants as f32) / duration;
            }
            if total_body > 1e-5 {
                summary.slide_ratio = total_slide / total_body;
            } else if total_slide > 1e-5 {
                summary.slide_ratio = total_slide;
            }
            if planted_body > 1e-5 {
                summary.planted_slide_ratio = planted_slide / planted_body;
            } else if planted_slide > 1e-5 {
                summary.planted_slide_ratio = planted_slide;
            }
        }

        summary
    }
}

#[inline]
pub(crate) fn horiz_len(v: Vec3) -> f32 {
    (v.x * v.x + v.z * v.z).sqrt()
}

#[inline]
fn axis_of(v: Vec3, axis: usize) -> f32 {
    match axis {
        0 => v.x,
        1 => v.y,
        _ => v.z,
    }
}
