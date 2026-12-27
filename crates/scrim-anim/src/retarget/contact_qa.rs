//! Quarter-frame contact subsampling QA, clip-stitching boundary continuity QA,
//! and strict chain-bone validation (`scrim-anim::retarget::contact_qa`).
//!
//! Catches mid-frame contact clipping/floating that integer-frame sampling misses,
//! verifies seamless `|dot4| >= 0.999999` clip boundary transitions, and enforces
//! fail-loud missing-bone errors on imported rigs (`E-ANIM`).

use std::collections::{BTreeMap, BTreeSet};

use scrim_core::Error;
use scrim_math::dmath::{self, max_f64, min_f64};
use scrim_math::sdf::{SdfNode, closest_points_segment_segment_f64};
use scrim_math::spatial::{angle_between, dot4};

use crate::anim_err;
use crate::clip::AnimClip;
use crate::retarget::contact::{ContactPadSpec, MAX_CONTACT_PADS};
use crate::retarget::fit::{BoneCapsuleSpec, MAX_CAPSULE_SPECS, MAX_SELF_COLLISION_PAIRS};
use crate::skeleton::{ModelPose, Skeleton};
use crate::types::{MAX_ANIM_COORD, canon_f32, vec3_in_range};

/// Quarter-frame sampling offsets evaluated per animation frame (`0.0, 0.25, 0.5, 0.75`).
pub const QUARTER_FRAME_OFFSETS: [f32; 4] = [0.0, 0.25, 0.5, 0.75];

/// Default minimum `|dot4(q_a, q_b)|` across a stitched clip boundary (`~0.08°`).
pub const DEFAULT_STITCH_DOT_TOL: f32 = 0.999_999;

/// Maximum integer frame count sampled by [`sample_quarter_frame_contacts`].
pub const MAX_QA_FRAMES: usize = 4_096;

/// Resolves an ordered list of required bone names on `skeleton`, failing loudly with
/// `E-ANIM` listing every missing bone name rather than silently skipping absent joints.
pub fn require_chain_bones(skeleton: &Skeleton, bone_names: &[&str]) -> Result<Vec<u16>, Error> {
    if bone_names.is_empty() {
        return Err(anim_err(
            "require_chain_bones: bone_names must contain at least one bone name",
        ));
    }
    let mut missing = Vec::new();
    let mut seen = BTreeSet::new();
    let mut resolved = Vec::with_capacity(bone_names.len());
    for &name in bone_names {
        if !seen.insert(name) {
            return Err(anim_err(format!(
                "require_chain_bones: duplicate bone name `{name}`"
            )));
        }
        match skeleton.bone_index(name) {
            Some(idx) => resolved.push(idx as u16),
            None => missing.push(name),
        }
    }
    if !missing.is_empty() {
        return Err(anim_err(format!(
            "require_chain_bones: skeleton `{}` is missing required bones: {}",
            skeleton.name(),
            missing.join(", ")
        )));
    }
    Ok(resolved)
}

/// Per-subframe contact metrics captured by [`sample_quarter_frame_contacts`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QuarterFrameSample {
    /// Integer frame index (`0..frame_count`).
    pub frame_index: usize,
    /// Quarter-frame slot (`0..4` for `{0.0, 0.25, 0.5, 0.75}`, or `4` for exact end sample).
    pub quarter_slot: u8,
    /// Exact clip sample time (`s`).
    pub time_s: f32,
    /// Number of enabled pads within `signed_distance <= engage_sd_tol`.
    pub engaged_pad_count: usize,
    /// Worst air gap `max(0, sd)` across enabled seating pads (`m`).
    pub max_gap: f32,
    /// Worst indentation `max(0, -sd)` across enabled pads (`m`).
    pub max_penetration: f32,
    /// Worst `|sd - target_depth|` across enabled seating pads (`seat_weight > 0`, `m`).
    pub max_seat_error: f32,
    /// Worst guard violation `max(0, target_depth - sd)` across enabled guards (`seat_weight == 0`, `m`).
    pub max_guard_penetration: f32,
    /// Worst pairwise bone-capsule self-collision penetration (`m`).
    pub max_self_penetration: f32,
}

/// Aggregate quarter-frame contact QA summary across an entire [`AnimClip`].
#[derive(Clone, Debug, PartialEq)]
pub struct QuarterFrameContactReport {
    /// Total subframes evaluated.
    pub sample_count: usize,
    /// Worst seating pad air gap across all subframes (`m`).
    pub worst_gap: f32,
    /// Worst pad penetration across all subframes (`m`).
    pub worst_penetration: f32,
    /// Worst seating error `|sd - target_depth|` across all subframes (`m`).
    pub worst_seat_error: f32,
    /// Worst non-pad guard penetration across all subframes (`m`).
    pub worst_guard_penetration: f32,
    /// Worst pairwise bone-capsule self-penetration across all subframes (`m`).
    pub worst_self_penetration: f32,
    /// Index into `samples` where `worst_seat_error` occurred.
    pub worst_seat_sample_index: usize,
    /// Index into `samples` where `worst_self_penetration` occurred.
    pub worst_self_sample_index: usize,
    /// Ordered per-subframe diagnostics.
    pub samples: Vec<QuarterFrameSample>,
}

/// Evaluates contact pad distances and pairwise bone-capsule self-collisions at every
/// quarter-frame `(f + q) / frame_rate_hz` (`q ∈ {0.0, 0.25, 0.5, 0.75}`) plus the exact
/// end timestamp `clip.duration()`, catching mid-frame clipping or floating hidden between
/// integer frames.
#[allow(clippy::too_many_arguments)]
pub fn sample_quarter_frame_contacts(
    skeleton: &Skeleton,
    clip: &AnimClip,
    frame_rate_hz: f32,
    pads: &[ContactPadSpec],
    capsules: &[BoneCapsuleSpec],
    self_collision_pairs: &[(u16, u16)],
    target_sdf: &SdfNode,
    engage_sd_tol: f32,
) -> Result<QuarterFrameContactReport, Error> {
    let bone_count = skeleton.bone_count();
    if !frame_rate_hz.is_finite() || frame_rate_hz <= 0.0 || frame_rate_hz > 1000.0 {
        return Err(anim_err(format!(
            "sample_quarter_frame_contacts: frame_rate_hz={frame_rate_hz} must be finite and in (0.0, 1000.0]"
        )));
    }
    if !engage_sd_tol.is_finite() || engage_sd_tol < 0.0 {
        return Err(anim_err(format!(
            "sample_quarter_frame_contacts: engage_sd_tol={engage_sd_tol} must be finite and >= 0.0"
        )));
    }
    if pads.len() > MAX_CONTACT_PADS {
        return Err(anim_err(format!(
            "sample_quarter_frame_contacts: {} pads exceeds MAX_CONTACT_PADS ({MAX_CONTACT_PADS})",
            pads.len()
        )));
    }
    for (idx, pad) in pads.iter().enumerate() {
        if (pad.bone_idx as usize) >= bone_count {
            return Err(anim_err(format!(
                "sample_quarter_frame_contacts: pads[{idx}].bone_idx={} out of bounds ({bone_count})",
                pad.bone_idx
            )));
        }
        if !vec3_in_range(pad.local_point, -MAX_ANIM_COORD, MAX_ANIM_COORD)
            || !pad.target_depth.is_finite()
            || pad.target_depth.abs() > MAX_ANIM_COORD
            || !pad.seat_weight.is_finite()
            || pad.seat_weight < 0.0
        {
            return Err(anim_err(format!(
                "sample_quarter_frame_contacts: pads[{idx}] has non-finite, out-of-range, or negative parameters"
            )));
        }
    }

    if capsules.len() > MAX_CAPSULE_SPECS {
        return Err(anim_err(format!(
            "sample_quarter_frame_contacts: {} capsules exceeds MAX_CAPSULE_SPECS ({MAX_CAPSULE_SPECS})",
            capsules.len()
        )));
    }
    let mut capsule_map = BTreeMap::new();
    for (idx, cap) in capsules.iter().enumerate() {
        if (cap.bone_idx as usize) >= bone_count {
            return Err(anim_err(format!(
                "sample_quarter_frame_contacts: capsules[{idx}].bone_idx={} out of bounds ({bone_count})",
                cap.bone_idx
            )));
        }
        if !vec3_in_range(cap.local_a, -MAX_ANIM_COORD, MAX_ANIM_COORD)
            || !vec3_in_range(cap.local_b, -MAX_ANIM_COORD, MAX_ANIM_COORD)
            || !cap.radius.is_finite()
            || cap.radius <= 0.0
            || cap.radius > MAX_ANIM_COORD
        {
            return Err(anim_err(format!(
                "sample_quarter_frame_contacts: capsules[{idx}] has invalid endpoints or radius"
            )));
        }
        if capsule_map.insert(cap.bone_idx, idx).is_some() {
            return Err(anim_err(format!(
                "sample_quarter_frame_contacts: duplicate capsule for bone_idx={}",
                cap.bone_idx
            )));
        }
    }
    if self_collision_pairs.len() > MAX_SELF_COLLISION_PAIRS {
        return Err(anim_err(format!(
            "sample_quarter_frame_contacts: {} self_collision_pairs exceeds MAX_SELF_COLLISION_PAIRS ({MAX_SELF_COLLISION_PAIRS})",
            self_collision_pairs.len()
        )));
    }
    let mut prev_pair: Option<(u16, u16)> = None;
    for &(a, b) in self_collision_pairs {
        if a >= b {
            return Err(anim_err(format!(
                "sample_quarter_frame_contacts: pair ({a}, {b}) must satisfy a < b"
            )));
        }
        if let Some(prev) = prev_pair
            && (a, b) <= prev
        {
            return Err(anim_err(
                "sample_quarter_frame_contacts: self_collision_pairs must be strictly sorted and unique",
            ));
        }
        if !capsule_map.contains_key(&a) || !capsule_map.contains_key(&b) {
            return Err(anim_err(format!(
                "sample_quarter_frame_contacts: pair ({a}, {b}) references a bone without a capsule"
            )));
        }
        prev_pair = Some((a, b));
    }

    let validated_sdf = target_sdf
        .prepare()
        .map_err(|e| anim_err(format!("sample_quarter_frame_contacts: {e}")))?;

    let duration = f64::from(clip.duration());
    let hz = f64::from(frame_rate_hz);
    let raw_frames = (duration * hz).ceil();
    if !raw_frames.is_finite() || raw_frames > (MAX_QA_FRAMES as f64) {
        return Err(anim_err(format!(
            "sample_quarter_frame_contacts: frame count ({raw_frames}) exceeds MAX_QA_FRAMES ({MAX_QA_FRAMES})"
        )));
    }
    let frame_count = (raw_frames as usize).max(1);

    let mut local = skeleton.bind_local_pose();
    let mut model = ModelPose::default();
    let mut samples = Vec::with_capacity(frame_count * 4 + 1);

    let mut worst_gap = 0.0_f64;
    let mut worst_pen = 0.0_f64;
    let mut worst_seat = 0.0_f64;
    let mut worst_guard = 0.0_f64;
    let mut worst_self = 0.0_f64;
    let mut worst_seat_idx = 0usize;
    let mut worst_self_idx = 0usize;

    let mut eval_at = |frame_index: usize, quarter_slot: u8, t_s: f64| -> Result<(), Error> {
        let t_f32 = canon_f32(min_f64(t_s, duration) as f32);
        clip.sample_into(skeleton, t_f32, false, &mut local);
        skeleton.eval_model_pose(&local, &mut model);

        let mut engaged = 0usize;
        let mut s_gap = 0.0_f64;
        let mut s_pen = 0.0_f64;
        let mut s_seat = 0.0_f64;
        let mut s_guard = 0.0_f64;

        for pad in pads {
            if !pad.contact_enabled {
                continue;
            }
            let p_w = model.bones[pad.bone_idx as usize].transform_point(pad.local_point);
            let q = validated_sdf
                .query([f64::from(p_w.x), f64::from(p_w.y), f64::from(p_w.z)])
                .map_err(|e| anim_err(format!("sample_quarter_frame_contacts: {e}")))?;
            let sd = q.signed_distance;
            if sd <= f64::from(engage_sd_tol) {
                engaged += 1;
            }
            s_pen = max_f64(s_pen, max_f64(0.0, -sd));
            let err = sd - f64::from(pad.target_depth);
            if pad.seat_weight > 0.0 {
                s_gap = max_f64(s_gap, max_f64(0.0, sd));
                s_seat = max_f64(s_seat, err.abs());
            } else {
                s_guard = max_f64(s_guard, max_f64(0.0, -err));
            }
        }

        let mut s_self = 0.0_f64;
        for &(ba, bb) in self_collision_pairs {
            let cap_a = &capsules[capsule_map[&ba]];
            let cap_b = &capsules[capsule_map[&bb]];
            let trs_a = model.bones[ba as usize];
            let trs_b = model.bones[bb as usize];
            let a0 = trs_a.transform_point(cap_a.local_a);
            let a1 = trs_a.transform_point(cap_a.local_b);
            let b0 = trs_b.transform_point(cap_b.local_a);
            let b1 = trs_b.transform_point(cap_b.local_b);
            let sa = dmath::max(trs_a.scale.x, dmath::max(trs_a.scale.y, trs_a.scale.z));
            let sb = dmath::max(trs_b.scale.x, dmath::max(trs_b.scale.y, trs_b.scale.z));
            let ra = f64::from(cap_a.radius) * f64::from(sa);
            let rb = f64::from(cap_b.radius) * f64::from(sb);
            let cp = closest_points_segment_segment_f64(
                [f64::from(a0.x), f64::from(a0.y), f64::from(a0.z)],
                [f64::from(a1.x), f64::from(a1.y), f64::from(a1.z)],
                [f64::from(b0.x), f64::from(b0.y), f64::from(b0.z)],
                [f64::from(b1.x), f64::from(b1.y), f64::from(b1.z)],
            )
            .map_err(|e| anim_err(format!("sample_quarter_frame_contacts: {e}")))?;
            let pen = (ra + rb) - cp.dist;
            if pen > s_self {
                s_self = pen;
            }
        }

        let idx = samples.len();
        if s_gap > worst_gap {
            worst_gap = s_gap;
        }
        if s_pen > worst_pen {
            worst_pen = s_pen;
        }
        if s_seat > worst_seat {
            worst_seat = s_seat;
            worst_seat_idx = idx;
        }
        if s_guard > worst_guard {
            worst_guard = s_guard;
        }
        if s_self > worst_self {
            worst_self = s_self;
            worst_self_idx = idx;
        }

        samples.push(QuarterFrameSample {
            frame_index,
            quarter_slot,
            time_s: t_f32,
            engaged_pad_count: engaged,
            max_gap: canon_f32(s_gap as f32),
            max_penetration: canon_f32(s_pen as f32),
            max_seat_error: canon_f32(s_seat as f32),
            max_guard_penetration: canon_f32(s_guard as f32),
            max_self_penetration: canon_f32(s_self as f32),
        });
        Ok(())
    };

    let mut last_t = -1.0_f64;
    for f in 0..frame_count {
        for (q_idx, &q_off) in QUARTER_FRAME_OFFSETS.iter().enumerate() {
            let t_s = ((f as f64) + f64::from(q_off)) / hz;
            if t_s > duration + 1e-9 {
                break;
            }
            let clamped_t = min_f64(t_s, duration);
            if (clamped_t - last_t).abs() > 1e-9 {
                eval_at(f, q_idx as u8, clamped_t)?;
                last_t = clamped_t;
            }
        }
    }
    if (duration - last_t).abs() > 1e-9 {
        eval_at(frame_count, 4, duration)?;
    }

    Ok(QuarterFrameContactReport {
        sample_count: samples.len(),
        worst_gap: canon_f32(worst_gap as f32),
        worst_penetration: canon_f32(worst_pen as f32),
        worst_seat_error: canon_f32(worst_seat as f32),
        worst_guard_penetration: canon_f32(worst_guard as f32),
        worst_self_penetration: canon_f32(worst_self as f32),
        worst_seat_sample_index: worst_seat_idx,
        worst_self_sample_index: worst_self_idx,
        samples,
    })
}

/// Per-bone boundary continuity violation reported by [`check_clip_stitch_continuity`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BoneStitchMismatch {
    /// Offending bone index.
    pub bone_idx: u16,
    /// `|dot4(local_a, local_b)|` across the seam.
    pub local_abs_dot4: f32,
    /// `|dot4(model_a, model_b)|` across the seam.
    pub model_abs_dot4: f32,
    /// Model-space seam rotation discontinuity in degrees.
    pub model_angle_deg: f32,
    /// Local translation discontinuity in meters.
    pub local_pos_delta_m: f32,
    /// Model-space translation discontinuity in meters.
    pub model_pos_delta_m: f32,
}

/// Summary report emitted by [`check_clip_stitch_continuity`].
#[derive(Clone, Debug, PartialEq)]
pub struct ClipStitchReport {
    /// `true` iff every checked bone met both rotation (`>= min_abs_dot4`) and position
    /// (`<= max_pos_delta_m`) seam budgets.
    pub passed: bool,
    /// Minimum `|dot4|` observed across all checked bones (local and model space).
    pub min_observed_abs_dot4: f32,
    /// Maximum model-space angle jump (`deg`) across checked bones.
    pub max_angle_deg: f32,
    /// Maximum position jump (`m`) across checked bones (local and model space).
    pub max_pos_delta_m: f32,
    /// Detailed per-bone mismatches (empty iff `passed`).
    pub mismatches: Vec<BoneStitchMismatch>,
}

/// Verifies pose continuity across a stitched clip boundary (`clip_a` at `clip_a.duration()`
/// vs `clip_b` at `0.0`) on all requested `bone_indices`.
///
/// Enforces `|dot4(q_a, q_b)| >= min_abs_dot4` (e.g. [`DEFAULT_STITCH_DOT_TOL`] = `0.999999`)
/// and `||t_a - t_b|| <= max_pos_delta_m` in both local and model space.
pub fn check_clip_stitch_continuity(
    skeleton: &Skeleton,
    clip_a: &AnimClip,
    clip_b: &AnimClip,
    bone_indices: &[u16],
    min_abs_dot4: f32,
    max_pos_delta_m: f32,
) -> Result<ClipStitchReport, Error> {
    let bone_count = skeleton.bone_count();
    if bone_indices.is_empty() {
        return Err(anim_err(
            "check_clip_stitch_continuity: bone_indices must be non-empty",
        ));
    }
    if !min_abs_dot4.is_finite() || !(0.0..=1.0).contains(&min_abs_dot4) {
        return Err(anim_err(format!(
            "check_clip_stitch_continuity: min_abs_dot4={min_abs_dot4} must be finite and in [0.0, 1.0]"
        )));
    }
    if !max_pos_delta_m.is_finite() || max_pos_delta_m < 0.0 {
        return Err(anim_err(format!(
            "check_clip_stitch_continuity: max_pos_delta_m={max_pos_delta_m} must be finite and >= 0.0"
        )));
    }
    let mut seen = BTreeSet::new();
    for &bi in bone_indices {
        if (bi as usize) >= bone_count {
            return Err(anim_err(format!(
                "check_clip_stitch_continuity: bone_idx={bi} out of bounds ({bone_count})"
            )));
        }
        if !seen.insert(bi) {
            return Err(anim_err(format!(
                "check_clip_stitch_continuity: duplicate bone_idx={bi}"
            )));
        }
    }

    let mut local_a = skeleton.bind_local_pose();
    let mut local_b = skeleton.bind_local_pose();
    let mut model_a = ModelPose::default();
    let mut model_b = ModelPose::default();

    clip_a.sample_into(skeleton, clip_a.duration(), false, &mut local_a);
    clip_b.sample_into(skeleton, 0.0, false, &mut local_b);
    skeleton.eval_model_pose(&local_a, &mut model_a);
    skeleton.eval_model_pose(&local_b, &mut model_b);

    let mut min_dot = 1.0_f32;
    let mut max_ang = 0.0_f32;
    let mut max_pos = 0.0_f32;
    let mut mismatches = Vec::new();

    for &bi in bone_indices {
        let idx = bi as usize;
        let la = local_a.bones[idx];
        let lb = local_b.bones[idx];
        let ma = model_a.bones[idx];
        let mb = model_b.bones[idx];

        let local_dot = dmath::clamp(dot4(la.rotation, lb.rotation).abs(), 0.0, 1.0);
        let model_dot = dmath::clamp(dot4(ma.rotation, mb.rotation).abs(), 0.0, 1.0);
        let model_ang = angle_between(ma.rotation, mb.rotation).to_degrees();
        let l_dt = la.translation - lb.translation;
        let m_dt = ma.translation - mb.translation;
        let local_pos = ((l_dt.x * l_dt.x + l_dt.y * l_dt.y) + l_dt.z * l_dt.z).sqrt();
        let model_pos = ((m_dt.x * m_dt.x + m_dt.y * m_dt.y) + m_dt.z * m_dt.z).sqrt();

        min_dot = dmath::min(min_dot, dmath::min(local_dot, model_dot));
        max_ang = dmath::max(max_ang, model_ang);
        max_pos = dmath::max(max_pos, dmath::max(local_pos, model_pos));

        if local_dot < min_abs_dot4
            || model_dot < min_abs_dot4
            || local_pos > max_pos_delta_m
            || model_pos > max_pos_delta_m
        {
            mismatches.push(BoneStitchMismatch {
                bone_idx: bi,
                local_abs_dot4: canon_f32(local_dot),
                model_abs_dot4: canon_f32(model_dot),
                model_angle_deg: canon_f32(model_ang),
                local_pos_delta_m: canon_f32(local_pos),
                model_pos_delta_m: canon_f32(model_pos),
            });
        }
    }

    Ok(ClipStitchReport {
        passed: mismatches.is_empty(),
        min_observed_abs_dot4: canon_f32(min_dot),
        max_angle_deg: canon_f32(max_ang),
        max_pos_delta_m: canon_f32(max_pos),
        mismatches,
    })
}
