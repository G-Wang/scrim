//! Canonical basis-aligned skeleton retargeter and deterministic fuzzy bone matcher.
//!
//! Adapted clean-room from `kevintngo/handcraft` (`retarget/adapter.js`,
//! Copyright (c) 2026 Kevin Ngo, MIT License; see `THIRD_PARTY.md`).

use std::collections::{BTreeMap, BTreeSet};

use scrim_core::Error;
use scrim_math::dmath;
use scrim_math::glam::{Quat, Vec3};
use scrim_math::spatial::{normalize4, quat_mul};

use crate::anim_err;
use crate::clip::{AnimClip, BoneTrack, Keyframe, MAX_TRACK_KEYS};
use crate::retarget::{canonical_frame_quat, enforce_hemisphere_continuity, safe_normalize_vec3};
use crate::skeleton::{LocalPose, ModelPose, Skeleton, Trs, quat_conjugate, vec3_cross, vec3_len};
use crate::types::{
    MAX_ANIM_COORD, MAX_BONE_SCALE, MIN_BONE_SCALE, canon_f32, canon_quat, canon_vec3,
    vec3_in_range,
};

/// Default tolerance (`1e-4`) for uniform positive bind-pose scale verification.
pub const DEFAULT_SCALE_EPS: f32 = 1e-4;

/// Maximum samples allowed per retargeted clip (matches [`MAX_TRACK_KEYS`]).
pub const MAX_RETARGET_CLIP_SAMPLES: usize = MAX_TRACK_KEYS;

/// Bilateral anatomical side inferred from a bone name.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum BoneSide {
    Left,
    Right,
    Center,
}

/// Caller-supplied canonical bone frame hint in bind model space.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BoneFrameHint {
    /// Primary longitudinal bone direction in bind model space (`+X` of canonical frame).
    pub primary_dir: Vec3,
    /// Secondary upward reference hint in bind model space (fallback when `primary_dir ∥ fwd_hint`).
    pub up_hint: Vec3,
    /// Primary forward reference hint in bind model space (anchors `+Z`, keeping XY rest poses roll-free).
    pub fwd_hint: Vec3,
}

impl BoneFrameHint {
    /// Constructs a frame hint using default world `+Y` up and `+Z` forward anchors.
    #[inline]
    pub const fn with_default_axes(primary_dir: Vec3) -> Self {
        Self {
            primary_dir,
            up_hint: Vec3::Y,
            fwd_hint: Vec3::Z,
        }
    }
}

/// Configuration for deterministic fuzzy bone-name matching between two skeletons.
#[derive(Clone, Debug, PartialEq)]
pub struct BoneMatchConfig {
    /// Explicit `source_bone_name -> target_bone_name` overrides evaluated before fuzzy matching.
    pub explicit_map: BTreeMap<String, String>,
    /// Minimum fuzzy token-overlap score in `1..=10_000` required to accept an automatic match
    /// (default `1_200`, i.e., `>= 60%` Dice/F1 token overlap, which allows 1-vs-2 token
    /// refinements like `spine` ↔ `spine_01` while rejecting 50% finger-to-hand collisions).
    pub min_score: u32,
    /// When `true`, any exact score tie where two or more available target bones tie for a source
    /// bone OR two or more available source bones tie for a target bone returns `E-ANIM` instead
    /// of breaking ties deterministically by `(source_idx, target_name, target_idx)`.
    pub reject_ambiguous: bool,
}

impl Default for BoneMatchConfig {
    fn default() -> Self {
        Self {
            explicit_map: BTreeMap::new(),
            min_score: 1_200,
            reject_ambiguous: false,
        }
    }
}

/// Diagnostic record of a deterministic fuzzy-match score tie.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AmbiguousBoneMatch {
    /// Chosen source bone index and name.
    pub source_bone: u16,
    pub source_name: String,
    /// Tied top score.
    pub score: u32,
    /// Deterministically chosen target bone index.
    pub chosen_target: u16,
    /// All available candidate target bone indices tied at `score` for `source_bone` (sorted ascending).
    pub tied_targets: Vec<u16>,
    /// All available candidate source bone indices tied at `score` for `chosen_target` (sorted ascending).
    pub tied_sources: Vec<u16>,
}

/// Complete deterministic mapping report produced by [`match_bone_names`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BoneMatchReport {
    /// Matched `source_bone_index -> target_bone_index` bijection.
    pub map: BTreeMap<u16, u16>,
    /// Source bone indices without a match on the target skeleton (sorted ascending).
    pub unmatched_source: Vec<u16>,
    /// Target bone indices without a match on the source skeleton (sorted ascending).
    pub unmatched_target: Vec<u16>,
    /// Score ties encountered during greedy matching (empty when unambiguous).
    pub ambiguous_ties: Vec<AmbiguousBoneMatch>,
}

/// Configuration for constructing a [`RetargetAdapter`].
#[derive(Clone, Debug, PartialEq)]
pub struct RetargetConfig {
    /// Optional explicit `source_bone_name -> target_bone_name` map.
    /// If `auto_match == true`, these entries act as overrides before fuzzy matching;
    /// if `auto_match == false`, ONLY these entries are mapped.
    pub bone_map: BTreeMap<String, String>,
    /// Whether to run [`match_bone_names`] for bones not listed in `bone_map` (default `true`).
    pub auto_match: bool,
    /// Minimum fuzzy score when `auto_match == true` (default `1_200`).
    pub min_match_score: u32,
    /// Reject ambiguous fuzzy ties with `E-ANIM` when `auto_match == true` (default `false`).
    pub reject_ambiguous_matches: bool,
    /// Optional per-bone canonical frame hints on the source skeleton (keyed by source bone name).
    pub source_frame_hints: BTreeMap<String, BoneFrameHint>,
    /// Optional per-bone canonical frame hints on the target skeleton (keyed by target bone name).
    pub target_frame_hints: BTreeMap<String, BoneFrameHint>,
    /// Default upward reference hint for auto-inferred bone frames (default `Vec3::Y`).
    pub default_up_hint: Vec3,
    /// Default forward reference hint for auto-inferred bone frames (default `Vec3::Z`).
    pub default_fwd_hint: Vec3,
    /// Maximum allowed relative per-axis scale anisotropy
    /// `max(|sx-sy|, |sx-sz|, |sy-sz|) / max(sx, sy, sz)` on bind poses (default `1e-4`).
    pub scale_eps: f32,
    /// Optional target bone name whose translation delta from bind is retargeted proportionally
    /// (typically `"pelvis"` or `"root"`). All other target bones strictly preserve bind lengths.
    pub root_translation_bone: Option<String>,
    /// Optional explicit translation scale multiplier (`target / source`, in `[0.01, 100.0]`).
    /// Requires `root_translation_bone` to be `Some(_)` (returns `E-ANIM` otherwise).
    /// When `None`, derived automatically from `target_bind_y / source_bind_y` of `root_translation_bone`
    /// if both are `> 1e-4`, otherwise `1.0`.
    pub root_translation_scale: Option<f32>,
}

impl Default for RetargetConfig {
    fn default() -> Self {
        Self {
            bone_map: BTreeMap::new(),
            auto_match: true,
            min_match_score: 1_200,
            reject_ambiguous_matches: false,
            source_frame_hints: BTreeMap::new(),
            target_frame_hints: BTreeMap::new(),
            default_up_hint: Vec3::Y,
            default_fwd_hint: Vec3::Z,
            scale_eps: DEFAULT_SCALE_EPS,
            root_translation_bone: None,
            root_translation_scale: None,
        }
    }
}

/// Configuration for [`RetargetAdapter::retarget_clip`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct RetargetClipConfig {
    /// Optional output clip name (defaults to `source_clip.name()`).
    pub name: Option<String>,
    /// Optional uniform resample frequency (`Hz`, in `[1.0, 240.0]`).
    /// When `None`, samples at the sorted deduplicated union of all keyframe timestamps
    /// in `source_clip` (always including `0.0` and `duration`).
    pub sample_hz: Option<f32>,
    /// Optional root-motion bone name stored on the output [`AnimClip`] (must exist in `target`).
    /// When `None`, automatically remaps `source_clip.root_bone()` through the adapter if mapped.
    pub root_bone: Option<String>,
    /// When `true`, strips source root XZ via `AnimClip::sample_into` before retargeting.
    pub strip_root_xz: bool,
}

#[derive(Clone, Copy, Debug)]
struct MappedBone {
    source_idx: u16,
    target_idx: u16,
    /// `B_target * B_source^-1`: maps source model vectors into target model vectors via canonical bone frames.
    q_s_to_t: Quat,
    /// `R_src_bind^-1 * (B_source * B_target^-1) * R_tgt_bind`: right conjugation factor yielding `R_tgt_model`.
    q_post: Quat,
}

/// Precomputed deterministic basis-aligned skeleton retargeting adapter.
///
/// Maps animated poses and [`AnimClip`]s from a `source` [`Skeleton`] onto a
/// `target` [`Skeleton`] without Euler angles, strictly preserving target bone
/// lengths and handling arbitrary differences in bind-pose orientations or rig
/// coordinate conventions.
#[derive(Clone, Debug)]
pub struct RetargetAdapter {
    source: Skeleton,
    target: Skeleton,
    match_report: BoneMatchReport,
    /// Indexed by `target_idx`; `Some(MappedBone)` for mapped target bones.
    target_map: Vec<Option<MappedBone>>,
    root_translation_target: Option<u16>,
    root_translation_source: Option<u16>,
    root_translation_scale: f32,
}

impl RetargetAdapter {
    /// Validates both skeletons (uniform positive bind scales, frame hints, bone mapping)
    /// and precomputes canonical basis conjugation transforms.
    pub fn new(source: &Skeleton, target: &Skeleton, cfg: &RetargetConfig) -> Result<Self, Error> {
        if !cfg.scale_eps.is_finite() || cfg.scale_eps < 0.0 || cfg.scale_eps > 1.0 {
            return Err(anim_err(format!(
                "RetargetAdapter::new: scale_eps={} must be finite and in [0.0, 1.0]",
                cfg.scale_eps
            )));
        }
        let Some(default_up) = safe_normalize_vec3(cfg.default_up_hint) else {
            return Err(anim_err(format!(
                "RetargetAdapter::new: default_up_hint={:?} must be finite and non-zero",
                cfg.default_up_hint
            )));
        };
        let Some(default_fwd) = safe_normalize_vec3(cfg.default_fwd_hint) else {
            return Err(anim_err(format!(
                "RetargetAdapter::new: default_fwd_hint={:?} must be finite and non-zero",
                cfg.default_fwd_hint
            )));
        };
        if vec3_len(vec3_cross(default_up, default_fwd)) <= 1e-3 {
            return Err(anim_err(format!(
                "RetargetAdapter::new: default_up_hint={:?} and default_fwd_hint={:?} must not be collinear",
                cfg.default_up_hint, cfg.default_fwd_hint
            )));
        }
        if let Some(scale) = cfg.root_translation_scale
            && (!scale.is_finite() || !(MIN_BONE_SCALE..=MAX_BONE_SCALE).contains(&scale))
        {
            return Err(anim_err(format!(
                "RetargetAdapter::new: root_translation_scale={scale} must be finite and in [{MIN_BONE_SCALE}, {MAX_BONE_SCALE}]"
            )));
        }

        validate_uniform_bind_scales(source, cfg.scale_eps)?;
        validate_uniform_bind_scales(target, cfg.scale_eps)?;

        // Validate caller frame hint bone names up front so typos fail loudly.
        for name in cfg.source_frame_hints.keys() {
            if source.bone_index(name).is_none() {
                return Err(anim_err(format!(
                    "RetargetAdapter::new: source_frame_hints references unknown bone `{name}` in skeleton `{}`",
                    source.name()
                )));
            }
        }
        for name in cfg.target_frame_hints.keys() {
            if target.bone_index(name).is_none() {
                return Err(anim_err(format!(
                    "RetargetAdapter::new: target_frame_hints references unknown bone `{name}` in skeleton `{}`",
                    target.name()
                )));
            }
        }

        let match_report = if cfg.auto_match {
            match_bone_names(
                source,
                target,
                &BoneMatchConfig {
                    explicit_map: cfg.bone_map.clone(),
                    min_score: cfg.min_match_score,
                    reject_ambiguous: cfg.reject_ambiguous_matches,
                },
            )?
        } else {
            resolve_explicit_map_only(source, target, &cfg.bone_map)?
        };

        if match_report.map.is_empty() {
            return Err(anim_err(format!(
                "RetargetAdapter::new: matched 0 bones between source `{}` and target `{}`",
                source.name(),
                target.name()
            )));
        }

        let src_bind = source.bind_model();
        let tgt_bind = target.bind_model();
        let src_children = build_children_table(source);
        let tgt_children = build_children_table(target);

        let mut target_map = vec![None; target.bone_count()];
        let mut target_to_source = BTreeMap::new();

        for (&src_idx, &tgt_idx) in &match_report.map {
            let s = src_idx as usize;
            let t = tgt_idx as usize;
            let src_name = &source.bones()[s].name;
            let tgt_name = &target.bones()[t].name;

            let b_src = build_bone_canonical_frame(
                source,
                src_bind,
                &src_children,
                s,
                cfg.source_frame_hints.get(src_name),
                default_up,
                default_fwd,
            )?;
            let b_tgt = build_bone_canonical_frame(
                target,
                tgt_bind,
                &tgt_children,
                t,
                cfg.target_frame_hints.get(tgt_name),
                default_up,
                default_fwd,
            )?;

            let r_sb = normalize4(src_bind[s].rotation);
            let r_tb = normalize4(tgt_bind[t].rotation);

            // Exact basis-aligned model-space conjugation:
            // D_s = R_sm * R_sb^-1
            // D_t = (B_t * B_s^-1) * D_s * (B_s * B_t^-1)
            // R_tm = D_t * R_tb = q_s_to_t * R_sm * q_post
            let q_s_to_t = canon_quat(normalize4(quat_mul(b_tgt, quat_conjugate(b_src))));
            let q_post = canon_quat(normalize4(quat_mul(
                quat_conjugate(r_sb),
                quat_mul(quat_conjugate(q_s_to_t), r_tb),
            )));

            target_map[t] = Some(MappedBone {
                source_idx: src_idx,
                target_idx: tgt_idx,
                q_s_to_t,
                q_post,
            });
            target_to_source.insert(tgt_idx, src_idx);
        }

        let (root_translation_target, root_translation_source, root_translation_scale) =
            if let Some(ref root_name) = cfg.root_translation_bone {
                let Some(t_idx) = target.bone_index(root_name) else {
                    return Err(anim_err(format!(
                        "RetargetAdapter::new: root_translation_bone `{root_name}` not found in target skeleton `{}`",
                        target.name()
                    )));
                };
                let t_u16 = t_idx as u16;
                let Some(&s_u16) = target_to_source.get(&t_u16) else {
                    return Err(anim_err(format!(
                        "RetargetAdapter::new: root_translation_bone `{root_name}` is not mapped to any source bone"
                    )));
                };
                let scale = match cfg.root_translation_scale {
                    Some(explicit) => canon_f32(explicit),
                    None => {
                        let sy = src_bind[s_u16 as usize].translation.y;
                        let ty = tgt_bind[t_idx].translation.y;
                        if sy > 1e-4 && ty > 1e-4 {
                            let ratio = ty / sy;
                            if ratio.is_finite()
                                && (MIN_BONE_SCALE..=MAX_BONE_SCALE).contains(&ratio)
                            {
                                canon_f32(ratio)
                            } else {
                                return Err(anim_err(format!(
                                    "RetargetAdapter::new: auto root_translation_scale={ratio} (target_y={ty} / source_y={sy}) is out of [{MIN_BONE_SCALE}, {MAX_BONE_SCALE}]"
                                )));
                            }
                        } else {
                            1.0
                        }
                    }
                };
                (Some(t_u16), Some(s_u16), scale)
            } else {
                if cfg.root_translation_scale.is_some() {
                    return Err(anim_err(
                        "RetargetAdapter::new: root_translation_scale requires root_translation_bone to be set",
                    ));
                }
                (None, None, 1.0)
            };

        Ok(Self {
            source: source.clone(),
            target: target.clone(),
            match_report,
            target_map,
            root_translation_target,
            root_translation_source,
            root_translation_scale,
        })
    }

    /// Source skeleton bound to this adapter.
    #[inline]
    pub fn source(&self) -> &Skeleton {
        &self.source
    }

    /// Target skeleton bound to this adapter.
    #[inline]
    pub fn target(&self) -> &Skeleton {
        &self.target
    }

    /// Bone matching report resolved at construction time.
    #[inline]
    pub fn match_report(&self) -> &BoneMatchReport {
        &self.match_report
    }

    /// Resolved root translation scale factor (`target / source`).
    #[inline]
    pub fn root_translation_scale(&self) -> f32 {
        self.root_translation_scale
    }

    /// Retargets a single source [`LocalPose`] onto the target skeleton, returning
    /// `(target_local, target_model)`.
    ///
    /// Validates `source_local` atomically (`E-ANIM` on mismatched bone count or invalid
    /// transforms). Unmapped target bones remain at their exact bind-pose transforms,
    /// and all non-root bone lengths are strictly preserved.
    pub fn retarget_local_pose(
        &self,
        source_local: &LocalPose,
    ) -> Result<(LocalPose, ModelPose), Error> {
        let mut out_local = LocalPose::default();
        let mut out_model = ModelPose::default();
        self.retarget_local_pose_into(source_local, &mut out_local, &mut out_model)?;
        Ok((out_local, out_model))
    }

    /// Retargets `source_local` into caller-provided `out_local` and `out_model` buffers.
    ///
    /// Atomic on error: validates all source transforms and computes into scratch buffers
    /// before committing to `out_local` and `out_model`.
    pub fn retarget_local_pose_into(
        &self,
        source_local: &LocalPose,
        out_local: &mut LocalPose,
        out_model: &mut ModelPose,
    ) -> Result<(), Error> {
        if source_local.bones.len() != self.source.bone_count() {
            return Err(anim_err(format!(
                "RetargetAdapter::retarget_local_pose: expected {} source bones for `{}`, got {}",
                self.source.bone_count(),
                self.source.name(),
                source_local.bones.len()
            )));
        }
        let mut clean_src = LocalPose {
            bones: Vec::with_capacity(source_local.bones.len()),
        };
        for (i, &trs) in source_local.bones.iter().enumerate() {
            clean_src.bones.push(trs.validated(&format!(
                "RetargetAdapter source_local[{}] (`{}`)",
                i,
                self.source.bones()[i].name
            ))?);
        }
        let mut src_model = ModelPose::default();
        self.source.eval_model_pose(&clean_src, &mut src_model);
        self.retarget_model_pose_into(&src_model, out_local, out_model)
    }

    /// Retargets an already-evaluated source [`ModelPose`] into `out_local` and `out_model`.
    ///
    /// Atomic on error: validates all source model bones and computes into scratch buffers
    /// before overwriting `out_local` and `out_model`.
    pub fn retarget_model_pose_into(
        &self,
        source_model: &ModelPose,
        out_local: &mut LocalPose,
        out_model: &mut ModelPose,
    ) -> Result<(), Error> {
        if source_model.bones.len() != self.source.bone_count() {
            return Err(anim_err(format!(
                "RetargetAdapter::retarget_model_pose: expected {} source bones for `{}`, got {}",
                self.source.bone_count(),
                self.source.name(),
                source_model.bones.len()
            )));
        }
        for (i, &trs) in source_model.bones.iter().enumerate() {
            trs.validated(&format!(
                "RetargetAdapter source_model[{}] (`{}`)",
                i,
                self.source.bones()[i].name
            ))?;
        }

        let n_tgt = self.target.bone_count();
        let tgt_bones = self.target.bones();
        let src_bind = self.source.bind_model();
        let tgt_bind = self.target.bind_model();

        let mut trial_local = Vec::with_capacity(n_tgt);
        let mut trial_model = Vec::with_capacity(n_tgt);

        for t in 0..n_tgt {
            let parent_model = tgt_bones[t]
                .parent
                .map_or(Trs::IDENTITY, |p| trial_model[p as usize]);
            let mut local_trs = tgt_bones[t].bind_local.canonicalized();

            if let Some(mb) = self.target_map[t] {
                debug_assert_eq!(mb.target_idx as usize, t);
                let s = mb.source_idx as usize;
                let r_sm = normalize4(source_model.bones[s].rotation);
                let r_tm = normalize4(quat_mul(mb.q_s_to_t, quat_mul(r_sm, mb.q_post)));
                let r_tl = normalize4(quat_mul(quat_conjugate(parent_model.rotation), r_tm));
                local_trs.rotation = canon_quat(r_tl);

                if self.root_translation_target == Some(t as u16)
                    && let Some(root_s) = self.root_translation_source
                {
                    let rs = root_s as usize;
                    let src_delta = source_model.bones[rs].translation - src_bind[rs].translation;
                    let tgt_delta = src_delta * self.root_translation_scale;
                    let tgt_model_pos = tgt_bind[t].translation + tgt_delta;
                    let local_pos = parent_model.inverse_transform_point(tgt_model_pos);
                    if !vec3_in_range(local_pos, -MAX_ANIM_COORD, MAX_ANIM_COORD) {
                        return Err(anim_err(format!(
                            "RetargetAdapter: retargeted root translation {local_pos:?} for `{}` exceeds [-{MAX_ANIM_COORD}, {MAX_ANIM_COORD}]",
                            tgt_bones[t].name
                        )));
                    }
                    local_trs.translation = canon_vec3(local_pos);
                }
            }

            let composed = Trs::compose(parent_model, local_trs).canonicalized();
            composed.validated(&format!(
                "RetargetAdapter output model[{t}] (`{}`)",
                tgt_bones[t].name
            ))?;
            trial_local.push(local_trs);
            trial_model.push(composed);
        }

        out_local.bones = trial_local;
        out_model.bones = trial_model;
        Ok(())
    }

    /// Retargets a complete [`AnimClip`] authored for `source` into a validated [`AnimClip`]
    /// for `target`, preserving timed [`AnimMarker`](crate::AnimMarker)s and target bone lengths
    /// (source bone scale tracks are intentionally not transferred).
    ///
    /// Bakes rotation tracks for every mapped target bone across the sampled timestamps (plus a
    /// translation track when `root_translation_bone` is configured). Runs
    /// [`enforce_hemisphere_continuity`] over each track's sampled rotations prior to constructing
    /// the output [`AnimClip`] (which canonicalizes stored keyframe hemispheres and evaluates
    /// continuous shortest-arc `slerp` during sampling). Callers performing custom temporal
    /// filtering or spline derivatives on raw pose sequences should call
    /// [`enforce_hemisphere_continuity`] directly on their quaternion buffer.
    pub fn retarget_clip(
        &self,
        source_clip: &AnimClip,
        cfg: &RetargetClipConfig,
    ) -> Result<AnimClip, Error> {
        let out_root_bone = match &cfg.root_bone {
            Some(explicit) => {
                if self.target.bone_index(explicit).is_none() {
                    return Err(anim_err(format!(
                        "RetargetAdapter::retarget_clip: root_bone `{explicit}` not found in target skeleton `{}`",
                        self.target.name()
                    )));
                }
                Some(explicit.clone())
            }
            None => source_clip.root_bone().and_then(|src_rb| {
                let s_idx = self.source.bone_index(src_rb)? as u16;
                let &t_idx = self.match_report.map.get(&s_idx)?;
                Some(self.target.bones()[t_idx as usize].name.clone())
            }),
        };

        let duration = source_clip.duration();
        let sample_times = collect_clip_sample_times(source_clip, cfg.sample_hz)?;
        let n_samples = sample_times.len();

        let mapped_targets: Vec<usize> = self
            .target_map
            .iter()
            .enumerate()
            .filter_map(|(t, mb)| mb.map(|_| t))
            .collect();

        let mut rot_series: BTreeMap<usize, Vec<Quat>> = BTreeMap::new();
        for &t in &mapped_targets {
            rot_series.insert(t, Vec::with_capacity(n_samples));
        }
        let mut root_translations: Vec<Keyframe<Vec3>> = if self.root_translation_target.is_some() {
            Vec::with_capacity(n_samples)
        } else {
            Vec::new()
        };

        let mut src_local = self.source.bind_local_pose();
        let mut tgt_local = LocalPose::default();
        let mut tgt_model = ModelPose::default();

        for &time in &sample_times {
            source_clip.sample_into(&self.source, time, cfg.strip_root_xz, &mut src_local);
            self.retarget_local_pose_into(&src_local, &mut tgt_local, &mut tgt_model)?;
            for &t in &mapped_targets {
                rot_series
                    .get_mut(&t)
                    .expect("mapped target present")
                    .push(tgt_local.bones[t].rotation);
            }
            if let Some(root_t) = self.root_translation_target {
                root_translations.push(Keyframe::new(
                    time,
                    tgt_local.bones[root_t as usize].translation,
                ));
            }
        }

        let mut tracks = Vec::with_capacity(mapped_targets.len());
        for (&t, rots) in &mut rot_series {
            enforce_hemisphere_continuity(rots)?;
            let rot_keys: Vec<Keyframe<Quat>> = sample_times
                .iter()
                .zip(rots.iter())
                .map(|(&time, &q)| Keyframe::new(time, q))
                .collect();
            let mut track =
                BoneTrack::new(self.target.bones()[t].name.clone()).with_rotations(rot_keys);
            if self.root_translation_target == Some(t as u16) {
                track = track.with_translations(root_translations.clone());
            }
            tracks.push(track);
        }

        let out_name = cfg
            .name
            .clone()
            .unwrap_or_else(|| source_clip.name().to_string());

        AnimClip::new(
            out_name,
            duration,
            out_root_bone,
            tracks,
            source_clip.markers().to_vec(),
        )
    }
}

/// Deterministically matches bone names between `source` and `target` skeletons using
/// explicit overrides, prefix stripping, camelCase/separator tokenization, anatomical
/// side isolation (`Left` never matches `Right` or `Center`), and stem synonym tables.
pub fn match_bone_names(
    source: &Skeleton,
    target: &Skeleton,
    cfg: &BoneMatchConfig,
) -> Result<BoneMatchReport, Error> {
    if cfg.min_score == 0 || cfg.min_score > 10_000 {
        return Err(anim_err(format!(
            "match_bone_names: min_score={} must be in 1..=10000",
            cfg.min_score
        )));
    }

    let mut map = BTreeMap::new();
    let mut used_src = BTreeSet::new();
    let mut used_tgt = BTreeSet::new();

    // 1. Validate & apply explicit overrides first.
    for (src_name, tgt_name) in &cfg.explicit_map {
        let Some(s_idx) = source.bone_index(src_name) else {
            return Err(anim_err(format!(
                "match_bone_names: explicit_map source bone `{src_name}` not found in `{}`",
                source.name()
            )));
        };
        let Some(t_idx) = target.bone_index(tgt_name) else {
            return Err(anim_err(format!(
                "match_bone_names: explicit_map target bone `{tgt_name}` not found in `{}`",
                target.name()
            )));
        };
        let s_u16 = s_idx as u16;
        let t_u16 = t_idx as u16;
        if !used_tgt.insert(t_u16) {
            return Err(anim_err(format!(
                "match_bone_names: explicit_map assigns multiple source bones to target `{tgt_name}`"
            )));
        }
        used_src.insert(s_u16);
        map.insert(s_u16, t_u16);
    }

    // 2. Pre-parse canonical descriptors for all unmatched bones.
    let src_parsed: Vec<ParsedBoneName> = source
        .bones()
        .iter()
        .map(|b| parse_bone_name(&b.name))
        .collect();
    let tgt_parsed: Vec<ParsedBoneName> = target
        .bones()
        .iter()
        .map(|b| parse_bone_name(&b.name))
        .collect();

    // 3. Collect all candidate pairs meeting min_score.
    let mut candidates: Vec<(u32, u16, u16)> = Vec::new();
    for (s, src_desc) in src_parsed.iter().enumerate() {
        let s_u16 = s as u16;
        if used_src.contains(&s_u16) {
            continue;
        }
        for (t, tgt_desc) in tgt_parsed.iter().enumerate() {
            let t_u16 = t as u16;
            if used_tgt.contains(&t_u16) {
                continue;
            }
            let score = score_bone_pair(
                &source.bones()[s].name,
                src_desc,
                &target.bones()[t].name,
                tgt_desc,
            );
            if score >= cfg.min_score {
                candidates.push((score, s_u16, t_u16));
            }
        }
    }

    // Sort descending by score, then ascending by (source_idx, target_name, target_idx) for deterministic ties.
    candidates.sort_by(|a, b| {
        b.0.cmp(&a.0)
            .then_with(|| a.1.cmp(&b.1))
            .then_with(|| {
                target.bones()[a.2 as usize]
                    .name
                    .cmp(&target.bones()[b.2 as usize].name)
            })
            .then_with(|| a.2.cmp(&b.2))
    });

    let mut ambiguous_ties = Vec::new();
    for &(score, s_u16, t_u16) in &candidates {
        if used_src.contains(&s_u16) || used_tgt.contains(&t_u16) {
            continue;
        }
        // Check both 1-source -> N-target AND N-source -> 1-target score ties symmetrically.
        let mut tied_targets: Vec<u16> = candidates
            .iter()
            .filter(|&&(sc, s2, t2)| sc == score && s2 == s_u16 && !used_tgt.contains(&t2))
            .map(|&(_, _, t2)| t2)
            .collect();
        tied_targets.sort_unstable();
        tied_targets.dedup();

        let mut tied_sources: Vec<u16> = candidates
            .iter()
            .filter(|&&(sc, s2, t2)| sc == score && t2 == t_u16 && !used_src.contains(&s2))
            .map(|&(_, s2, _)| s2)
            .collect();
        tied_sources.sort_unstable();
        tied_sources.dedup();

        if tied_targets.len() > 1 || tied_sources.len() > 1 {
            ambiguous_ties.push(AmbiguousBoneMatch {
                source_bone: s_u16,
                source_name: source.bones()[s_u16 as usize].name.clone(),
                score,
                chosen_target: t_u16,
                tied_targets,
                tied_sources,
            });
        }
        used_src.insert(s_u16);
        used_tgt.insert(t_u16);
        map.insert(s_u16, t_u16);
    }

    if cfg.reject_ambiguous && !ambiguous_ties.is_empty() {
        let first = &ambiguous_ties[0];
        let tgt_names: Vec<&str> = first
            .tied_targets
            .iter()
            .map(|&idx| target.bones()[idx as usize].name.as_str())
            .collect();
        let src_names: Vec<&str> = first
            .tied_sources
            .iter()
            .map(|&idx| source.bones()[idx as usize].name.as_str())
            .collect();
        return Err(anim_err(format!(
            "match_bone_names: ambiguous score tie ({}) matching source `{}` -> `{}` (tied_sources={src_names:?}, tied_targets={tgt_names:?})",
            first.score,
            first.source_name,
            target.bones()[first.chosen_target as usize].name
        )));
    }

    let unmatched_source: Vec<u16> = (0..source.bone_count() as u16)
        .filter(|s| !used_src.contains(s))
        .collect();
    let unmatched_target: Vec<u16> = (0..target.bone_count() as u16)
        .filter(|t| !used_tgt.contains(t))
        .collect();

    Ok(BoneMatchReport {
        map,
        unmatched_source,
        unmatched_target,
        ambiguous_ties,
    })
}

fn resolve_explicit_map_only(
    source: &Skeleton,
    target: &Skeleton,
    explicit_map: &BTreeMap<String, String>,
) -> Result<BoneMatchReport, Error> {
    let mut map = BTreeMap::new();
    let mut used_src = BTreeSet::new();
    let mut used_tgt = BTreeSet::new();
    for (src_name, tgt_name) in explicit_map {
        let Some(s_idx) = source.bone_index(src_name) else {
            return Err(anim_err(format!(
                "RetargetAdapter::new: bone_map source bone `{src_name}` not found in `{}`",
                source.name()
            )));
        };
        let Some(t_idx) = target.bone_index(tgt_name) else {
            return Err(anim_err(format!(
                "RetargetAdapter::new: bone_map target bone `{tgt_name}` not found in `{}`",
                target.name()
            )));
        };
        let s_u16 = s_idx as u16;
        let t_u16 = t_idx as u16;
        if !used_tgt.insert(t_u16) {
            return Err(anim_err(format!(
                "RetargetAdapter::new: bone_map assigns multiple source bones to target `{tgt_name}`"
            )));
        }
        used_src.insert(s_u16);
        map.insert(s_u16, t_u16);
    }
    let unmatched_source: Vec<u16> = (0..source.bone_count() as u16)
        .filter(|s| !used_src.contains(s))
        .collect();
    let unmatched_target: Vec<u16> = (0..target.bone_count() as u16)
        .filter(|t| !used_tgt.contains(t))
        .collect();
    Ok(BoneMatchReport {
        map,
        unmatched_source,
        unmatched_target,
        ambiguous_ties: Vec::new(),
    })
}

fn validate_uniform_bind_scales(skeleton: &Skeleton, scale_eps: f32) -> Result<(), Error> {
    let bones = skeleton.bones();
    let bind_model = skeleton.bind_model();
    for (i, bone) in bones.iter().enumerate() {
        for (kind, s) in [
            ("bind_local", bone.bind_local.scale),
            ("bind_model", bind_model[i].scale),
        ] {
            if !s.is_finite() || s.x <= 0.0 || s.y <= 0.0 || s.z <= 0.0 {
                return Err(anim_err(format!(
                    "RetargetAdapter::new: skeleton `{}` bone `{}` {kind}.scale={s:?} must be finite and positive",
                    skeleton.name(),
                    bone.name
                )));
            }
            let max_lane = dmath::max(s.x, dmath::max(s.y, s.z));
            let max_diff = dmath::max(
                (s.x - s.y).abs(),
                dmath::max((s.x - s.z).abs(), (s.y - s.z).abs()),
            );
            let rel_anisotropy = max_diff / max_lane;
            if rel_anisotropy > scale_eps {
                return Err(anim_err(format!(
                    "RetargetAdapter::new: skeleton `{}` bone `{}` {kind}.scale={s:?} is non-uniform (relative anisotropy={rel_anisotropy} > scale_eps={scale_eps})",
                    skeleton.name(),
                    bone.name
                )));
            }
        }
    }
    Ok(())
}

fn build_children_table(skeleton: &Skeleton) -> Vec<Vec<usize>> {
    let mut children = vec![Vec::new(); skeleton.bone_count()];
    for (i, bone) in skeleton.bones().iter().enumerate() {
        if let Some(p) = bone.parent {
            children[p as usize].push(i);
        }
    }
    children
}

fn infer_bone_primary_dir(
    skeleton: &Skeleton,
    bind_model: &[Trs],
    children: &[Vec<usize>],
    idx: usize,
    default_up: Vec3,
) -> Vec3 {
    let pos = bind_model[idx].translation;
    let mut sum = Vec3::ZERO;
    let mut valid_children = 0usize;
    for &c in &children[idx] {
        let delta = bind_model[c].translation - pos;
        if let Some(dir) = safe_normalize_vec3(delta)
            && vec3_len(delta) > 1e-4
        {
            sum += dir;
            valid_children += 1;
        }
    }
    // Only trust the averaged child direction when children are directionally coherent
    // (mean resultant length R_bar = ||sum(u_i)|| / N >= 0.5). Opposing multi-child hubs
    // such as a pelvis (spine +Y vs thighs -Y/+X/-X) fall through cleanly to parent->self.
    if valid_children > 0 {
        let resultant_len = vec3_len(sum);
        if resultant_len >= 0.5 * (valid_children as f32)
            && let Some(avg) = safe_normalize_vec3(sum)
        {
            return avg;
        }
    }

    if let Some(parent) = skeleton.bones()[idx].parent {
        let delta = pos - bind_model[parent as usize].translation;
        if let Some(dir) = safe_normalize_vec3(delta)
            && vec3_len(delta) > 1e-4
        {
            return dir;
        }
    }

    default_up
}

fn build_bone_canonical_frame(
    skeleton: &Skeleton,
    bind_model: &[Trs],
    children: &[Vec<usize>],
    idx: usize,
    hint: Option<&BoneFrameHint>,
    default_up: Vec3,
    default_fwd: Vec3,
) -> Result<Quat, Error> {
    let label = format!(
        "skeleton `{}` bone `{}`",
        skeleton.name(),
        skeleton.bones()[idx].name
    );
    if let Some(h) = hint {
        canonical_frame_quat(&label, h.primary_dir, h.up_hint, h.fwd_hint)
    } else {
        let primary = infer_bone_primary_dir(skeleton, bind_model, children, idx, default_up);
        canonical_frame_quat(&label, primary, default_up, default_fwd)
    }
}

fn collect_clip_sample_times(clip: &AnimClip, sample_hz: Option<f32>) -> Result<Vec<f32>, Error> {
    let duration = clip.duration();
    if let Some(hz) = sample_hz {
        if !hz.is_finite() || !(1.0..=240.0).contains(&hz) {
            return Err(anim_err(format!(
                "RetargetAdapter::retarget_clip: sample_hz={hz} must be finite and in [1.0, 240.0]"
            )));
        }
        let steps_f = (f64::from(duration) * f64::from(hz)).ceil();
        if !steps_f.is_finite() || steps_f < 1.0 || steps_f >= MAX_RETARGET_CLIP_SAMPLES as f64 {
            return Err(anim_err(format!(
                "RetargetAdapter::retarget_clip: duration={duration}s at {hz} Hz exceeds MAX_TRACK_KEYS={MAX_RETARGET_CLIP_SAMPLES}"
            )));
        }
        let steps = steps_f as usize;
        let mut times = Vec::with_capacity(steps + 1);
        for i in 0..=steps {
            let t = if i == steps {
                duration
            } else {
                canon_f32((f64::from(duration) * (i as f64) / (steps as f64)) as f32)
            };
            if times.last().is_none_or(|&prev| t > prev) {
                times.push(t);
            }
        }
        if times.last().copied() != Some(duration) {
            if times.len() > 1 {
                if let Some(last) = times.last_mut() {
                    *last = duration;
                }
            } else {
                times.push(duration);
            }
        }
        return Ok(times);
    }

    let mut raw: Vec<f32> = vec![0.0, duration];
    for track in clip.tracks() {
        for k in &track.translations {
            raw.push(canon_f32(dmath::clamp(k.time, 0.0, duration)));
        }
        for k in &track.rotations {
            raw.push(canon_f32(dmath::clamp(k.time, 0.0, duration)));
        }
        for k in &track.scales {
            raw.push(canon_f32(dmath::clamp(k.time, 0.0, duration)));
        }
    }
    raw.sort_by(f32::total_cmp);
    let mut times = Vec::with_capacity(raw.len());
    for t in raw {
        if times.last().is_none_or(|&prev| t > prev + 1e-7) {
            times.push(t);
        }
    }
    if let Some(&last) = times.last()
        && last < duration
    {
        if times.len() > 1 && duration - last <= 1e-7 {
            *times.last_mut().expect("non-empty") = duration;
        } else {
            times.push(duration);
        }
    }
    if times.len() > MAX_RETARGET_CLIP_SAMPLES {
        return Err(anim_err(format!(
            "RetargetAdapter::retarget_clip: union of source clip timestamps ({}) exceeds MAX_TRACK_KEYS={MAX_RETARGET_CLIP_SAMPLES}; specify sample_hz",
            times.len()
        )));
    }
    Ok(times)
}

#[derive(Clone, Debug)]
struct ParsedBoneName {
    side: BoneSide,
    tokens: Vec<String>,
}

const KNOWN_PREFIXES: &[&str] = &[
    "valvebiped.bip01_",
    "armature_",
    "armature.",
    "armature|",
    "cc_base_",
    "bip001_",
    "bip001 ",
    "bip01_",
    "bip01 ",
    "rig_",
    "rig.",
    "def_",
    "def-",
    "org_",
    "mch_",
    "jnt_",
    "joint_",
    "bone_",
    "bn_",
    "j_",
];

fn strip_known_prefixes(raw: &str) -> &str {
    let mut cur = raw.trim();
    loop {
        let lower = cur.to_ascii_lowercase();
        let mut stripped = None;
        if lower.starts_with("mixamorig") {
            let after_digits =
                cur["mixamorig".len()..].trim_start_matches(|c: char| c.is_ascii_digit());
            let rest = after_digits.trim_start_matches(['_', '-', '.', ':', ' ', '|']);
            if !rest.is_empty() {
                stripped = Some(rest);
            }
        }
        if stripped.is_none() {
            for &prefix in KNOWN_PREFIXES {
                if lower.starts_with(prefix) && cur.len() > prefix.len() {
                    let rest =
                        cur[prefix.len()..].trim_start_matches(['_', '-', '.', ':', ' ', '|']);
                    if !rest.is_empty() {
                        stripped = Some(rest);
                    }
                    break;
                }
            }
        }
        match stripped {
            Some(rest) => cur = rest,
            None => return cur,
        }
    }
}

fn tokenize_bone_name(raw: &str) -> Vec<String> {
    let cleaned = strip_known_prefixes(raw);
    let chars: Vec<char> = cleaned.chars().collect();
    let mut tokens = Vec::new();
    let mut cur = String::new();

    for (i, &ch) in chars.iter().enumerate() {
        if matches!(ch, '_' | '-' | '.' | ':' | '/' | '|' | ' ') {
            if !cur.is_empty() {
                tokens.push(core::mem::take(&mut cur));
            }
            continue;
        }
        let is_upper = ch.is_ascii_uppercase();
        let is_digit = ch.is_ascii_digit();
        if !cur.is_empty() {
            let prev = chars[i - 1];
            let prev_digit = prev.is_ascii_digit();
            let prev_lower = prev.is_ascii_lowercase();
            let next_lower = chars.get(i + 1).is_some_and(char::is_ascii_lowercase);
            let camel_split = (is_upper && prev_lower)
                || (is_upper && prev.is_ascii_uppercase() && next_lower)
                || (is_digit != prev_digit);
            if camel_split {
                tokens.push(core::mem::take(&mut cur));
            }
        }
        cur.push(ch.to_ascii_lowercase());
    }
    if !cur.is_empty() {
        tokens.push(cur);
    }
    tokens
}

fn parse_bone_name(raw: &str) -> ParsedBoneName {
    let raw_tokens = tokenize_bone_name(raw);
    let mut saw_left = false;
    let mut saw_right = false;
    for tok in &raw_tokens {
        match tok.as_str() {
            "l" | "lt" | "left" => saw_left = true,
            "r" | "rt" | "right" => saw_right = true,
            _ => {}
        }
    }

    // If a bone name contains conflicting bilateral indicators (e.g. `left_right_hand`),
    // keep `BoneSide::Center` AND retain all side tokens in `core_tokens` so it cannot
    // silently alias either side or an un-sided bone.
    let (side, core_tokens): (BoneSide, Vec<String>) = match (saw_left, saw_right) {
        (true, false) => (
            BoneSide::Left,
            raw_tokens
                .into_iter()
                .filter(|t| !matches!(t.as_str(), "l" | "lt" | "left"))
                .collect(),
        ),
        (false, true) => (
            BoneSide::Right,
            raw_tokens
                .into_iter()
                .filter(|t| !matches!(t.as_str(), "r" | "rt" | "right"))
                .collect(),
        ),
        (true, true) => (BoneSide::Center, raw_tokens),
        (false, false) => (BoneSide::Center, raw_tokens),
    };

    // Normalize common anatomical compound words and synonyms into canonical tokens.
    let mut norm = Vec::with_capacity(core_tokens.len());
    let mut i = 0usize;
    while i < core_tokens.len() {
        let t = core_tokens[i].as_str();
        let next = core_tokens.get(i + 1).map(String::as_str);
        match (t, next) {
            ("upper", Some("arm")) | ("up", Some("arm")) => {
                norm.push("upper_arm".to_string());
                i += 2;
            }
            ("lower", Some("arm")) | ("fore", Some("arm")) => {
                norm.push("forearm".to_string());
                i += 2;
            }
            ("upper", Some("leg")) | ("up", Some("leg")) => {
                norm.push("thigh".to_string());
                i += 2;
            }
            ("lower", Some("leg")) => {
                norm.push("shin".to_string());
                i += 2;
            }
            ("toe", Some("base")) => {
                norm.push("toe".to_string());
                i += 2;
            }
            ("upper", Some("chest")) => {
                norm.push("chest".to_string());
                i += 2;
            }
            _ => {
                let mapped = match t {
                    "hips" | "hip" | "pelvis" => "pelvis",
                    "upperarm" | "arm" => "upper_arm",
                    "forearm" | "lowerarm" | "elbow" => "forearm",
                    "hand" | "wrist" => "hand",
                    "thigh" | "upleg" | "upperleg" => "thigh",
                    "shin" | "calf" | "lowerleg" | "leg" | "knee" => "shin",
                    "foot" | "ankle" => "foot",
                    "toe" | "toes" | "toebase" | "ball" => "toe",
                    "clavicle" | "collar" | "shoulder" => "clavicle",
                    "chest" | "thorax" | "upperchest" => "chest",
                    other => other,
                };
                norm.push(mapped.to_string());
                i += 1;
            }
        }
    }

    ParsedBoneName { side, tokens: norm }
}

fn score_bone_pair(
    raw_src: &str,
    src: &ParsedBoneName,
    raw_tgt: &str,
    tgt: &ParsedBoneName,
) -> u32 {
    if raw_src == raw_tgt {
        return 10_000;
    }
    if raw_src.eq_ignore_ascii_case(raw_tgt) {
        return 9_000;
    }
    if src.side != tgt.side {
        return 0;
    }
    if src.tokens.is_empty() || tgt.tokens.is_empty() {
        return 0;
    }
    if src.tokens == tgt.tokens {
        return 5_000;
    }
    // Multiset token overlap (Dice coefficient scaled to 0..=2_000).
    let mut tgt_counts: BTreeMap<&str, u32> = BTreeMap::new();
    for tok in &tgt.tokens {
        *tgt_counts.entry(tok.as_str()).or_insert(0) += 1;
    }
    let mut overlap = 0u32;
    for tok in &src.tokens {
        if let Some(count) = tgt_counts.get_mut(tok.as_str())
            && *count > 0
        {
            *count -= 1;
            overlap += 1;
        }
    }
    if overlap == 0 {
        return 0;
    }
    let denom = (src.tokens.len() + tgt.tokens.len()) as u32;
    (4_000 * overlap) / denom
}
