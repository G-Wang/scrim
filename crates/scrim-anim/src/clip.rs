//! Deterministic keyframe [`AnimClip`], cursor stepping, timed markers, root-motion
//! extraction, procedural clip generators, and DoS-safe canonical binary [`AnimLibrary`].

use std::collections::BTreeMap;

use scrim_core::Error;
use scrim_math::dmath;
use scrim_math::glam::{Quat, Vec3};
use scrim_math::spatial::{
    angle_between, dot4, normalize4, quat_from_rotation_x, quat_from_rotation_y, slerp,
};

use crate::anim_err;
use crate::skeleton::{Bone, LocalPose, MAX_SKELETON_BONES, Skeleton, Trs};
use crate::types::{
    BlendCurve, LoopMode, MAX_ANIM_COORD, MAX_BONE_SCALE, MIN_BONE_SCALE, canon_f32, canon_quat,
    canon_vec3, vec3_in_range,
};

/// Maximum skeletons stored in a single [`AnimLibrary`].
pub const MAX_LIBRARY_SKELETONS: usize = 256;

/// Maximum animation clips stored in a single [`AnimLibrary`].
pub const MAX_LIBRARY_CLIPS: usize = 1024;

/// Maximum bone tracks allowed in a single [`AnimClip`].
pub const MAX_CLIP_TRACKS: usize = 256;

/// Maximum keyframes allowed in a single translation, rotation, or scale channel.
pub const MAX_TRACK_KEYS: usize = 8192;

/// Maximum timed markers allowed in a single [`AnimClip`].
pub const MAX_CLIP_MARKERS: usize = 256;

/// Maximum UTF-8 byte length for asset/bone/marker names in binary snapshots.
pub const MAX_NAME_LEN: usize = 128;

/// Minimum allowed clip duration (`s`), preventing subnormal division overflow and
/// zero-duration `LoopMode::Once` repeated completion spam.
pub const MIN_CLIP_DURATION: f32 = 1e-4;

/// Maximum timed markers collected in a single step (prevents unbounded allocations on huge speedups).
pub const MAX_ANIM_MARKERS_PER_STEP: usize = 1024;

const LIB_MAGIC: [u8; 4] = *b"SANM";
const LIB_FORMAT_VERSION: u32 = 1;

/// Single timestamped keyframe value inside a [`BoneTrack`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Keyframe<T> {
    /// Timestamp (`s`, `>= 0.0`, monotonically increasing within a channel).
    pub time: f32,
    /// Keyframe value.
    pub value: T,
}

impl<T> Keyframe<T> {
    /// Constructs a keyframe at `time` (`s`).
    #[inline]
    pub const fn new(time: f32, value: T) -> Self {
        Self { time, value }
    }
}

/// Keyframe channels targeting one bone by name inside an [`AnimClip`].
#[derive(Clone, Debug, PartialEq)]
pub struct BoneTrack {
    /// Target bone name (resolved against the entity's [`Skeleton`]).
    pub bone_name: String,
    /// Optional translation keyframes (`m`). Empty channel keeps bind pose translation.
    pub translations: Vec<Keyframe<Vec3>>,
    /// Optional unit quaternion rotation keyframes. Empty channel keeps bind pose rotation.
    pub rotations: Vec<Keyframe<Quat>>,
    /// Optional positive scale keyframes. Empty channel keeps bind pose scale.
    pub scales: Vec<Keyframe<Vec3>>,
}

impl BoneTrack {
    /// Creates an empty track targeting `bone_name`.
    pub fn new(bone_name: impl Into<String>) -> Self {
        Self {
            bone_name: bone_name.into(),
            translations: Vec::new(),
            rotations: Vec::new(),
            scales: Vec::new(),
        }
    }

    /// Builder attaching translation keyframes.
    pub fn with_translations(mut self, keys: Vec<Keyframe<Vec3>>) -> Self {
        self.translations = keys;
        self
    }

    /// Builder attaching rotation keyframes.
    pub fn with_rotations(mut self, keys: Vec<Keyframe<Quat>>) -> Self {
        self.rotations = keys;
        self
    }

    /// Builder attaching scale keyframes.
    pub fn with_scales(mut self, keys: Vec<Keyframe<Vec3>>) -> Self {
        self.scales = keys;
        self
    }

    /// Samples this track at `t` (`s`), falling back to `bind_local` for any empty channel.
    pub fn sample(&self, t: f32, bind_local: Trs) -> Trs {
        let translation =
            sample_vec3_channel(&self.translations, t).unwrap_or(bind_local.translation);
        let rotation = sample_quat_channel(&self.rotations, t).unwrap_or(bind_local.rotation);
        let scale = sample_vec3_channel(&self.scales, t).unwrap_or(bind_local.scale);
        Trs {
            translation,
            rotation,
            scale,
        }
    }
}

/// Timed semantic event marker inside an [`AnimClip`] (e.g. `"footstep_l"`, `"hit_frame"`).
#[derive(Clone, Debug, PartialEq)]
pub struct AnimMarker {
    /// Marker timestamp (`s`, in `[0.0, clip.duration]`).
    pub time: f32,
    /// Non-empty marker identifier.
    pub name: String,
}

impl AnimMarker {
    /// Creates a timed clip marker.
    pub fn new(time: f32, name: impl Into<String>) -> Self {
        Self {
            time,
            name: name.into(),
        }
    }
}

/// Validated deterministic keyframe animation clip.
#[derive(Clone, Debug, PartialEq)]
pub struct AnimClip {
    name: String,
    duration: f32,
    root_bone: Option<String>,
    tracks: Vec<BoneTrack>,
    markers: Vec<AnimMarker>,
    track_by_bone: BTreeMap<String, usize>,
}

impl AnimClip {
    /// Builds and validates a deterministic [`AnimClip`].
    pub fn new(
        name: impl Into<String>,
        duration: f32,
        root_bone: Option<String>,
        tracks: Vec<BoneTrack>,
        mut markers: Vec<AnimMarker>,
    ) -> Result<Self, Error> {
        let name = name.into();
        if name.is_empty() || name.len() > MAX_NAME_LEN {
            return Err(anim_err(format!(
                "AnimClip name length {} must be in 1..={MAX_NAME_LEN}",
                name.len()
            )));
        }
        if !duration.is_finite() || !(MIN_CLIP_DURATION..=10_000.0).contains(&duration) {
            return Err(anim_err(format!(
                "AnimClip `{name}` duration={duration} must be finite and in [{MIN_CLIP_DURATION}, 10000.0]"
            )));
        }
        if tracks.len() > MAX_CLIP_TRACKS {
            return Err(anim_err(format!(
                "AnimClip `{name}` track count {} exceeds maximum {MAX_CLIP_TRACKS}",
                tracks.len()
            )));
        }
        if markers.len() > MAX_CLIP_MARKERS {
            return Err(anim_err(format!(
                "AnimClip `{name}` marker count {} exceeds maximum {MAX_CLIP_MARKERS}",
                markers.len()
            )));
        }
        if let Some(ref rb) = root_bone
            && (rb.is_empty() || rb.len() > MAX_NAME_LEN)
        {
            return Err(anim_err(format!(
                "AnimClip `{name}` root_bone name length must be in 1..={MAX_NAME_LEN}"
            )));
        }

        let mut clean_tracks = Vec::with_capacity(tracks.len());
        let mut track_by_bone = BTreeMap::new();

        for (ti, tr) in tracks.into_iter().enumerate() {
            if tr.bone_name.is_empty() || tr.bone_name.len() > MAX_NAME_LEN {
                return Err(anim_err(format!(
                    "AnimClip `{name}` track[{ti}] bone_name length must be in 1..={MAX_NAME_LEN}"
                )));
            }
            if track_by_bone.contains_key(&tr.bone_name) {
                return Err(anim_err(format!(
                    "AnimClip `{name}` has duplicate track for bone `{}`",
                    tr.bone_name
                )));
            }
            let translations = validate_vec3_keys(
                &tr.translations,
                duration,
                -MAX_ANIM_COORD,
                MAX_ANIM_COORD,
                &format!("AnimClip `{name}` track `{}` translations", tr.bone_name),
            )?;
            let rotations = validate_quat_keys(
                &tr.rotations,
                duration,
                &format!("AnimClip `{name}` track `{}` rotations", tr.bone_name),
            )?;
            let scales = validate_vec3_keys(
                &tr.scales,
                duration,
                MIN_BONE_SCALE,
                MAX_BONE_SCALE,
                &format!("AnimClip `{name}` track `{}` scales", tr.bone_name),
            )?;
            track_by_bone.insert(tr.bone_name.clone(), ti);
            clean_tracks.push(BoneTrack {
                bone_name: tr.bone_name,
                translations,
                rotations,
                scales,
            });
        }

        for (mi, m) in markers.iter_mut().enumerate() {
            if m.name.is_empty() || m.name.len() > MAX_NAME_LEN {
                return Err(anim_err(format!(
                    "AnimClip `{name}` marker[{mi}] name length must be in 1..={MAX_NAME_LEN}"
                )));
            }
            if !m.time.is_finite() || m.time < 0.0 || m.time > duration + 1e-5 {
                return Err(anim_err(format!(
                    "AnimClip `{name}` marker `{}` time={} must be in [0.0, {duration}]",
                    m.name, m.time
                )));
            }
            m.time = canon_f32(dmath::clamp(m.time, 0.0, duration));
        }
        markers.sort_by(|a, b| a.time.total_cmp(&b.time).then_with(|| a.name.cmp(&b.name)));

        Ok(Self {
            name,
            duration: canon_f32(duration),
            root_bone,
            tracks: clean_tracks,
            markers,
            track_by_bone,
        })
    }

    /// Clip name.
    #[inline]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Clip duration (`s`, `>= 0.0`).
    #[inline]
    pub fn duration(&self) -> f32 {
        self.duration
    }

    /// Optional root-motion bone name.
    #[inline]
    pub fn root_bone(&self) -> Option<&str> {
        self.root_bone.as_deref()
    }

    /// Slice of bone tracks.
    #[inline]
    pub fn tracks(&self) -> &[BoneTrack] {
        &self.tracks
    }

    /// Sorted slice of timed event markers.
    #[inline]
    pub fn markers(&self) -> &[AnimMarker] {
        &self.markers
    }

    /// Looks up a track by bone name.
    #[inline]
    pub fn track_for_bone(&self, bone_name: &str) -> Option<&BoneTrack> {
        self.track_by_bone.get(bone_name).map(|&i| &self.tracks[i])
    }

    /// Samples this clip at `sample_time` into `out` (sized to `skeleton.bone_count()`).
    ///
    /// When `strip_root_xz == true` and `self.root_bone` is set, the root bone's XZ translation
    /// is reset to its bind-pose XZ (preserving vertical Y bob) so applying `root_motion_delta`
    /// to `Transform::translation` does not double-translate the skeleton.
    pub fn sample_into(
        &self,
        skeleton: &Skeleton,
        sample_time: f32,
        strip_root_xz: bool,
        out: &mut LocalPose,
    ) {
        let bones = skeleton.bones();
        out.bones.resize(bones.len(), Trs::IDENTITY);
        for (i, b) in bones.iter().enumerate() {
            out.bones[i] = b.bind_local;
        }
        for tr in &self.tracks {
            let Some(bi) = skeleton.bone_index(&tr.bone_name) else {
                continue;
            };
            let bind = bones[bi].bind_local;
            let mut s = tr.sample(sample_time, bind);
            if strip_root_xz && self.root_bone.as_deref() == Some(tr.bone_name.as_str()) {
                s.translation.x = bind.translation.x;
                s.translation.z = bind.translation.z;
            }
            out.bones[bi] = s;
        }
    }

    /// Returns `true` if any keyframe on any track targeting a bone in `skeleton` differs from
    /// that bone's bind pose by more than `2.0 * eps` (inspects all keyframes directly with
    /// zero sampling blind spots and zero heap allocation).
    pub fn has_non_bind_motion(&self, skeleton: &Skeleton, eps: f32) -> bool {
        let thresh = eps * 2.0;
        let bones = skeleton.bones();
        for tr in &self.tracks {
            let Some(bi) = skeleton.bone_index(&tr.bone_name) else {
                continue;
            };
            let bind = bones[bi].bind_local;
            for k in &tr.translations {
                let d = k.value - bind.translation;
                if (d.x * d.x + d.y * d.y + d.z * d.z).sqrt() > thresh {
                    return true;
                }
            }
            for k in &tr.rotations {
                if angle_between(k.value, bind.rotation) > thresh {
                    return true;
                }
            }
            for k in &tr.scales {
                let d = k.value - bind.scale;
                if (d.x * d.x + d.y * d.y + d.z * d.z).sqrt() > thresh {
                    return true;
                }
            }
        }
        false
    }

    /// Extracts exact root-motion displacement (`m`) along `root_bone` across one playback step,
    /// handling loop wrap-around seams seamlessly.
    pub fn root_motion_delta(&self, step: CursorStep) -> Vec3 {
        let Some(ref rb) = self.root_bone else {
            return Vec3::ZERO;
        };
        let Some(tr) = self.track_for_bone(rb) else {
            return Vec3::ZERO;
        };
        if tr.translations.len() < 2 {
            return Vec3::ZERO;
        }
        let p_prev =
            sample_vec3_channel(&tr.translations, step.prev_sample_time).unwrap_or(Vec3::ZERO);
        let p_curr = sample_vec3_channel(&tr.translations, step.sample_time).unwrap_or(Vec3::ZERO);
        if step.wraps == 0 {
            return p_curr - p_prev;
        }
        let p0 = sample_vec3_channel(&tr.translations, 0.0).unwrap_or(Vec3::ZERO);
        let p1 = sample_vec3_channel(&tr.translations, self.duration).unwrap_or(Vec3::ZERO);
        if step.wraps > 0 {
            let full = (step.wraps - 1) as f32;
            (p1 - p_prev) + (p1 - p0) * full + (p_curr - p0)
        } else {
            let full = (step.wraps.unsigned_abs() - 1) as f32;
            (p0 - p_prev) + (p0 - p1) * full + (p_curr - p1)
        }
    }

    /// Clean-room procedural walk cycle for [`Skeleton::humanoid_biped`]: sinusoidal leg & arm
    /// swing, knee bend on lift, subtle pelvis bob, linear `+Z` root motion (`stride_m`), and
    /// `"footstep_l"` / `"footstep_r"` markers.
    pub fn procedural_walk_cycle(
        name: impl Into<String>,
        duration: f32,
        stride_m: f32,
        swing_rad: f32,
    ) -> Result<Self, Error> {
        let steps = 16usize;
        let mut root_t = Vec::with_capacity(steps + 1);
        let mut pelvis_t = Vec::with_capacity(steps + 1);
        let mut chest_r = Vec::with_capacity(steps + 1);
        let mut thigh_l_r = Vec::with_capacity(steps + 1);
        let mut shin_l_r = Vec::with_capacity(steps + 1);
        let mut thigh_r_r = Vec::with_capacity(steps + 1);
        let mut shin_r_r = Vec::with_capacity(steps + 1);
        let mut arm_l_r = Vec::with_capacity(steps + 1);
        let mut arm_r_r = Vec::with_capacity(steps + 1);

        let tau = 2.0 * std::f32::consts::PI;
        for i in 0..=steps {
            let u = (i as f32) / (steps as f32);
            let t = u * duration;
            let phase = u * tau;
            let s = dmath::sin(phase);
            let c2 = dmath::cos(2.0 * phase);

            // Smooth forward root motion along +Z.
            root_t.push(Keyframe::new(t, Vec3::new(0.0, 0.0, u * stride_m)));
            // Subtle vertical pelvis bob (2 peaks per cycle).
            pelvis_t.push(Keyframe::new(t, Vec3::new(0.0, 0.95 + 0.025 * (-c2), 0.0)));
            // Counter-rotation of chest around +Y.
            chest_r.push(Keyframe::new(t, quat_from_rotation_y(-0.12 * s)));

            // Left leg swings forward when s > 0, knee bends during swing phase.
            let l_hip = -swing_rad * s;
            let l_knee = dmath::max(0.0, s) * (swing_rad * 1.15);
            thigh_l_r.push(Keyframe::new(t, quat_from_rotation_x(l_hip)));
            shin_l_r.push(Keyframe::new(t, quat_from_rotation_x(l_knee)));

            // Right leg 180 degrees out of phase.
            let r_hip = swing_rad * s;
            let r_knee = dmath::max(0.0, -s) * (swing_rad * 1.15);
            thigh_r_r.push(Keyframe::new(t, quat_from_rotation_x(r_hip)));
            shin_r_r.push(Keyframe::new(t, quat_from_rotation_x(r_knee)));

            // Arms swing opposite to legs.
            arm_l_r.push(Keyframe::new(t, quat_from_rotation_x(swing_rad * 0.65 * s)));
            arm_r_r.push(Keyframe::new(
                t,
                quat_from_rotation_x(-swing_rad * 0.65 * s),
            ));
        }

        let tracks = vec![
            BoneTrack::new("root").with_translations(root_t),
            BoneTrack::new("pelvis").with_translations(pelvis_t),
            BoneTrack::new("chest").with_rotations(chest_r),
            BoneTrack::new("thigh_l").with_rotations(thigh_l_r),
            BoneTrack::new("shin_l").with_rotations(shin_l_r),
            BoneTrack::new("thigh_r").with_rotations(thigh_r_r),
            BoneTrack::new("shin_r").with_rotations(shin_r_r),
            BoneTrack::new("upper_arm_l").with_rotations(arm_l_r),
            BoneTrack::new("upper_arm_r").with_rotations(arm_r_r),
        ];
        let markers = vec![
            AnimMarker::new(duration * 0.25, "footstep_r"),
            AnimMarker::new(duration * 0.75, "footstep_l"),
        ];
        Self::new(name, duration, Some("root".to_string()), tracks, markers)
    }

    /// Clean-room procedural breathing idle clip for [`Skeleton::humanoid_biped`].
    ///
    /// Pelvis vertical breath (`sin`) and chest pitch sway (`cos`) are placed in 90-degree
    /// quadrature so the clip loops smoothly without ever collapsing simultaneously onto bind pose.
    pub fn procedural_idle(name: impl Into<String>, duration: f32) -> Result<Self, Error> {
        let steps = 12usize;
        let mut chest_r = Vec::with_capacity(steps + 1);
        let mut pelvis_t = Vec::with_capacity(steps + 1);
        let tau = 2.0 * std::f32::consts::PI;
        for i in 0..=steps {
            let u = (i as f32) / (steps as f32);
            let t = u * duration;
            let phase = u * tau;
            let s = dmath::sin(phase);
            let c = dmath::cos(phase);
            chest_r.push(Keyframe::new(t, quat_from_rotation_x(0.04 * c)));
            pelvis_t.push(Keyframe::new(t, Vec3::new(0.0, 0.95 + 0.01 * s, 0.0)));
        }
        Self::new(
            name,
            duration,
            None,
            vec![
                BoneTrack::new("pelvis").with_translations(pelvis_t),
                BoneTrack::new("chest").with_rotations(chest_r),
            ],
            Vec::new(),
        )
    }
}

/// Result of advancing a playback cursor by `delta_t` under a [`LoopMode`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CursorStep {
    /// Stored cursor value after stepping (`[0, duration]` for `Once`/`Loop`, `[0, 2*duration)` for `PingPong`).
    pub new_cursor: f32,
    /// Previous folded sample time inside `[0, duration]`.
    pub prev_sample_time: f32,
    /// New folded sample time inside `[0, duration]`.
    pub sample_time: f32,
    /// Signed loop wrap count (`> 0` forward wraps, `< 0` backward wraps, `0` no wrap; always `0` for `Once`/`PingPong`).
    pub wraps: i32,
    /// `true` iff a `LoopMode::Once` clip crossed its terminal boundary on this step.
    pub finished: bool,
}

/// Evaluates a transition blend curve at normalized `u in [0.0, 1.0]`.
#[inline]
pub fn eval_blend_curve(curve: BlendCurve, u: f32) -> f32 {
    let t = dmath::clamp(u, 0.0, 1.0);
    match curve {
        BlendCurve::Linear => t,
        BlendCurve::Smoothstep => t * t * (3.0 - 2.0 * t),
        BlendCurve::Inertial => t * t * t * (t * (6.0 * t - 15.0) + 10.0),
    }
}

/// Largest `f32` strictly less than positive finite `x` (bit-exact across architectures).
#[inline]
fn prev_f32(x: f32) -> f32 {
    if x > 0.0 && x.is_finite() {
        f32::from_bits(x.to_bits() - 1)
    } else {
        0.0
    }
}

#[inline]
fn fold_ping_pong_f64(x: f64, d: f64) -> f32 {
    let period = 2.0 * d;
    let k = (x / period).floor();
    let p = dmath::clamp_f64(x - k * period, 0.0, period);
    let folded = if p <= d { p } else { period - p };
    canon_f32(dmath::clamp(folded as f32, 0.0, d as f32))
}

/// Folds a stored cursor time into `[0.0, duration]` for sampling.
#[inline]
pub fn fold_sample_time(cursor: f32, duration: f32, mode: LoopMode) -> f32 {
    if !duration.is_finite() || duration < MIN_CLIP_DURATION || !cursor.is_finite() {
        return 0.0;
    }
    match mode {
        LoopMode::Once => canon_f32(dmath::clamp(cursor, 0.0, duration)),
        LoopMode::Loop => {
            let d = duration as f64;
            let c = cursor as f64;
            let k = (c / d).floor();
            let mut w = dmath::clamp((c - k * d) as f32, 0.0, duration);
            if w >= duration {
                w = prev_f32(duration);
            }
            canon_f32(w)
        }
        LoopMode::PingPong => fold_ping_pong_f64(cursor as f64, duration as f64),
    }
}

/// Deterministically advances a clip cursor by `delta_t` in `f64` without platform `fmod`.
///
/// Guarantees strict half-open storage `[0, duration)` for `LoopMode::Loop` and
/// `[0, 2 * duration)` for `LoopMode::PingPong`, preventing reverse-wrap boundary drift.
pub fn advance_cursor(cur: f32, delta_t: f32, duration: f32, mode: LoopMode) -> CursorStep {
    if !duration.is_finite()
        || duration < MIN_CLIP_DURATION
        || !cur.is_finite()
        || !delta_t.is_finite()
    {
        return CursorStep {
            new_cursor: 0.0,
            prev_sample_time: 0.0,
            sample_time: 0.0,
            wraps: 0,
            finished: false,
        };
    }
    let prev_sample_time = fold_sample_time(cur, duration, mode);
    if delta_t == 0.0 {
        return CursorStep {
            new_cursor: canon_f32(cur),
            prev_sample_time,
            sample_time: prev_sample_time,
            wraps: 0,
            finished: false,
        };
    }

    match mode {
        LoopMode::Once => {
            let raw = cur as f64 + delta_t as f64;
            let clamped = dmath::clamp(raw as f32, 0.0, duration);
            let finished = (delta_t > 0.0 && cur < duration && raw >= duration as f64)
                || (delta_t < 0.0 && cur > 0.0 && raw <= 0.0);
            CursorStep {
                new_cursor: canon_f32(clamped),
                prev_sample_time,
                sample_time: canon_f32(clamped),
                wraps: 0,
                finished,
            }
        }
        LoopMode::Loop => {
            let d = duration as f64;
            let prev_k = (cur as f64 / d).floor();
            let raw = cur as f64 + delta_t as f64;
            let new_k = (raw / d).floor();
            let wraps = dmath::clamp_f64(new_k - prev_k, i32::MIN as f64, i32::MAX as f64) as i32;
            let mut wrapped = dmath::clamp((raw - new_k * d) as f32, 0.0, duration);
            if wrapped >= duration {
                wrapped = prev_f32(duration);
            }
            let wrapped = canon_f32(wrapped);
            CursorStep {
                new_cursor: wrapped,
                prev_sample_time,
                sample_time: wrapped,
                wraps,
                finished: false,
            }
        }
        LoopMode::PingPong => {
            let d = duration as f64;
            let period = 2.0 * d;
            let raw = cur as f64 + delta_t as f64;
            let k = (raw / period).floor();
            let period_f32 = 2.0 * duration;
            let mut wrapped = dmath::clamp((raw - k * period) as f32, 0.0, period_f32);
            if wrapped >= period_f32 {
                wrapped = prev_f32(period_f32);
            }
            let wrapped = canon_f32(wrapped);
            let sample_time = fold_ping_pong_f64(wrapped as f64, d);
            CursorStep {
                new_cursor: wrapped,
                prev_sample_time,
                sample_time,
                wraps: 0,
                finished: false,
            }
        }
    }
}

/// Collects indices of all [`AnimMarker`]s crossed during `step` in deterministic firing order,
/// handling multi-wrap `Loop` and multi-leg `PingPong` steps without stalling or silently dropping
/// intermediate cycles (capped at [`MAX_ANIM_MARKERS_PER_STEP`]).
pub fn collect_crossed_markers(
    clip: &AnimClip,
    cur_before: f32,
    delta_t: f32,
    mode: LoopMode,
    step: CursorStep,
    out: &mut Vec<usize>,
) {
    out.clear();
    if clip.markers.is_empty()
        || delta_t == 0.0
        || !delta_t.is_finite()
        || !cur_before.is_finite()
        || clip.duration < MIN_CLIP_DURATION
    {
        return;
    }

    let push_forward = |lo: f32, hi: f32, include_lo: bool, out: &mut Vec<usize>| {
        for (i, m) in clip.markers.iter().enumerate() {
            if out.len() >= MAX_ANIM_MARKERS_PER_STEP {
                return;
            }
            let after_lo = if include_lo {
                m.time >= lo
            } else {
                m.time > lo
            };
            if after_lo && m.time <= hi {
                out.push(i);
            }
        }
    };
    let push_backward = |lo: f32, hi: f32, include_hi: bool, out: &mut Vec<usize>| {
        for (i, m) in clip.markers.iter().enumerate().rev() {
            if out.len() >= MAX_ANIM_MARKERS_PER_STEP {
                return;
            }
            let before_hi = if include_hi {
                m.time <= hi
            } else {
                m.time < hi
            };
            if m.time >= lo && before_hi {
                out.push(i);
            }
        }
    };

    match mode {
        LoopMode::Once => {
            if delta_t > 0.0 {
                push_forward(step.prev_sample_time, step.sample_time, false, out);
            } else {
                push_backward(step.sample_time, step.prev_sample_time, false, out);
            }
        }
        LoopMode::Loop => {
            if step.wraps == 0 {
                if delta_t > 0.0 {
                    push_forward(step.prev_sample_time, step.sample_time, false, out);
                } else {
                    push_backward(step.sample_time, step.prev_sample_time, false, out);
                }
            } else if step.wraps > 0 {
                push_forward(step.prev_sample_time, clip.duration, false, out);
                let full_cycles = (step.wraps - 1) as usize;
                for _ in 0..full_cycles {
                    if out.len() >= MAX_ANIM_MARKERS_PER_STEP {
                        break;
                    }
                    push_forward(0.0, clip.duration, true, out);
                }
                push_forward(0.0, step.sample_time, true, out);
            } else {
                push_backward(0.0, step.prev_sample_time, false, out);
                let full_cycles = (step.wraps.unsigned_abs() - 1) as usize;
                for _ in 0..full_cycles {
                    if out.len() >= MAX_ANIM_MARKERS_PER_STEP {
                        break;
                    }
                    push_backward(0.0, clip.duration, true, out);
                }
                push_backward(step.sample_time, clip.duration, true, out);
            }
        }
        LoopMode::PingPong => {
            // Advance strictly across integer bounce legs in `f64` so rounding can never stall.
            let d = clip.duration as f64;
            let mut a = cur_before as f64;
            let target = a + delta_t as f64;
            if (a / d).abs() > 1e12 || (target / d).abs() > 1e12 {
                return;
            }
            let dir = if delta_t > 0.0 { 1.0 } else { -1.0 };
            let mut leg = (a / d).floor() as i64;
            if dir > 0.0 {
                while ((leg + 1) as f64) * d <= a {
                    leg += 1;
                }
            } else {
                while (leg as f64) * d >= a {
                    leg -= 1;
                }
            }

            let max_legs = MAX_ANIM_MARKERS_PER_STEP;
            for _ in 0..max_legs {
                if out.len() >= MAX_ANIM_MARKERS_PER_STEP {
                    break;
                }
                let boundary = if dir > 0.0 {
                    ((leg + 1) as f64) * d
                } else {
                    (leg as f64) * d
                };
                let (next, reached_target) = if dir > 0.0 {
                    if target <= boundary {
                        (target, true)
                    } else {
                        (boundary, false)
                    }
                } else if target >= boundary {
                    (target, true)
                } else {
                    (boundary, false)
                };

                let sa = fold_ping_pong_f64(a, d);
                let sb = fold_ping_pong_f64(next, d);
                if sb > sa {
                    push_forward(sa, sb, false, out);
                } else if sb < sa {
                    push_backward(sb, sa, false, out);
                }

                if reached_target {
                    break;
                }
                a = next;
                leg += if dir > 0.0 { 1 } else { -1 };
            }
        }
    }
}

fn validate_vec3_keys(
    keys: &[Keyframe<Vec3>],
    duration: f32,
    lo: f32,
    hi: f32,
    label: &str,
) -> Result<Vec<Keyframe<Vec3>>, Error> {
    if keys.len() > MAX_TRACK_KEYS {
        return Err(anim_err(format!(
            "{label}: keyframe count {} exceeds maximum {MAX_TRACK_KEYS}",
            keys.len()
        )));
    }
    let mut out = Vec::with_capacity(keys.len());
    let mut prev_t = -1.0_f32;
    for (i, k) in keys.iter().enumerate() {
        if !k.time.is_finite() || k.time < 0.0 || k.time > duration + 1e-4 {
            return Err(anim_err(format!(
                "{label}[{i}]: time={} must be in [0.0, {duration}]",
                k.time
            )));
        }
        if k.time < prev_t {
            return Err(anim_err(format!(
                "{label}[{i}]: non-monotonic timestamp {} < {prev_t}",
                k.time
            )));
        }
        if !vec3_in_range(k.value, lo, hi) {
            return Err(anim_err(format!(
                "{label}[{i}]: value={:?} out of range [{lo}, {hi}]",
                k.value
            )));
        }
        prev_t = k.time;
        out.push(Keyframe::new(
            canon_f32(dmath::clamp(k.time, 0.0, duration)),
            canon_vec3(k.value),
        ));
    }
    Ok(out)
}

fn validate_quat_keys(
    keys: &[Keyframe<Quat>],
    duration: f32,
    label: &str,
) -> Result<Vec<Keyframe<Quat>>, Error> {
    if keys.len() > MAX_TRACK_KEYS {
        return Err(anim_err(format!(
            "{label}: keyframe count {} exceeds maximum {MAX_TRACK_KEYS}",
            keys.len()
        )));
    }
    let mut out = Vec::with_capacity(keys.len());
    let mut prev_t = -1.0_f32;
    for (i, k) in keys.iter().enumerate() {
        if !k.time.is_finite() || k.time < 0.0 || k.time > duration + 1e-4 {
            return Err(anim_err(format!(
                "{label}[{i}]: time={} must be in [0.0, {duration}]",
                k.time
            )));
        }
        if k.time < prev_t {
            return Err(anim_err(format!(
                "{label}[{i}]: non-monotonic timestamp {} < {prev_t}",
                k.time
            )));
        }
        let q = k.value;
        if !q.x.is_finite() || !q.y.is_finite() || !q.z.is_finite() || !q.w.is_finite() {
            return Err(anim_err(format!("{label}[{i}]: quaternion must be finite")));
        }
        let l2 = dot4(q, q);
        if !l2.is_finite() || l2 < 1e-6 {
            return Err(anim_err(format!(
                "{label}[{i}]: quaternion has degenerate zero length"
            )));
        }
        prev_t = k.time;
        let unit = if (l2 - 1.0).abs() <= 2e-6 {
            q
        } else {
            normalize4(q)
        };
        out.push(Keyframe::new(
            canon_f32(dmath::clamp(k.time, 0.0, duration)),
            canon_quat(unit),
        ));
    }
    Ok(out)
}

fn sample_vec3_channel(keys: &[Keyframe<Vec3>], t: f32) -> Option<Vec3> {
    let n = keys.len();
    if n == 0 {
        return None;
    }
    if n == 1 || t < keys[0].time {
        return Some(keys[0].value);
    }
    if t >= keys[n - 1].time {
        return Some(keys[n - 1].value);
    }
    let idx = keys.partition_point(|k| k.time <= t);
    let i0 = idx.saturating_sub(1);
    let i1 = idx.min(n - 1);
    let k0 = keys[i0];
    let k1 = keys[i1];
    let span = k1.time - k0.time;
    if span <= 1e-7 {
        return Some(k1.value);
    }
    let u = dmath::clamp((t - k0.time) / span, 0.0, 1.0);
    let s = 1.0 - u;
    Some(Vec3::new(
        k0.value.x * s + k1.value.x * u,
        k0.value.y * s + k1.value.y * u,
        k0.value.z * s + k1.value.z * u,
    ))
}

fn sample_quat_channel(keys: &[Keyframe<Quat>], t: f32) -> Option<Quat> {
    let n = keys.len();
    if n == 0 {
        return None;
    }
    if n == 1 || t < keys[0].time {
        return Some(keys[0].value);
    }
    if t >= keys[n - 1].time {
        return Some(keys[n - 1].value);
    }
    let idx = keys.partition_point(|k| k.time <= t);
    let i0 = idx.saturating_sub(1);
    let i1 = idx.min(n - 1);
    let k0 = keys[i0];
    let k1 = keys[i1];
    let span = k1.time - k0.time;
    if span <= 1e-7 {
        return Some(k1.value);
    }
    let u = dmath::clamp((t - k0.time) / span, 0.0, 1.0);
    Some(slerp(k0.value, k1.value, u))
}

/// Snapshot-persisted opaque `"anim::library"` asset store holding deterministic
/// [`Skeleton`]s and [`AnimClip`]s.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct AnimLibrary {
    skeletons: BTreeMap<String, Skeleton>,
    clips: BTreeMap<String, AnimClip>,
    version: u64,
}

impl AnimLibrary {
    /// Creates an empty [`AnimLibrary`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Monotonic library revision counter incremented on mutation.
    #[inline]
    pub fn version(&self) -> u64 {
        self.version
    }

    /// Inserts or replaces a validated [`Skeleton`].
    pub fn add_skeleton(&mut self, skeleton: Skeleton) -> Result<&mut Self, Error> {
        if !self.skeletons.contains_key(skeleton.name())
            && self.skeletons.len() >= MAX_LIBRARY_SKELETONS
        {
            return Err(anim_err(format!(
                "AnimLibrary skeleton count exceeds maximum {MAX_LIBRARY_SKELETONS}"
            )));
        }
        self.skeletons.insert(skeleton.name().to_string(), skeleton);
        self.bump_version();
        Ok(self)
    }

    /// Inserts or replaces a validated [`AnimClip`].
    pub fn add_clip(&mut self, clip: AnimClip) -> Result<&mut Self, Error> {
        if !self.clips.contains_key(clip.name()) && self.clips.len() >= MAX_LIBRARY_CLIPS {
            return Err(anim_err(format!(
                "AnimLibrary clip count exceeds maximum {MAX_LIBRARY_CLIPS}"
            )));
        }
        self.clips.insert(clip.name().to_string(), clip);
        self.bump_version();
        Ok(self)
    }

    /// Looks up a registered [`Skeleton`] by name.
    #[inline]
    pub fn skeleton(&self, name: &str) -> Option<&Skeleton> {
        self.skeletons.get(name)
    }

    /// Looks up a registered [`AnimClip`] by name.
    #[inline]
    pub fn clip(&self, name: &str) -> Option<&AnimClip> {
        self.clips.get(name)
    }

    /// Number of registered skeletons.
    #[inline]
    pub fn skeleton_count(&self) -> usize {
        self.skeletons.len()
    }

    /// Number of registered clips.
    #[inline]
    pub fn clip_count(&self) -> usize {
        self.clips.len()
    }

    /// Replaces this library with `other`, guaranteeing a strictly incremented version.
    pub fn replace(&mut self, other: Self) {
        let next_ver = self.version.wrapping_add(1).max(1);
        *self = other;
        self.version = next_ver;
    }

    fn bump_version(&mut self) {
        self.version = self.version.wrapping_add(1).max(1);
    }

    /// Encodes the full [`AnimLibrary`] into canonical little-endian bytes for snapshots/hashing.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(256);
        out.extend_from_slice(&LIB_MAGIC);
        out.extend_from_slice(&LIB_FORMAT_VERSION.to_le_bytes());
        out.extend_from_slice(&self.version.to_le_bytes());
        out.extend_from_slice(&(self.skeletons.len() as u32).to_le_bytes());
        out.extend_from_slice(&(self.clips.len() as u32).to_le_bytes());

        for skel in self.skeletons.values() {
            put_str(&mut out, skel.name());
            out.extend_from_slice(&(skel.bones().len() as u16).to_le_bytes());
            for b in skel.bones() {
                put_str(&mut out, &b.name);
                let parent_raw = b.parent.unwrap_or(u16::MAX);
                out.extend_from_slice(&parent_raw.to_le_bytes());
                put_trs(&mut out, b.bind_local);
            }
        }

        for clip in self.clips.values() {
            put_str(&mut out, &clip.name);
            put_f32(&mut out, clip.duration);
            match &clip.root_bone {
                None => out.push(0),
                Some(rb) => {
                    out.push(1);
                    put_str(&mut out, rb);
                }
            }
            out.extend_from_slice(&(clip.tracks.len() as u16).to_le_bytes());
            for tr in &clip.tracks {
                put_str(&mut out, &tr.bone_name);
                out.extend_from_slice(&(tr.translations.len() as u32).to_le_bytes());
                for k in &tr.translations {
                    put_f32(&mut out, k.time);
                    put_vec3(&mut out, k.value);
                }
                out.extend_from_slice(&(tr.rotations.len() as u32).to_le_bytes());
                for k in &tr.rotations {
                    put_f32(&mut out, k.time);
                    put_quat(&mut out, k.value);
                }
                out.extend_from_slice(&(tr.scales.len() as u32).to_le_bytes());
                for k in &tr.scales {
                    put_f32(&mut out, k.time);
                    put_vec3(&mut out, k.value);
                }
            }
            out.extend_from_slice(&(clip.markers.len() as u16).to_le_bytes());
            for m in &clip.markers {
                put_f32(&mut out, m.time);
                put_str(&mut out, &m.name);
            }
        }
        out
    }

    /// Decodes an [`AnimLibrary`] strictly from canonical bytes (DoS-safe, rejecting malformed
    /// or truncated payloads with `E-SNAPSHOT` BEFORE allocating).
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, Error> {
        let mut cur = bytes;
        let magic = take_bytes(&mut cur, 4)?;
        if magic != LIB_MAGIC {
            return Err(Error::snapshot(format!(
                "AnimLibrary snapshot bad magic {magic:?}"
            )));
        }
        let fmt_ver = take_u32(&mut cur)?;
        if fmt_ver != LIB_FORMAT_VERSION {
            return Err(Error::snapshot(format!(
                "AnimLibrary snapshot unsupported format version {fmt_ver}"
            )));
        }
        let version = take_u64(&mut cur)?;
        let skel_count = take_u32(&mut cur)? as usize;
        let clip_count = take_u32(&mut cur)? as usize;

        if skel_count > MAX_LIBRARY_SKELETONS {
            return Err(Error::snapshot(format!(
                "AnimLibrary snapshot skeleton count {skel_count} exceeds {MAX_LIBRARY_SKELETONS}"
            )));
        }
        if clip_count > MAX_LIBRARY_CLIPS {
            return Err(Error::snapshot(format!(
                "AnimLibrary snapshot clip count {clip_count} exceeds {MAX_LIBRARY_CLIPS}"
            )));
        }
        // Pre-validate minimum remaining bytes before allocating.
        let min_bytes = skel_count
            .saturating_mul(4)
            .saturating_add(clip_count.saturating_mul(9));
        if cur.len() < min_bytes {
            return Err(Error::snapshot(format!(
                "AnimLibrary snapshot truncated: {} bytes remaining, need >= {min_bytes}",
                cur.len()
            )));
        }

        let mut skeletons = BTreeMap::new();
        for _ in 0..skel_count {
            let name = take_str(&mut cur)?;
            let bone_count = take_u16(&mut cur)? as usize;
            if bone_count == 0 || bone_count > MAX_SKELETON_BONES {
                return Err(Error::snapshot(format!(
                    "AnimLibrary snapshot skeleton `{name}` bone count {bone_count} out of bounds"
                )));
            }
            // Each bone requires at least 2 (name len) + 1 (name) + 2 (parent) + 40 (TRS) = 45 bytes.
            if cur.len() < bone_count.saturating_mul(45) {
                return Err(Error::snapshot(format!(
                    "AnimLibrary snapshot truncated inside skeleton `{name}`"
                )));
            }
            let mut bones = Vec::with_capacity(bone_count);
            for _ in 0..bone_count {
                let bname = take_str(&mut cur)?;
                let parent_raw = take_u16(&mut cur)?;
                let parent = if parent_raw == u16::MAX {
                    None
                } else {
                    Some(parent_raw)
                };
                let bind_local = take_trs(&mut cur)?;
                bones.push(Bone::new(bname, parent, bind_local));
            }
            let skel = Skeleton::new(name, bones).map_err(|e| Error::snapshot(e.message))?;
            if skeletons.contains_key(skel.name()) {
                return Err(Error::snapshot(format!(
                    "AnimLibrary snapshot contains duplicate skeleton `{}`",
                    skel.name()
                )));
            }
            skeletons.insert(skel.name().to_string(), skel);
        }

        let mut clips = BTreeMap::new();
        for _ in 0..clip_count {
            let cname = take_str(&mut cur)?;
            let duration = take_f32(&mut cur)?;
            let has_root = take_bytes(&mut cur, 1)?[0];
            let root_bone = match has_root {
                0 => None,
                1 => Some(take_str(&mut cur)?),
                other => {
                    return Err(Error::snapshot(format!(
                        "AnimLibrary snapshot invalid root_bone tag {other}"
                    )));
                }
            };
            let track_count = take_u16(&mut cur)? as usize;
            if track_count > MAX_CLIP_TRACKS {
                return Err(Error::snapshot(format!(
                    "AnimLibrary snapshot clip `{cname}` track count {track_count} exceeds {MAX_CLIP_TRACKS}"
                )));
            }
            if cur.len() < track_count.saturating_mul(14) {
                return Err(Error::snapshot(format!(
                    "AnimLibrary snapshot truncated inside clip `{cname}` tracks"
                )));
            }
            let mut tracks = Vec::with_capacity(track_count);
            for _ in 0..track_count {
                let bname = take_str(&mut cur)?;
                let t_len = take_u32(&mut cur)? as usize;
                if t_len > MAX_TRACK_KEYS || cur.len() < t_len.saturating_mul(16) {
                    return Err(Error::snapshot(format!(
                        "AnimLibrary snapshot invalid/truncated translation keys ({t_len}) in `{cname}`"
                    )));
                }
                let mut translations = Vec::with_capacity(t_len);
                for _ in 0..t_len {
                    let time = take_f32(&mut cur)?;
                    let val = take_vec3(&mut cur)?;
                    translations.push(Keyframe::new(time, val));
                }
                let r_len = take_u32(&mut cur)? as usize;
                if r_len > MAX_TRACK_KEYS || cur.len() < r_len.saturating_mul(20) {
                    return Err(Error::snapshot(format!(
                        "AnimLibrary snapshot invalid/truncated rotation keys ({r_len}) in `{cname}`"
                    )));
                }
                let mut rotations = Vec::with_capacity(r_len);
                for _ in 0..r_len {
                    let time = take_f32(&mut cur)?;
                    let val = take_quat(&mut cur)?;
                    rotations.push(Keyframe::new(time, val));
                }
                let s_len = take_u32(&mut cur)? as usize;
                if s_len > MAX_TRACK_KEYS || cur.len() < s_len.saturating_mul(16) {
                    return Err(Error::snapshot(format!(
                        "AnimLibrary snapshot invalid/truncated scale keys ({s_len}) in `{cname}`"
                    )));
                }
                let mut scales = Vec::with_capacity(s_len);
                for _ in 0..s_len {
                    let time = take_f32(&mut cur)?;
                    let val = take_vec3(&mut cur)?;
                    scales.push(Keyframe::new(time, val));
                }
                tracks.push(BoneTrack {
                    bone_name: bname,
                    translations,
                    rotations,
                    scales,
                });
            }

            let marker_count = take_u16(&mut cur)? as usize;
            if marker_count > MAX_CLIP_MARKERS || cur.len() < marker_count.saturating_mul(7) {
                return Err(Error::snapshot(format!(
                    "AnimLibrary snapshot invalid/truncated markers ({marker_count}) in `{cname}`"
                )));
            }
            let mut markers = Vec::with_capacity(marker_count);
            for _ in 0..marker_count {
                let time = take_f32(&mut cur)?;
                let mname = take_str(&mut cur)?;
                markers.push(AnimMarker::new(time, mname));
            }
            let clip = AnimClip::new(cname, duration, root_bone, tracks, markers)
                .map_err(|e| Error::snapshot(e.message))?;
            if clips.contains_key(clip.name()) {
                return Err(Error::snapshot(format!(
                    "AnimLibrary snapshot contains duplicate clip `{}`",
                    clip.name()
                )));
            }
            clips.insert(clip.name().to_string(), clip);
        }

        if !cur.is_empty() {
            return Err(Error::snapshot(format!(
                "AnimLibrary snapshot has {} trailing unread bytes",
                cur.len()
            )));
        }

        Ok(Self {
            skeletons,
            clips,
            version,
        })
    }
}

#[inline]
pub(crate) fn put_f32(out: &mut Vec<u8>, v: f32) {
    out.extend_from_slice(&canon_f32(v).to_le_bytes());
}

#[inline]
pub(crate) fn put_vec3(out: &mut Vec<u8>, v: Vec3) {
    put_f32(out, v.x);
    put_f32(out, v.y);
    put_f32(out, v.z);
}

#[inline]
pub(crate) fn put_quat(out: &mut Vec<u8>, q: Quat) {
    let q = canon_quat(q);
    put_f32(out, q.x);
    put_f32(out, q.y);
    put_f32(out, q.z);
    put_f32(out, q.w);
}

#[inline]
pub(crate) fn put_trs(out: &mut Vec<u8>, t: Trs) {
    put_vec3(out, t.translation);
    put_quat(out, t.rotation);
    put_vec3(out, t.scale);
}

#[inline]
pub(crate) fn put_str(out: &mut Vec<u8>, s: &str) {
    let b = s.as_bytes();
    out.extend_from_slice(&(b.len() as u16).to_le_bytes());
    out.extend_from_slice(b);
}

#[inline]
pub(crate) fn take_bytes<'a>(cur: &mut &'a [u8], n: usize) -> Result<&'a [u8], Error> {
    if cur.len() < n {
        return Err(Error::snapshot(format!(
            "animation snapshot truncated: needed {n} bytes, only {} left",
            cur.len()
        )));
    }
    let (head, tail) = cur.split_at(n);
    *cur = tail;
    Ok(head)
}

#[inline]
pub(crate) fn take_u16(cur: &mut &[u8]) -> Result<u16, Error> {
    let b = take_bytes(cur, 2)?;
    Ok(u16::from_le_bytes([b[0], b[1]]))
}

#[inline]
pub(crate) fn take_u32(cur: &mut &[u8]) -> Result<u32, Error> {
    let b = take_bytes(cur, 4)?;
    Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
}

#[inline]
pub(crate) fn take_u64(cur: &mut &[u8]) -> Result<u64, Error> {
    let b = take_bytes(cur, 8)?;
    Ok(u64::from_le_bytes([
        b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
    ]))
}

#[inline]
pub(crate) fn take_f32(cur: &mut &[u8]) -> Result<f32, Error> {
    let b = take_bytes(cur, 4)?;
    Ok(f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
}

#[inline]
pub(crate) fn take_vec3(cur: &mut &[u8]) -> Result<Vec3, Error> {
    Ok(Vec3::new(take_f32(cur)?, take_f32(cur)?, take_f32(cur)?))
}

#[inline]
pub(crate) fn take_quat(cur: &mut &[u8]) -> Result<Quat, Error> {
    Ok(Quat::from_xyzw(
        take_f32(cur)?,
        take_f32(cur)?,
        take_f32(cur)?,
        take_f32(cur)?,
    ))
}

#[inline]
pub(crate) fn take_trs(cur: &mut &[u8]) -> Result<Trs, Error> {
    Ok(Trs {
        translation: take_vec3(cur)?,
        rotation: take_quat(cur)?,
        scale: take_vec3(cur)?,
    })
}

pub(crate) fn take_str(cur: &mut &[u8]) -> Result<String, Error> {
    let len = take_u16(cur)? as usize;
    if len == 0 || len > MAX_NAME_LEN {
        return Err(Error::snapshot(format!(
            "animation snapshot string length {len} outside 1..={MAX_NAME_LEN}"
        )));
    }
    let raw = take_bytes(cur, len)?;
    std::str::from_utf8(raw)
        .map(str::to_string)
        .map_err(|_| Error::snapshot("animation snapshot contains non-UTF-8 string"))
}
