//! Reflected ECS components, resources, events, and validation helpers for `scrim-anim`.

use scrim_core::{Entity, Error, Transform, reflect, reflect_enum};
use scrim_math::dmath;
use scrim_math::glam::{Quat, Vec3};
use scrim_math::spatial::{dot4, normalize4};

use crate::anim_err;
use crate::metrics::MAX_POSE_COORD;

/// Maximum finite coordinate magnitude allowed for animation poses and targets (`m`).
pub const MAX_ANIM_COORD: f32 = 100_000.0;

/// Minimum allowed positive bone scale along any axis.
pub const MIN_BONE_SCALE: f32 = 0.01;

/// Maximum allowed positive bone scale along any axis.
pub const MAX_BONE_SCALE: f32 = 100.0;

reflect_enum! {
    /// Playback wrapping policy for an [`AnimClip`](crate::AnimClip).
    pub enum LoopMode {
        /// Clamps at `duration` (or `0.0` when playing in reverse) and emits [`AnimEventKind::ClipFinished`].
        Once,
        /// Wraps modulo `duration` seamlessly.
        Loop,
        /// Oscillates forward `0 -> duration` then backward `duration -> 0`.
        PingPong,
    }
}

reflect_enum! {
    /// Transition blend curve between `prev_clip` and `clip`.
    pub enum BlendCurve {
        /// Linear weight ramp `t`.
        Linear,
        /// Smooth C1 Hermite ramp `t^2 * (3 - 2t)`.
        Smoothstep,
        /// Quintic C2 inertialized ease `t^3 * (t * (6t - 15) + 10)` (zero start/end acceleration).
        Inertial,
    }
}

reflect_enum! {
    /// Semantic kind for a deterministic [`AnimEvent`].
    pub enum AnimEventKind {
        /// Timed clip marker crossed during the step.
        Marker,
        /// Non-looping (`LoopMode::Once`) clip reached its end boundary.
        ClipFinished,
        /// Active clip cross-fade transition completed.
        TransitionComplete,
        /// Tracked left or right foot switched to the lower planted contact phase.
        FootPlant,
    }
}

reflect! {
    /// Reflected skeletal animation playback, blending, layering, and root-motion component.
    ///
    /// Entities with `AnimPlayer` may optionally pair with [`Transform`] (which must carry finite
    /// pose, unit `scale == Vec3::ONE`, and non-zero `rotation`; required when `apply_root_motion`
    /// is enabled, or when paired with world-space IK/look-at or [`AnimSpringBone`]).
    pub struct AnimPlayer {
        /// Skeleton asset name registered in the opaque `"anim::library"` [`AnimLibrary`](crate::AnimLibrary).
        pub skeleton: String = String::new(),
        /// Primary active clip name registered in [`AnimLibrary`](crate::AnimLibrary).
        pub clip: String = String::new(),
        /// Current playback cursor of the primary clip (`s`).
        pub time: f32 ["s"] [0.0..=100_000.0] = 0.0,
        /// Playback rate multiplier (`1.0` = normal forward, negative = reverse, `0.0` = frozen).
        pub speed: f32 [-10.0..=10.0] = 1.0,
        /// Primary clip loop mode.
        pub loop_mode: LoopMode = LoopMode::Loop,
        /// When `false`, playback cursors and cross-fade progress freeze while poses remain evaluated.
        pub playing: bool = true,
        /// Previous clip name during an active cross-fade transition.
        pub prev_clip: Option<String> = None,
        /// Playback cursor of `prev_clip` (`s`).
        pub prev_time: f32 ["s"] [0.0..=100_000.0] = 0.0,
        /// Loop mode of `prev_clip`.
        pub prev_loop_mode: LoopMode = LoopMode::Loop,
        /// Elapsed transition time (`s`).
        pub blend_elapsed: f32 ["s"] [0.0..=60.0] = 0.0,
        /// Total transition duration (`s`; `0.0` = no active cross-fade).
        pub blend_duration: f32 ["s"] [0.0..=60.0] = 0.0,
        /// Easing curve for the cross-fade transition.
        pub blend_curve: BlendCurve = BlendCurve::Smoothstep,
        /// Optional phase-synchronized secondary clip for 1D locomotion blending (e.g. walk <-> run).
        pub blend_clip: Option<String> = None,
        /// Blend weight `[0.0, 1.0]` toward `blend_clip` (`0.0` = 100% primary `clip`).
        pub blend_weight: f32 [0.0..=1.0] = 0.0,
        /// Optional additive overlay clip (e.g. hit reaction, aim offset, upper-body wave).
        pub additive_clip: Option<String> = None,
        /// Playback cursor of `additive_clip` (`s`).
        pub additive_time: f32 ["s"] [0.0..=100_000.0] = 0.0,
        /// Additive layer weight `[0.0, 1.0]`.
        pub additive_weight: f32 [0.0..=1.0] = 0.0,
        /// Optional bone name restricting `additive_clip` to that bone and its descendants (`None` = whole skeleton).
        pub additive_mask_root: Option<String> = None,
        /// When `true` (and `AnimConfig::apply_root_motion == true`), strips root XZ from the sampled pose and integrates planar XZ root motion into `Transform::translation` (keeping vertical Y bob in the root bone).
        pub apply_root_motion: bool = false,
        /// Extracted planar XZ root-motion displacement (`m`) for the latest tick, rotated into entity world space (always populated from the clip's root bone even when `apply_root_motion == false`).
        pub root_motion_delta: Vec3 ["m"] [-1000.0..=1000.0] = Vec3::ZERO,
        /// Optional left foot bone name for foot-slide telemetry and `FootPlant` event emission.
        pub left_foot_bone: Option<String> = None,
        /// Optional right foot bone name for foot-slide telemetry and `FootPlant` event emission.
        pub right_foot_bone: Option<String> = None,
    }
}

impl AnimPlayer {
    /// Creates an active looping [`AnimPlayer`] bound to `skeleton` and `clip`.
    pub fn new(skeleton: impl Into<String>, clip: impl Into<String>) -> Self {
        Self {
            skeleton: skeleton.into(),
            clip: clip.into(),
            ..Self::default()
        }
    }

    /// Builder setting [`LoopMode`].
    pub fn with_loop_mode(mut self, mode: LoopMode) -> Self {
        self.loop_mode = mode;
        self
    }

    /// Builder setting playback speed multiplier.
    pub fn with_speed(mut self, speed: f32) -> Self {
        self.speed = speed;
        self
    }

    /// Builder configuring a phase-synchronized 1D blend clip and weight.
    pub fn with_blend_clip(mut self, clip: impl Into<String>, weight: f32) -> Self {
        self.blend_clip = Some(clip.into());
        self.blend_weight = weight;
        self
    }

    /// Builder configuring an additive overlay clip, weight, and optional subtree root mask.
    pub fn with_additive(
        mut self,
        clip: impl Into<String>,
        weight: f32,
        mask_root: Option<&str>,
    ) -> Self {
        self.additive_clip = Some(clip.into());
        self.additive_weight = weight;
        self.additive_mask_root = mask_root.map(str::to_string);
        self
    }

    /// Builder enabling root-motion integration into `Transform::translation`.
    pub fn with_root_motion(mut self, enabled: bool) -> Self {
        self.apply_root_motion = enabled;
        self
    }

    /// Builder configuring tracked foot bone names for foot-slide telemetry and `FootPlant` events.
    pub fn with_feet(mut self, left: impl Into<String>, right: impl Into<String>) -> Self {
        self.left_foot_bone = Some(left.into());
        self.right_foot_bone = Some(right.into());
        self
    }

    /// Initiates a smooth deterministic cross-fade from the current primary clip to `next_clip`.
    ///
    /// If `duration` is `<= 0.0` or non-finite (or no current clip is set), switches immediately
    /// without a cross-fade.
    pub fn transition_to(
        &mut self,
        next_clip: impl Into<String>,
        duration: f32,
        next_loop_mode: LoopMode,
        curve: BlendCurve,
    ) {
        if duration.is_finite() && duration > 0.0 && !self.clip.is_empty() {
            self.prev_clip = Some(self.clip.clone());
            self.prev_time = self.time;
            self.prev_loop_mode = self.loop_mode;
            self.blend_elapsed = 0.0;
            self.blend_duration = dmath::clamp(duration, 0.0, 60.0);
            self.blend_curve = curve;
        } else {
            self.prev_clip = None;
            self.prev_time = 0.0;
            self.blend_elapsed = 0.0;
            self.blend_duration = 0.0;
        }
        self.clip = next_clip.into();
        self.time = 0.0;
        self.loop_mode = next_loop_mode;
        self.playing = true;
    }

    /// Validates all reflected bounds strictly.
    pub fn validate(&self, entity: Entity) -> Result<(), Error> {
        if self.skeleton.is_empty() {
            return Err(anim_err(format!(
                "entity {}:{} AnimPlayer.skeleton must not be empty",
                entity.index, entity.generation
            )));
        }
        if self.clip.is_empty() {
            return Err(anim_err(format!(
                "entity {}:{} AnimPlayer.clip must not be empty",
                entity.index, entity.generation
            )));
        }
        if !self.time.is_finite() || !(0.0..=100_000.0).contains(&self.time) {
            return Err(anim_err(format!(
                "entity {}:{} AnimPlayer.time={} must be finite and in [0.0, 100000.0]",
                entity.index, entity.generation, self.time
            )));
        }
        if !self.speed.is_finite() || !(-10.0..=10.0).contains(&self.speed) {
            return Err(anim_err(format!(
                "entity {}:{} AnimPlayer.speed={} must be finite and in [-10.0, 10.0]",
                entity.index, entity.generation, self.speed
            )));
        }
        if !self.prev_time.is_finite() || !(0.0..=100_000.0).contains(&self.prev_time) {
            return Err(anim_err(format!(
                "entity {}:{} AnimPlayer.prev_time={} must be finite and in [0.0, 100000.0]",
                entity.index, entity.generation, self.prev_time
            )));
        }
        if !self.blend_elapsed.is_finite() || !(0.0..=60.0).contains(&self.blend_elapsed) {
            return Err(anim_err(format!(
                "entity {}:{} AnimPlayer.blend_elapsed={} must be finite and in [0.0, 60.0]",
                entity.index, entity.generation, self.blend_elapsed
            )));
        }
        if !self.blend_duration.is_finite() || !(0.0..=60.0).contains(&self.blend_duration) {
            return Err(anim_err(format!(
                "entity {}:{} AnimPlayer.blend_duration={} must be finite and in [0.0, 60.0]",
                entity.index, entity.generation, self.blend_duration
            )));
        }
        if self.blend_duration > 0.0 && self.blend_elapsed > self.blend_duration + 1e-5 {
            return Err(anim_err(format!(
                "entity {}:{} AnimPlayer.blend_elapsed={} exceeds blend_duration={}",
                entity.index, entity.generation, self.blend_elapsed, self.blend_duration
            )));
        }
        if !self.blend_weight.is_finite() || !(0.0..=1.0).contains(&self.blend_weight) {
            return Err(anim_err(format!(
                "entity {}:{} AnimPlayer.blend_weight={} must be finite and in [0.0, 1.0]",
                entity.index, entity.generation, self.blend_weight
            )));
        }
        if !self.additive_time.is_finite() || !(0.0..=100_000.0).contains(&self.additive_time) {
            return Err(anim_err(format!(
                "entity {}:{} AnimPlayer.additive_time={} must be finite and in [0.0, 100000.0]",
                entity.index, entity.generation, self.additive_time
            )));
        }
        if !self.additive_weight.is_finite() || !(0.0..=1.0).contains(&self.additive_weight) {
            return Err(anim_err(format!(
                "entity {}:{} AnimPlayer.additive_weight={} must be finite and in [0.0, 1.0]",
                entity.index, entity.generation, self.additive_weight
            )));
        }
        if !vec3_in_range(self.root_motion_delta, -1000.0, 1000.0) {
            return Err(anim_err(format!(
                "entity {}:{} AnimPlayer.root_motion_delta={:?} must be finite and in [-1000.0, 1000.0]",
                entity.index, entity.generation, self.root_motion_delta
            )));
        }
        if self.left_foot_bone.is_some() != self.right_foot_bone.is_some() {
            return Err(anim_err(format!(
                "entity {}:{} AnimPlayer must specify both left_foot_bone and right_foot_bone or neither",
                entity.index, entity.generation
            )));
        }
        if let (Some(l), Some(r)) = (&self.left_foot_bone, &self.right_foot_bone)
            && l == r
        {
            return Err(anim_err(format!(
                "entity {}:{} AnimPlayer left_foot_bone and right_foot_bone must be distinct (`{l}`)",
                entity.index, entity.generation
            )));
        }
        Ok(())
    }
}

reflect! {
    /// Clean-room analytical 2-bone IK modifier component paired with [`AnimPlayer`].
    ///
    /// Solves the 3-bone chain `root -> mid -> end_bone` using the exact law of cosines
    /// in the bend plane defined by `pole`, conserving bone lengths strictly when `max_stretch == 1.0`.
    pub struct AnimTwoBoneIk {
        /// Enables or disables this IK constraint.
        pub enabled: bool = true,
        /// End-effector bone name (`mid = parent(end_bone)`, `root = parent(mid)`).
        pub end_bone: String = String::new(),
        /// Target effector position (`m`, world space if `target_in_world`, else model space).
        pub target: Vec3 ["m"] [-100_000.0..=100_000.0] = Vec3::ZERO,
        /// Pole hint position (`m`) defining the bend plane (same space as `target`).
        pub pole: Vec3 ["m"] [-100_000.0..=100_000.0] = Vec3::Z,
        /// When `true`, `target` and `pole` are interpreted in world space and transformed via `Transform`.
        pub target_in_world: bool = true,
        /// Blend weight `[0.0, 1.0]` between FK pose and solved IK pose.
        pub weight: f32 [0.0..=1.0] = 1.0,
        /// Maximum allowed bone chain stretch factor (`1.0` = strictly rigid lengths).
        pub max_stretch: f32 [1.0..=1.5] = 1.0,
        /// Latest solved tip-to-target Euclidean error (`m`).
        pub last_error: f32 ["m"] [0.0..=100_000.0] = 0.0,
        /// Latest solved bone-length conservation deviation (`m`, `0.0` for rigid solve).
        pub last_stretch_error: f32 ["m"] [0.0..=100_000.0] = 0.0,
    }
}

impl AnimTwoBoneIk {
    /// Creates an enabled world-space rigid 2-bone IK target on `end_bone`.
    pub fn new(end_bone: impl Into<String>, target: Vec3, pole: Vec3) -> Self {
        Self {
            enabled: true,
            end_bone: end_bone.into(),
            target,
            pole,
            target_in_world: true,
            weight: 1.0,
            max_stretch: 1.0,
            last_error: 0.0,
            last_stretch_error: 0.0,
        }
    }

    /// Builder selecting model-space (`false`) vs world-space (`true`) coordinates.
    pub fn in_world(mut self, target_in_world: bool) -> Self {
        self.target_in_world = target_in_world;
        self
    }

    /// Builder setting IK blend weight `[0.0, 1.0]`.
    pub fn with_weight(mut self, weight: f32) -> Self {
        self.weight = weight;
        self
    }

    /// Validates all reflected bounds strictly.
    pub fn validate(&self, entity: Entity) -> Result<(), Error> {
        if self.enabled && self.end_bone.is_empty() {
            return Err(anim_err(format!(
                "entity {}:{} AnimTwoBoneIk.end_bone must not be empty when enabled",
                entity.index, entity.generation
            )));
        }
        if !vec3_in_range(self.target, -MAX_ANIM_COORD, MAX_ANIM_COORD) {
            return Err(anim_err(format!(
                "entity {}:{} AnimTwoBoneIk.target={:?} must be finite and in [-{MAX_ANIM_COORD}, {MAX_ANIM_COORD}]",
                entity.index, entity.generation, self.target
            )));
        }
        if !vec3_in_range(self.pole, -MAX_ANIM_COORD, MAX_ANIM_COORD) {
            return Err(anim_err(format!(
                "entity {}:{} AnimTwoBoneIk.pole={:?} must be finite and in [-{MAX_ANIM_COORD}, {MAX_ANIM_COORD}]",
                entity.index, entity.generation, self.pole
            )));
        }
        if !self.weight.is_finite() || !(0.0..=1.0).contains(&self.weight) {
            return Err(anim_err(format!(
                "entity {}:{} AnimTwoBoneIk.weight={} must be finite and in [0.0, 1.0]",
                entity.index, entity.generation, self.weight
            )));
        }
        if !self.max_stretch.is_finite() || !(1.0..=1.5).contains(&self.max_stretch) {
            return Err(anim_err(format!(
                "entity {}:{} AnimTwoBoneIk.max_stretch={} must be finite and in [1.0, 1.5]",
                entity.index, entity.generation, self.max_stretch
            )));
        }
        if !self.last_error.is_finite() || !(0.0..=MAX_ANIM_COORD).contains(&self.last_error) {
            return Err(anim_err(format!(
                "entity {}:{} AnimTwoBoneIk.last_error={} out of range",
                entity.index, entity.generation, self.last_error
            )));
        }
        if !self.last_stretch_error.is_finite()
            || !(0.0..=MAX_ANIM_COORD).contains(&self.last_stretch_error)
        {
            return Err(anim_err(format!(
                "entity {}:{} AnimTwoBoneIk.last_stretch_error={} out of range",
                entity.index, entity.generation, self.last_stretch_error
            )));
        }
        Ok(())
    }
}

reflect! {
    /// Clean-room clamped yaw/pitch look-at / aim constraint component paired with [`AnimPlayer`].
    pub struct AnimLookAt {
        /// Enables or disables this look-at constraint.
        pub enabled: bool = true,
        /// Target bone to rotate toward `target` (e.g. `"head"`).
        pub bone: String = String::new(),
        /// Target point (`m`, world space if `target_in_world`, else model space).
        pub target: Vec3 ["m"] [-100_000.0..=100_000.0] = Vec3::Z,
        /// When `true`, `target` is in world space and transformed via entity `Transform`.
        pub target_in_world: bool = true,
        /// Bone-local forward aiming axis (must be non-zero).
        pub forward_axis: Vec3 [-1.0..=1.0] = Vec3::Z,
        /// Bone-local reference up axis (must be non-zero and not collinear with `forward_axis`).
        pub up_axis: Vec3 [-1.0..=1.0] = Vec3::Y,
        /// Symmetric yaw angle limit (`deg`, in `[0.0, 180.0]`).
        pub max_yaw_deg: f32 ["deg"] [0.0..=180.0] = 75.0,
        /// Symmetric pitch angle limit (`deg`, in `[0.0, 89.0]`).
        pub max_pitch_deg: f32 ["deg"] [0.0..=89.0] = 45.0,
        /// Blend weight `[0.0, 1.0]`.
        pub weight: f32 [0.0..=1.0] = 1.0,
    }
}

impl AnimLookAt {
    /// Creates an enabled world-space look-at constraint on `bone`.
    pub fn new(bone: impl Into<String>, target: Vec3) -> Self {
        Self {
            enabled: true,
            bone: bone.into(),
            target,
            ..Self::default()
        }
    }

    /// Builder setting symmetric yaw and pitch angular limits (`deg`).
    pub fn with_limits(mut self, max_yaw_deg: f32, max_pitch_deg: f32) -> Self {
        self.max_yaw_deg = max_yaw_deg;
        self.max_pitch_deg = max_pitch_deg;
        self
    }

    /// Validates all reflected bounds strictly.
    pub fn validate(&self, entity: Entity) -> Result<(), Error> {
        if self.enabled && self.bone.is_empty() {
            return Err(anim_err(format!(
                "entity {}:{} AnimLookAt.bone must not be empty when enabled",
                entity.index, entity.generation
            )));
        }
        if !vec3_in_range(self.target, -MAX_ANIM_COORD, MAX_ANIM_COORD) {
            return Err(anim_err(format!(
                "entity {}:{} AnimLookAt.target={:?} out of valid range",
                entity.index, entity.generation, self.target
            )));
        }
        if !vec3_in_range(self.forward_axis, -1.0, 1.0) || !vec3_in_range(self.up_axis, -1.0, 1.0) {
            return Err(anim_err(format!(
                "entity {}:{} AnimLookAt axes must be finite and in [-1.0, 1.0]",
                entity.index, entity.generation
            )));
        }
        let fl = self.forward_axis.x * self.forward_axis.x
            + self.forward_axis.y * self.forward_axis.y
            + self.forward_axis.z * self.forward_axis.z;
        let ul = self.up_axis.x * self.up_axis.x
            + self.up_axis.y * self.up_axis.y
            + self.up_axis.z * self.up_axis.z;
        if fl < 1e-6 || ul < 1e-6 {
            return Err(anim_err(format!(
                "entity {}:{} AnimLookAt forward_axis/up_axis must be non-zero",
                entity.index, entity.generation
            )));
        }
        let cross = Vec3::new(
            self.up_axis.y * self.forward_axis.z - self.up_axis.z * self.forward_axis.y,
            self.up_axis.z * self.forward_axis.x - self.up_axis.x * self.forward_axis.z,
            self.up_axis.x * self.forward_axis.y - self.up_axis.y * self.forward_axis.x,
        );
        if cross.x * cross.x + cross.y * cross.y + cross.z * cross.z < 1e-6 * fl * ul {
            return Err(anim_err(format!(
                "entity {}:{} AnimLookAt forward_axis and up_axis must not be collinear",
                entity.index, entity.generation
            )));
        }
        if !self.max_yaw_deg.is_finite() || !(0.0..=180.0).contains(&self.max_yaw_deg) {
            return Err(anim_err(format!(
                "entity {}:{} AnimLookAt.max_yaw_deg={} must be in [0.0, 180.0]",
                entity.index, entity.generation, self.max_yaw_deg
            )));
        }
        if !self.max_pitch_deg.is_finite() || !(0.0..=89.0).contains(&self.max_pitch_deg) {
            return Err(anim_err(format!(
                "entity {}:{} AnimLookAt.max_pitch_deg={} must be in [0.0, 89.0]",
                entity.index, entity.generation, self.max_pitch_deg
            )));
        }
        if !self.weight.is_finite() || !(0.0..=1.0).contains(&self.weight) {
            return Err(anim_err(format!(
                "entity {}:{} AnimLookAt.weight={} must be in [0.0, 1.0]",
                entity.index, entity.generation, self.weight
            )));
        }
        Ok(())
    }
}

reflect! {
    /// Deterministic fixed-substep secondary-motion spring bone component paired with [`AnimPlayer`].
    pub struct AnimSpringBone {
        /// Enables or disables spring bone simulation.
        pub enabled: bool = true,
        /// Bone driven by the spring tip.
        pub bone: String = String::new(),
        /// Spring stiffness coefficient (`1/s^2`, in `[0.1, 500.0]`).
        pub stiffness: f32 [0.1..=500.0] = 40.0,
        /// Linear velocity damping (`1/s`, in `[0.1, 100.0]`).
        pub damping: f32 [0.1..=100.0] = 8.0,
        /// Constant world-space gravity/wind acceleration (`m/s^2`).
        pub gravity: Vec3 ["m/s^2"] [-100.0..=100.0] = Vec3::new(0.0, -9.81, 0.0),
        /// Maximum deflection cone half-angle (`deg`, in `[1.0, 120.0]`).
        pub max_angle_deg: f32 ["deg"] [1.0..=120.0] = 45.0,
        /// Bone-local vector from bone origin to the simulated tip (`m`, non-zero; interpreted in unscaled bone-local meters).
        pub tip_offset: Vec3 ["m"] [-10.0..=10.0] = Vec3::new(0.0, -0.3, 0.0),
        /// Internal initialization flag (`false` initializes `tip_pos`, `tip_rel`, and `prev_origin` on the first `dt > 0` step without pop; reset to `false` across teleports or disable/re-enable gaps).
        pub initialized: bool = false,
        /// Simulated world-space tip position (`m`, snapshot-persisted; updated from `origin + tip_rel` on each step, so when `initialized == true` and `tip_rel` is non-zero, `tip_rel` takes precedence over manual edits to `tip_pos`).
        pub tip_pos: Vec3 ["m"] [-1_000_000_000.0..=1_000_000_000.0] = Vec3::ZERO,
        /// Simulated world-space tip velocity (`m/s`, snapshot-persisted; satisfies `(tip_vel - v_pivot) · dir == 0` along the rod up to the `500 m/s` velocity saturation cap).
        pub tip_vel: Vec3 ["m/s"] [-500.0..=500.0] = Vec3::ZERO,
        /// Previous solved world-space bone pivot position (`m`, snapshot-persisted; used to compute moving-pivot velocity across ticks).
        pub prev_origin: Vec3 ["m"] [-1_000_000_000.0..=1_000_000_000.0] = Vec3::ZERO,
        /// Simulated world-space offset from bone pivot to tip (`m`, snapshot-persisted; preserves sub-micron rod length and deflection precision at large world coordinates and takes precedence over `tip_pos` when `initialized == true` and non-zero).
        pub tip_rel: Vec3 ["m"] [-20.0..=20.0] = Vec3::ZERO,
    }
}

impl AnimSpringBone {
    /// Creates an enabled secondary-motion spring bone on `bone` with local `tip_offset`.
    pub fn new(bone: impl Into<String>, tip_offset: Vec3) -> Self {
        Self {
            enabled: true,
            bone: bone.into(),
            tip_offset,
            ..Self::default()
        }
    }

    /// Validates all reflected bounds strictly.
    pub fn validate(&self, entity: Entity) -> Result<(), Error> {
        if self.enabled && self.bone.is_empty() {
            return Err(anim_err(format!(
                "entity {}:{} AnimSpringBone.bone must not be empty when enabled",
                entity.index, entity.generation
            )));
        }
        if !self.stiffness.is_finite() || !(0.1..=500.0).contains(&self.stiffness) {
            return Err(anim_err(format!(
                "entity {}:{} AnimSpringBone.stiffness={} must be in [0.1, 500.0]",
                entity.index, entity.generation, self.stiffness
            )));
        }
        if !self.damping.is_finite() || !(0.1..=100.0).contains(&self.damping) {
            return Err(anim_err(format!(
                "entity {}:{} AnimSpringBone.damping={} must be in [0.1, 100.0]",
                entity.index, entity.generation, self.damping
            )));
        }
        if !vec3_in_range(self.gravity, -100.0, 100.0) {
            return Err(anim_err(format!(
                "entity {}:{} AnimSpringBone.gravity={:?} out of range",
                entity.index, entity.generation, self.gravity
            )));
        }
        if !self.max_angle_deg.is_finite() || !(1.0..=120.0).contains(&self.max_angle_deg) {
            return Err(anim_err(format!(
                "entity {}:{} AnimSpringBone.max_angle_deg={} must be in [1.0, 120.0]",
                entity.index, entity.generation, self.max_angle_deg
            )));
        }
        if !vec3_in_range(self.tip_offset, -10.0, 10.0) {
            return Err(anim_err(format!(
                "entity {}:{} AnimSpringBone.tip_offset={:?} out of range",
                entity.index, entity.generation, self.tip_offset
            )));
        }
        let tl = self.tip_offset.x * self.tip_offset.x
            + self.tip_offset.y * self.tip_offset.y
            + self.tip_offset.z * self.tip_offset.z;
        if tl < 1e-6 {
            return Err(anim_err(format!(
                "entity {}:{} AnimSpringBone.tip_offset must have length >= 1e-3",
                entity.index, entity.generation
            )));
        }
        if !vec3_in_range(self.tip_pos, -MAX_POSE_COORD, MAX_POSE_COORD)
            || !vec3_in_range(self.tip_vel, -500.0, 500.0)
            || !vec3_in_range(self.prev_origin, -MAX_POSE_COORD, MAX_POSE_COORD)
            || !vec3_in_range(self.tip_rel, -20.0, 20.0)
        {
            return Err(anim_err(format!(
                "entity {}:{} AnimSpringBone tip_pos/tip_vel/prev_origin/tip_rel out of valid range",
                entity.index, entity.generation
            )));
        }
        Ok(())
    }
}

reflect! {
    /// Global deterministic animation pipeline configuration resource.
    pub struct AnimConfig {
        /// Master toggle for [`AnimTwoBoneIk`] solving.
        pub enable_ik: bool = true,
        /// Master toggle for [`AnimLookAt`] solving.
        pub enable_look_at: bool = true,
        /// Master toggle for [`AnimSpringBone`] integration.
        pub enable_springs: bool = true,
        /// Master toggle allowing `AnimPlayer::apply_root_motion` to move `Transform::translation`.
        pub apply_root_motion: bool = true,
        /// Bone deviation threshold (`m` / `rad`) below which a playing non-static clip counts as a bind-pose flash.
        pub bind_flash_eps: f32 [0.000001..=0.1] = 0.0001,
        /// Vertical clearance window (`m`) above the lower foot used to classify a foot as planted for slide detection.
        pub foot_plant_height_eps: f32 ["m"] [0.001..=0.5] = 0.05,
        /// Deterministic fixed integration substeps per tick for [`AnimSpringBone`].
        pub spring_substeps: u32 [1..=8] = 2,
    }
}

impl AnimConfig {
    /// Validates all configuration parameters strictly against `reflect!` bounds.
    pub fn validate(&self) -> Result<(), Error> {
        if !self.bind_flash_eps.is_finite() || !(1e-6..=0.1).contains(&self.bind_flash_eps) {
            return Err(anim_err(format!(
                "AnimConfig.bind_flash_eps={} must be finite and in [1e-6, 0.1]",
                self.bind_flash_eps
            )));
        }
        if !self.foot_plant_height_eps.is_finite()
            || !(0.001..=0.5).contains(&self.foot_plant_height_eps)
        {
            return Err(anim_err(format!(
                "AnimConfig.foot_plant_height_eps={} must be finite and in [0.001, 0.5]",
                self.foot_plant_height_eps
            )));
        }
        if !(1..=8).contains(&self.spring_substeps) {
            return Err(anim_err(format!(
                "AnimConfig.spring_substeps={} must be in 1..=8",
                self.spring_substeps
            )));
        }
        Ok(())
    }
}

reflect! {
    /// Rich per-tick and historical motion-quality telemetry resource updated by `anim::step`.
    pub struct AnimTelemetry {
        /// Total non-paused `anim::step` executions completed.
        pub steps: u64 = 0,
        /// Number of [`AnimPlayer`] entities evaluated on the latest tick.
        pub active_players: u32 = 0,
        /// Cumulative clip evaluations across all stepped ticks.
        pub clips_evaluated: u64 = 0,
        /// Number of active [`AnimTwoBoneIk`] solves on the latest tick.
        pub active_ik_solves: u32 = 0,
        /// Number of active [`AnimLookAt`] constraints on the latest tick.
        pub active_look_ats: u32 = 0,
        /// Number of active [`AnimSpringBone`] solvers on the latest tick.
        pub active_springs: u32 = 0,
        /// Number of players with left/right foot bones tracked on the latest tick.
        pub tracked_foot_players: u32 = 0,
        /// Cumulative [`AnimEvent`] count emitted across all stepped ticks.
        pub events_emitted: u64 = 0,
        /// Cumulative frames where a playing non-static animation collapsed onto its rest bind pose.
        pub bind_pose_frames: u64 = 0,
        /// Cumulative per-entity bone-jerk samples evaluated (requires >= 3 stepped ticks per player).
        pub jerk_samples: u64 = 0,
        /// Cumulative per-entity foot-slide samples evaluated (requires >= 2 stepped ticks per foot-tracked player).
        pub foot_slide_samples: u64 = 0,
        /// Latest tick worst one-frame bone relative velocity discontinuity (`m/s`).
        pub max_bone_jerk: f32 ["m/s"] = 0.0,
        /// Historical peak one-frame bone relative velocity discontinuity (`m/s`, asserted by `anim::max_jerk`).
        pub peak_bone_jerk: f32 ["m/s"] = 0.0,
        /// Latest tick worst planted-foot horizontal slip speed (`m/s`).
        pub max_foot_slide: f32 ["m/s"] = 0.0,
        /// Historical peak planted-foot horizontal slip speed (`m/s`, asserted by `anim::max_foot_slide`).
        pub peak_foot_slide: f32 ["m/s"] = 0.0,
        /// Latest tick worst 2-bone IK tip-to-target Euclidean error (`m`).
        pub max_ik_target_error: f32 ["m"] = 0.0,
        /// Latest tick worst 2-bone IK bone-length stretch deviation (`m`).
        pub max_ik_stretch: f32 ["m"] = 0.0,
        /// Historical peak 2-bone IK bone-length stretch deviation (`m`, asserted by `anim::no_ik_stretch`).
        pub peak_ik_stretch: f32 ["m"] = 0.0,
    }
}

reflect! {
    /// Deterministic animation lifecycle and motion event emitted by `anim::step`.
    pub struct AnimEvent {
        /// Entity emitting this animation event.
        pub entity: Entity,
        /// Event kind (`Marker`, `ClipFinished`, `TransitionComplete`, `FootPlant`).
        pub kind: AnimEventKind,
        /// Associated clip name.
        pub clip: String = String::new(),
        /// Marker name (or `"left"` / `"right"` for `FootPlant`).
        pub name: String = String::new(),
        /// Clip playback timestamp (`s`) at emission.
        pub clip_time: f32 ["s"] = 0.0,
    }
}

/// Returns `true` if every component of `v` is finite and lies in `[lo, hi]`.
#[inline]
pub(crate) fn vec3_in_range(v: Vec3, lo: f32, hi: f32) -> bool {
    v.x.is_finite()
        && v.y.is_finite()
        && v.z.is_finite()
        && v.x >= lo
        && v.x <= hi
        && v.y >= lo
        && v.y <= hi
        && v.z >= lo
        && v.z <= hi
}

/// Canonicalizes `-0.0` to `+0.0` (preserving all other values identically).
#[inline]
pub(crate) fn canon_f32(x: f32) -> f32 {
    if x == 0.0 { 0.0 } else { x }
}

/// Canonicalizes `-0.0` components of a [`Vec3`].
#[inline]
pub(crate) fn canon_vec3(v: Vec3) -> Vec3 {
    Vec3::new(canon_f32(v.x), canon_f32(v.y), canon_f32(v.z))
}

/// Canonicalizes `-0.0` components of a [`Quat`] and ensures a consistent positive-hemisphere sign
/// for canonical serialization/hashing (`w > 0`, or first non-zero component positive).
#[inline]
pub(crate) fn canon_quat(q: Quat) -> Quat {
    let mut x = canon_f32(q.x);
    let mut y = canon_f32(q.y);
    let mut z = canon_f32(q.z);
    let mut w = canon_f32(q.w);
    let flip = if w != 0.0 {
        w < 0.0
    } else if z != 0.0 {
        z < 0.0
    } else if y != 0.0 {
        y < 0.0
    } else {
        x < 0.0
    };
    if flip {
        x = canon_f32(-x);
        y = canon_f32(-y);
        z = canon_f32(-z);
        w = canon_f32(-w);
    }
    Quat::from_xyzw(x, y, z, w)
}

/// Validates an animated entity's [`Transform`]: finite translation in
/// `[-MAX_ANIM_COORD, MAX_ANIM_COORD]`, unit `scale` (`|scale - 1.0| <= 1e-4`),
/// and finite non-zero `rotation`, returning its deterministically normalized quaternion.
pub fn validate_anim_transform(entity: Entity, xf: &Transform) -> Result<Quat, Error> {
    if !vec3_in_range(xf.translation, -MAX_ANIM_COORD, MAX_ANIM_COORD) {
        return Err(anim_err(format!(
            "entity {}:{} Transform.translation={:?} must be finite and in [-{MAX_ANIM_COORD}, {MAX_ANIM_COORD}]",
            entity.index, entity.generation, xf.translation
        )));
    }
    if !xf.scale.is_finite()
        || (xf.scale.x - 1.0).abs() > 1e-4
        || (xf.scale.y - 1.0).abs() > 1e-4
        || (xf.scale.z - 1.0).abs() > 1e-4
    {
        return Err(anim_err(format!(
            "entity {}:{} Transform.scale={:?} must be unit (1, 1, 1); apply skeletal scaling via bone tracks",
            entity.index, entity.generation, xf.scale
        )));
    }
    let q = xf.rotation;
    if !q.x.is_finite() || !q.y.is_finite() || !q.z.is_finite() || !q.w.is_finite() {
        return Err(anim_err(format!(
            "entity {}:{} Transform.rotation={q:?} must be finite",
            entity.index, entity.generation
        )));
    }
    let len_sq = dot4(q, q);
    if !len_sq.is_finite() || len_sq < 1e-6 {
        return Err(anim_err(format!(
            "entity {}:{} Transform.rotation={q:?} has degenerate zero length",
            entity.index, entity.generation
        )));
    }
    Ok(normalize4(q))
}
