//! Reflected ECS components, resources, and events for [`crate`].
//!
//! Every physics type uses `scrim_core::reflect!` / `reflect_enum!` so coding
//! agents can inspect schemas, units, and numeric bounds via `scrim describe`,
//! override fields in scenario TOML `[sim.set]`, and snapshot/diff physics state
//! bit-for-bit across architectures.

use crate::geometry::Aabb3;
use crate::physics_err;
use scrim_core::glam::{Quat, Vec3};
use scrim_core::{Entity, Error, Transform, reflect, reflect_enum};
use scrim_math::{dmath, spatial};

reflect_enum! {
    /// Motion integration mode for a [`RigidBody`].
    pub enum BodyKind {
        /// Immovable obstacle (infinite mass, zero velocity integration).
        Static,
        /// Full velocity integration, gravity, forces, impulses, and contact response.
        Dynamic,
        /// User-driven velocity/position body with infinite mass against dynamic bodies.
        Kinematic,
    }
}

reflect_enum! {
    /// Analytical 3D collision primitive attached to a [`Collider`].
    pub enum ShapeKind {
        /// Sphere centered at `offset` with `radius`.
        Sphere,
        /// Oriented box (OBB) centered at `offset` with `half_extents` and `Transform::rotation`.
        Box,
        /// Capsule centered at `offset` with `radius` and segment `half_height` along local `+Y`.
        Capsule,
        /// Flat-ended circular cylinder (or thin disk) centered at `offset` with `radius` and `half_height` along local `+Y`.
        Cylinder,
    }
}

#[inline]
fn vec3_in_range(v: Vec3, lo: f32, hi: f32) -> bool {
    v.is_finite()
        && (lo..=hi).contains(&v.x)
        && (lo..=hi).contains(&v.y)
        && (lo..=hi).contains(&v.z)
}

reflect! {
    /// Deterministic 3D **linear/translational** rigid body component paired with [`Transform`] and [`Collider`].
    ///
    /// Note: M5a simulates linear momentum, gravity, forces, impulses, restitution,
    /// and Coulomb friction only — there is no angular velocity, torque, or inertia
    /// tensor, so [`Transform::rotation`] remains fixed unless updated by gameplay code.
    /// Pairwise contact parameters combine via `max(a.restitution, b.restitution)` and
    /// `(a.friction * b.friction).sqrt()`.
    pub struct RigidBody {
        /// Static, Dynamic, or Kinematic integration mode.
        pub kind: BodyKind = BodyKind::Dynamic,
        /// Linear velocity in world space.
        pub velocity: Vec3 ["m/s"] [-10_000.0..=10_000.0] = Vec3::ZERO,
        /// Accumulated external force applied to `Dynamic` bodies during the next physics tick (cleared after stepping; ignored and preserved on `Static`/`Kinematic` bodies).
        pub force: Vec3 ["N"] [-1_000_000.0..=1_000_000.0] = Vec3::ZERO,
        /// Accumulated instantaneous linear impulse applied to `Dynamic` bodies on the next tick (cleared after stepping; ignored and preserved on `Static`/`Kinematic` bodies).
        pub impulse: Vec3 ["N*s"] [-1_000_000.0..=1_000_000.0] = Vec3::ZERO,
        /// Body mass in kilograms (ignored for Static and Kinematic bodies).
        pub mass: f32 ["kg"] [0.001..=1_000_000.0] = 1.0,
        /// Coefficient of restitution (bounciness: `0.0` inelastic, `1.0` elastic).
        pub restitution: f32 [0.0..=1.0] = 0.0,
        /// Coulomb surface friction coefficient.
        pub friction: f32 [0.0..=2.0] = 0.5,
        /// Exponential-like linear velocity damping rate (`v /= 1 + damping * dt`).
        pub linear_damping: f32 ["1/s"] [0.0..=100.0] = 0.05,
        /// Multiplier on [`PhysicsConfig::gravity`].
        pub gravity_scale: f32 [-10.0..=10.0] = 1.0,
        /// `true` when resting on a supporting contact with `normal.y >= PhysicsConfig::min_ground_ny`.
        pub grounded: bool = false,
    }
}

impl RigidBody {
    /// Creates a dynamic rigid body with the given mass (`kg`, must be in `[0.001, 1_000_000.0]`).
    pub fn dynamic(mass: f32) -> Self {
        Self {
            kind: BodyKind::Dynamic,
            mass,
            ..Self::default()
        }
    }

    /// Creates an immovable static rigid body.
    pub fn static_body() -> Self {
        Self {
            kind: BodyKind::Static,
            gravity_scale: 0.0,
            ..Self::default()
        }
    }

    /// Creates a kinematic rigid body driven by its velocity/transform.
    pub fn kinematic() -> Self {
        Self {
            kind: BodyKind::Kinematic,
            gravity_scale: 0.0,
            ..Self::default()
        }
    }

    /// Builder setting surface restitution (`0.0..=1.0`).
    pub fn with_restitution(mut self, restitution: f32) -> Self {
        self.restitution = restitution;
        self
    }

    /// Builder setting Coulomb friction (`0.0..=2.0`).
    pub fn with_friction(mut self, friction: f32) -> Self {
        self.friction = friction;
        self
    }

    /// Builder setting linear damping (`1/s`, `0.0..=100.0`).
    pub fn with_damping(mut self, linear_damping: f32) -> Self {
        self.linear_damping = linear_damping;
        self
    }

    /// Builder setting initial linear velocity (`m/s`).
    pub fn with_velocity(mut self, velocity: Vec3) -> Self {
        self.velocity = velocity;
        self
    }

    /// Adds an external force vector (`N`) to be integrated on the next step.
    pub fn apply_force(&mut self, f: Vec3) {
        self.force += f;
    }

    /// Adds an instantaneous linear impulse (`N*s`) to be applied on the next step.
    pub fn apply_impulse(&mut self, j: Vec3) {
        self.impulse += j;
    }

    /// Inverse mass (`0.0` for `Static`, `Kinematic`, or invalid mass outside `[0.001, 1_000_000.0]`).
    #[inline]
    pub fn inv_mass(&self) -> f32 {
        match self.kind {
            BodyKind::Dynamic
                if self.mass.is_finite() && (0.001..=1_000_000.0).contains(&self.mass) =>
            {
                1.0 / self.mass
            }
            _ => 0.0,
        }
    }

    /// Validates numeric fields strictly against declared `reflect!` `[lo..=hi]` ranges.
    pub fn validate(&self, entity: Entity) -> Result<(), Error> {
        if !vec3_in_range(self.velocity, -10_000.0, 10_000.0) {
            return Err(physics_err(format!(
                "entity {:?} RigidBody velocity={:?} must be finite and in [-10000.0, 10000.0]",
                entity, self.velocity
            )));
        }
        if !vec3_in_range(self.force, -1_000_000.0, 1_000_000.0) {
            return Err(physics_err(format!(
                "entity {:?} RigidBody force={:?} must be finite and in [-1000000.0, 1000000.0]",
                entity, self.force
            )));
        }
        if !vec3_in_range(self.impulse, -1_000_000.0, 1_000_000.0) {
            return Err(physics_err(format!(
                "entity {:?} RigidBody impulse={:?} must be finite and in [-1000000.0, 1000000.0]",
                entity, self.impulse
            )));
        }
        if !self.mass.is_finite() || !(0.001..=1_000_000.0).contains(&self.mass) {
            return Err(physics_err(format!(
                "entity {:?} RigidBody mass={} must be finite and in [0.001, 1000000.0]",
                entity, self.mass
            )));
        }
        if !self.restitution.is_finite() || !(0.0..=1.0).contains(&self.restitution) {
            return Err(physics_err(format!(
                "entity {:?} RigidBody restitution={} must be finite and in [0.0, 1.0]",
                entity, self.restitution
            )));
        }
        if !self.friction.is_finite() || !(0.0..=2.0).contains(&self.friction) {
            return Err(physics_err(format!(
                "entity {:?} RigidBody friction={} must be finite and in [0.0, 2.0]",
                entity, self.friction
            )));
        }
        if !self.linear_damping.is_finite() || !(0.0..=100.0).contains(&self.linear_damping) {
            return Err(physics_err(format!(
                "entity {:?} RigidBody linear_damping={} must be finite and in [0.0, 100.0]",
                entity, self.linear_damping
            )));
        }
        if !self.gravity_scale.is_finite() || !(-10.0..=10.0).contains(&self.gravity_scale) {
            return Err(physics_err(format!(
                "entity {:?} RigidBody gravity_scale={} must be finite and in [-10.0, 10.0]",
                entity, self.gravity_scale
            )));
        }
        Ok(())
    }
}

/// Minimum supported principal moment of inertia (`kg*m^2`) for [`AngularBody`].
/// Covers tiny props down to gram-scale coins/beads while rejecting zero and subnormal moments.
pub const MIN_INERTIA_MOMENT: f32 = 1.0e-9;

/// Maximum supported principal moment of inertia (`kg*m^2`) for [`AngularBody`].
pub const MAX_INERTIA_MOMENT: f32 = 1_000_000.0;

reflect! {
    /// Opt-in 3D angular dynamics component paired with [`RigidBody`] and [`Transform`]
    /// when using [`crate::ANGULAR_PLUGIN`].
    ///
    /// Principal moments `inertia` (`kg*m^2`) are defined about the body's center of mass
    /// (`Transform::translation`) in the local principal frame `inertia_frame` (unit
    /// quaternion relative to `Transform::rotation`). Adding `AngularBody` leaves linear-only
    /// scenes on [`crate::PLUGIN`] completely unchanged and bit-exact.
    pub struct AngularBody {
        /// Principal moments of inertia `[Ix, Iy, Iz]` (`kg*m^2`, strictly positive in `[1e-9, 1_000_000.0]`).
        pub inertia: Vec3 ["kg*m^2"] [1.0e-9..=1_000_000.0] = Vec3::ONE,
        /// Local principal inertia frame orientation (unit quaternion relative to `Transform::rotation`).
        pub inertia_frame: Quat = Quat::IDENTITY,
        /// World-space angular velocity (`rad/s`).
        pub angular_velocity: Vec3 ["rad/s"] [-1_000.0..=1_000.0] = Vec3::ZERO,
        /// Accumulated external world-space torque (`N*m`) applied to `Dynamic` bodies on the next tick (cleared after stepping; preserved on `Static`/`Kinematic`).
        pub torque: Vec3 ["N*m"] [-1_000_000.0..=1_000_000.0] = Vec3::ZERO,
        /// Accumulated instantaneous world-space angular impulse (`N*m*s`) applied to `Dynamic` bodies on the next tick (cleared after stepping; preserved on `Static`/`Kinematic`).
        pub angular_impulse: Vec3 ["N*m*s"] [-1_000_000.0..=1_000_000.0] = Vec3::ZERO,
        /// Exponential-like angular velocity damping rate (`1/s`, `L /= 1 + angular_damping * dt`).
        pub angular_damping: f32 ["1/s"] [0.0..=100.0] = 0.05,
        /// Maximum angular speed magnitude clamp (`rad/s`).
        pub max_angular_speed: f32 ["rad/s"] [0.0..=1_000.0] = 500.0,
    }
}

impl AngularBody {
    /// Creates an [`AngularBody`] with explicit principal moments of inertia (`kg*m^2`).
    pub fn new(inertia: Vec3) -> Self {
        Self {
            inertia,
            ..Self::default()
        }
    }

    /// Principal moments for a uniform solid sphere of mass `mass` (`kg`) and `radius` (`m`):
    /// `I = (2/5) * m * r^2`.
    pub fn solid_sphere(mass: f32, radius: f32) -> Self {
        let i = (0.4_f64 * f64::from(mass) * f64::from(radius) * f64::from(radius)) as f32;
        Self::new(Vec3::splat(i))
    }

    /// Principal moments for a uniform solid box of mass `mass` (`kg`) and `half_extents` (`m`):
    /// `Ix = (1/3) * m * (hy^2 + hz^2)` (and cyclic permutations).
    pub fn solid_box(mass: f32, half_extents: Vec3) -> Self {
        let m = f64::from(mass) / 3.0;
        let hx2 = f64::from(half_extents.x) * f64::from(half_extents.x);
        let hy2 = f64::from(half_extents.y) * f64::from(half_extents.y);
        let hz2 = f64::from(half_extents.z) * f64::from(half_extents.z);
        Self::new(Vec3::new(
            (m * (hy2 + hz2)) as f32,
            (m * (hx2 + hz2)) as f32,
            (m * (hx2 + hy2)) as f32,
        ))
    }

    /// Principal moments for a uniform thin solid disk of mass `mass` (`kg`) and `radius` (`m`)
    /// with symmetry axis along local `+Z` (`Ix = Iy = 1/4 m r^2`, `Iz = 1/2 m r^2`).
    pub fn solid_disk_z(mass: f32, radius: f32) -> Self {
        let mr2 = f64::from(mass) * f64::from(radius) * f64::from(radius);
        let i_perp = (0.25 * mr2) as f32;
        let i_axis = (0.5 * mr2) as f32;
        Self::new(Vec3::new(i_perp, i_perp, i_axis))
    }

    /// Principal moments for a uniform solid cylinder of mass `mass` (`kg`), `radius` (`m`),
    /// and `half_height` (`m`) aligned along local `+Y` (`Iy = 1/2 m r^2`,
    /// `Ix = Iz = 1/4 m r^2 + 1/3 m h^2`).
    pub fn solid_cylinder_y(mass: f32, radius: f32, half_height: f32) -> Self {
        let m = f64::from(mass);
        let r2 = f64::from(radius) * f64::from(radius);
        let h2 = f64::from(half_height) * f64::from(half_height);
        let i_axis = (0.5 * m * r2) as f32;
        let i_perp = (0.25 * m * r2 + (m * h2) / 3.0) as f32;
        Self::new(Vec3::new(i_perp, i_axis, i_perp))
    }

    /// Builder setting the local principal inertia frame orientation (must be unit length).
    pub fn with_inertia_frame(mut self, inertia_frame: Quat) -> Self {
        self.inertia_frame = inertia_frame;
        self
    }

    /// Builder setting initial world-space angular velocity (`rad/s`).
    pub fn with_angular_velocity(mut self, angular_velocity: Vec3) -> Self {
        self.angular_velocity = angular_velocity;
        self
    }

    /// Builder setting angular velocity damping (`1/s`, `0.0..=100.0`).
    pub fn with_angular_damping(mut self, angular_damping: f32) -> Self {
        self.angular_damping = angular_damping;
        self
    }

    /// Builder setting maximum angular speed magnitude (`rad/s`, `0.0..=1_000.0`).
    pub fn with_max_angular_speed(mut self, max_angular_speed: f32) -> Self {
        self.max_angular_speed = max_angular_speed;
        self
    }

    /// Adds an external world-space torque (`N*m`) to be integrated on the next step.
    pub fn apply_torque(&mut self, tau: Vec3) {
        self.torque += tau;
    }

    /// Adds an instantaneous world-space angular impulse (`N*m*s`) to be applied on the next step.
    pub fn apply_angular_impulse(&mut self, j_ang: Vec3) {
        self.angular_impulse += j_ang;
    }

    /// Computes world-space angular momentum `L = I_world * angular_velocity` (`kg*m^2/s`)
    /// in `f64` precision for diagnostics and conservation checks.
    pub fn world_angular_momentum(&self, body_rotation: Quat) -> Vec3 {
        let q_b = crate::angular::quat_to_f64(body_rotation);
        let q_f = crate::angular::quat_to_f64(self.inertia_frame);
        let i_world = crate::angular::world_tensor_from_principal(
            q_b,
            q_f,
            crate::angular::v3_to_f64(self.inertia),
        );
        crate::angular::f64_to_v3(crate::angular::mat3_mul_vec3(
            i_world,
            crate::angular::v3_to_f64(self.angular_velocity),
        ))
    }

    /// Validates numeric fields strictly against declared `reflect!` bounds and checks
    /// that `inertia_frame` is finite and unit length (`|len^2 - 1| <= 1e-2`).
    pub fn validate(&self, entity: Entity) -> Result<Quat, Error> {
        if !vec3_in_range(self.inertia, MIN_INERTIA_MOMENT, MAX_INERTIA_MOMENT) {
            return Err(physics_err(format!(
                "entity {:?} AngularBody inertia={:?} must be finite and in [{MIN_INERTIA_MOMENT}, {MAX_INERTIA_MOMENT}]",
                entity, self.inertia
            )));
        }
        let q = self.inertia_frame;
        if !q.x.is_finite() || !q.y.is_finite() || !q.z.is_finite() || !q.w.is_finite() {
            return Err(physics_err(format!(
                "entity {:?} AngularBody inertia_frame={:?} must be finite",
                entity, q
            )));
        }
        let l2 = spatial::dot4(q, q);
        if !l2.is_finite() || (l2 - 1.0).abs() > 1.0e-2 {
            return Err(physics_err(format!(
                "entity {:?} AngularBody inertia_frame={:?} must be a unit quaternion (len^2={l2})",
                entity, q
            )));
        }
        if !vec3_in_range(self.angular_velocity, -1_000.0, 1_000.0) {
            return Err(physics_err(format!(
                "entity {:?} AngularBody angular_velocity={:?} must be finite and in [-1000.0, 1000.0]",
                entity, self.angular_velocity
            )));
        }
        if !vec3_in_range(self.torque, -1_000_000.0, 1_000_000.0) {
            return Err(physics_err(format!(
                "entity {:?} AngularBody torque={:?} must be finite and in [-1000000.0, 1000000.0]",
                entity, self.torque
            )));
        }
        if !vec3_in_range(self.angular_impulse, -1_000_000.0, 1_000_000.0) {
            return Err(physics_err(format!(
                "entity {:?} AngularBody angular_impulse={:?} must be finite and in [-1000000.0, 1000000.0]",
                entity, self.angular_impulse
            )));
        }
        if !self.angular_damping.is_finite() || !(0.0..=100.0).contains(&self.angular_damping) {
            return Err(physics_err(format!(
                "entity {:?} AngularBody angular_damping={} must be finite and in [0.0, 100.0]",
                entity, self.angular_damping
            )));
        }
        if !self.max_angular_speed.is_finite() || !(0.0..=1_000.0).contains(&self.max_angular_speed)
        {
            return Err(physics_err(format!(
                "entity {:?} AngularBody max_angular_speed={} must be finite and in [0.0, 1000.0]",
                entity, self.max_angular_speed
            )));
        }
        Ok(spatial::normalize4(q))
    }
}

/// Computes the instantaneous world-space velocity (`m/s`) of a point `world_point` rigidly
/// attached to a body with center of mass `com_pos`, linear velocity `linear_velocity`, and
/// world-space angular velocity `angular_velocity`: `v + omega × (world_point - com_pos)`.
pub fn velocity_at_point(
    linear_velocity: Vec3,
    angular_velocity: Vec3,
    com_pos: Vec3,
    world_point: Vec3,
) -> Vec3 {
    let r = crate::angular::sub3(
        crate::angular::v3_to_f64(world_point),
        crate::angular::v3_to_f64(com_pos),
    );
    crate::angular::f64_to_v3(crate::angular::point_velocity_f64(
        crate::angular::v3_to_f64(linear_velocity),
        crate::angular::v3_to_f64(angular_velocity),
        r,
    ))
}

/// Queues a world-space instantaneous impulse `world_impulse` (`N*s`) applied at
/// `world_point` (`m`) on a rigid body whose center of mass is `com_pos`, adding both linear
/// impulse `J` to `rb` and angular impulse `(world_point - com_pos) × J` to `ang`.
pub fn apply_impulse_at_point(
    rb: &mut RigidBody,
    ang: &mut AngularBody,
    com_pos: Vec3,
    world_impulse: Vec3,
    world_point: Vec3,
) {
    let r = crate::angular::sub3(
        crate::angular::v3_to_f64(world_point),
        crate::angular::v3_to_f64(com_pos),
    );
    let j = crate::angular::v3_to_f64(world_impulse);
    let j_ang = crate::angular::f64_to_v3(crate::angular::cross3(r, j));
    rb.apply_impulse(world_impulse);
    ang.apply_angular_impulse(j_ang);
}

/// Queues a world-space force `world_force` (`N`) applied at `world_point` (`m`) on a rigid
/// body whose center of mass is `com_pos`, adding both linear force `F` to `rb` and world
/// torque `(world_point - com_pos) × F` to `ang`.
pub fn apply_force_at_point(
    rb: &mut RigidBody,
    ang: &mut AngularBody,
    com_pos: Vec3,
    world_force: Vec3,
    world_point: Vec3,
) {
    let r = crate::angular::sub3(
        crate::angular::v3_to_f64(world_point),
        crate::angular::v3_to_f64(com_pos),
    );
    let f = crate::angular::v3_to_f64(world_force);
    let tau = crate::angular::f64_to_v3(crate::angular::cross3(r, f));
    rb.apply_force(world_force);
    ang.apply_torque(tau);
}

reflect! {
    /// Analytical 3D collision shape component paired with [`Transform`].
    pub struct Collider {
        /// Primitive geometry kind (`Sphere`, `Box`, `Capsule`, or `Cylinder`).
        pub shape: ShapeKind = ShapeKind::Box,
        /// Half-extents along local X, Y, Z for `ShapeKind::Box`.
        pub half_extents: Vec3 ["m"] [0.001..=10_000.0] = Vec3::splat(0.5),
        /// Radius for `ShapeKind::Sphere`, `ShapeKind::Capsule`, and `ShapeKind::Cylinder`.
        pub radius: f32 ["m"] [0.001..=10_000.0] = 0.5,
        /// Half-height along local `+Y` for `ShapeKind::Capsule` (total height = `2 * (half_height + radius)`) and `ShapeKind::Cylinder` (`>= MIN_CYLINDER_HALF_HEIGHT`, total height = `2 * half_height`).
        pub half_height: f32 ["m"] [0.0..=10_000.0] = 0.5,
        /// Local center offset rotated by [`Transform::rotation`] and added to [`Transform::translation`].
        pub offset: Vec3 ["m"] [-10_000.0..=10_000.0] = Vec3::ZERO,
        /// Collision layer bitmask (`0` never collides).
        pub layer: u32 = 1,
        /// Collision interaction bitmask (pair interacts iff `(a.layer & b.mask) != 0 && (b.layer & a.mask) != 0`).
        pub mask: u32 = 0xffff_ffff,
        /// When `true`, emits [`ContactEvent`]s without applying solid impulse or positional separation.
        pub sensor: bool = false,
    }
}

impl Collider {
    /// Creates a sphere collider with radius `r` (`m`).
    pub fn sphere(radius: f32) -> Self {
        Self {
            shape: ShapeKind::Sphere,
            radius,
            ..Self::default()
        }
    }

    /// Creates an oriented box collider with half-extents `(hx, hy, hz)` (`m`).
    pub fn cuboid(hx: f32, hy: f32, hz: f32) -> Self {
        Self {
            shape: ShapeKind::Box,
            half_extents: Vec3::new(hx, hy, hz),
            ..Self::default()
        }
    }

    /// Creates a capsule collider with `radius` and segment `half_height` (`m`).
    ///
    /// Total height along local `+Y` is `2.0 * (half_height + radius)`.
    pub fn capsule(radius: f32, half_height: f32) -> Self {
        Self {
            shape: ShapeKind::Capsule,
            radius,
            half_height,
            ..Self::default()
        }
    }

    /// Creates a flat-ended circular cylinder (or thin disk) collider along local `+Y`
    /// with circular `radius` (`[0.001, 10_000.0]` m) and axial `half_height`
    /// (`[MIN_CYLINDER_HALF_HEIGHT, 10_000.0]` m; total height is `2.0 * half_height`).
    pub fn cylinder(radius: f32, half_height: f32) -> Self {
        Self {
            shape: ShapeKind::Cylinder,
            radius,
            half_height,
            ..Self::default()
        }
    }

    /// Sets the local offset from [`Transform::translation`].
    pub fn with_offset(mut self, offset: Vec3) -> Self {
        self.offset = offset;
        self
    }

    /// Sets collision `layer` and `mask` bitmasks.
    pub fn with_layer_mask(mut self, layer: u32, mask: u32) -> Self {
        self.layer = layer;
        self.mask = mask;
        self
    }

    /// Marks this collider as a non-solid sensor trigger.
    pub fn as_sensor(mut self) -> Self {
        self.sensor = true;
        self
    }

    /// Returns `true` if `self` and `other` pass mutual layer/mask filtering.
    #[inline]
    pub fn collides_with(&self, other: &Self) -> bool {
        (self.layer & other.mask) != 0 && (other.layer & self.mask) != 0
    }

    /// Smallest positive characteristic extent used for anti-tunneling step sizing.
    pub fn min_extent(&self) -> f32 {
        match self.shape {
            ShapeKind::Sphere | ShapeKind::Capsule => self.radius,
            ShapeKind::Box => dmath::min(
                self.half_extents.x,
                dmath::min(self.half_extents.y, self.half_extents.z),
            ),
            ShapeKind::Cylinder => dmath::min(self.radius, self.half_height),
        }
    }

    /// Validates shape dimensions and local offset strictly against `reflect!` `[lo..=hi]` ranges.
    pub fn validate(&self, entity: Entity) -> Result<(), Error> {
        if !vec3_in_range(self.offset, -10_000.0, 10_000.0) {
            return Err(physics_err(format!(
                "entity {:?} Collider offset={:?} must be finite and in [-10000.0, 10000.0]",
                entity, self.offset
            )));
        }
        if !self.radius.is_finite() || !(0.001..=10_000.0).contains(&self.radius) {
            return Err(physics_err(format!(
                "entity {:?} Collider radius={} must be finite and in [0.001, 10000.0]",
                entity, self.radius
            )));
        }
        if !vec3_in_range(self.half_extents, 0.001, 10_000.0) {
            return Err(physics_err(format!(
                "entity {:?} Collider half_extents={:?} must be finite and in [0.001, 10000.0]",
                entity, self.half_extents
            )));
        }
        if !self.half_height.is_finite() || !(0.0..=10_000.0).contains(&self.half_height) {
            return Err(physics_err(format!(
                "entity {:?} Collider half_height={} must be finite and in [0.0, 10000.0]",
                entity, self.half_height
            )));
        }
        if self.shape == ShapeKind::Cylinder
            && self.half_height < crate::cylinder::MIN_CYLINDER_HALF_HEIGHT
        {
            return Err(physics_err(format!(
                "entity {:?} Cylinder Collider half_height={} must be >= {} m",
                entity,
                self.half_height,
                crate::cylinder::MIN_CYLINDER_HALF_HEIGHT
            )));
        }
        Ok(())
    }

    /// Computes the world-space center of this collider given `transform`.
    #[inline]
    pub fn world_center(&self, transform: &Transform) -> Vec3 {
        let rot = spatial::normalize4_or_identity(transform.rotation);
        transform.translation + spatial::quat_rotate_vec3(rot, self.offset)
    }

    /// Computes the tight world-space AABB for this collider at `transform`.
    pub fn world_aabb(&self, transform: &Transform) -> Aabb3 {
        let rot = spatial::normalize4_or_identity(transform.rotation);
        let center = transform.translation + spatial::quat_rotate_vec3(rot, self.offset);
        match self.shape {
            ShapeKind::Sphere => Aabb3 {
                min: center - Vec3::splat(self.radius),
                max: center + Vec3::splat(self.radius),
            },
            ShapeKind::Box => {
                let ax = spatial::quat_rotate_vec3(rot, Vec3::X);
                let ay = spatial::quat_rotate_vec3(rot, Vec3::Y);
                let az = spatial::quat_rotate_vec3(rot, Vec3::Z);
                let he = self.half_extents;
                let wx = ax.x.abs() * he.x + ay.x.abs() * he.y + az.x.abs() * he.z;
                let wy = ax.y.abs() * he.x + ay.y.abs() * he.y + az.y.abs() * he.z;
                let wz = ax.z.abs() * he.x + ay.z.abs() * he.y + az.z.abs() * he.z;
                let ext = Vec3::new(wx, wy, wz);
                Aabb3 {
                    min: center - ext,
                    max: center + ext,
                }
            }
            ShapeKind::Capsule => {
                let up = spatial::quat_rotate_vec3(rot, Vec3::Y) * self.half_height;
                let p0 = center - up;
                let p1 = center + up;
                let r = Vec3::splat(self.radius);
                Aabb3 {
                    min: Vec3::new(
                        dmath::min(p0.x, p1.x),
                        dmath::min(p0.y, p1.y),
                        dmath::min(p0.z, p1.z),
                    ) - r,
                    max: Vec3::new(
                        dmath::max(p0.x, p1.x),
                        dmath::max(p0.y, p1.y),
                        dmath::max(p0.z, p1.z),
                    ) + r,
                }
            }
            ShapeKind::Cylinder => {
                crate::cylinder::cylinder_aabb(center, self.half_height, self.radius, rot)
            }
        }
    }
}

reflect! {
    /// Clean-room deterministic swept/iterative 3D character controller.
    ///
    /// Attach alongside [`Transform`] and [`Collider`] (typically `Capsule`,
    /// `Box`, or `Sphere`). Gameplay systems set `desired_velocity` and call
    /// [`CharacterController::request_jump`]; `physics::step` resolves wall
    /// sliding, step-up climbing, slope limits, gravity, and ceiling stops.
    pub struct CharacterController {
        /// Desired horizontal/3D movement velocity supplied by gameplay logic.
        pub desired_velocity: Vec3 ["m/s"] [-500.0..=500.0] = Vec3::ZERO,
        /// Vertical velocity managed by gravity, jumps, ground landing, and ceiling hits.
        pub vertical_velocity: f32 ["m/s"] [-500.0..=500.0] = 0.0,
        /// Maximum walkable slope angle in degrees (`0..=89`).
        pub max_slope_deg: f32 ["deg"] [0.0..=89.0] = 45.0,
        /// Maximum curb/stair height climbed automatically while grounded.
        pub step_height: f32 ["m"] [0.0..=5.0] = 0.35,
        /// Small separation margin preventing numerical grazing stickiness.
        pub skin_width: f32 ["m"] [0.0001..=0.25] = 0.005,
        /// Multiplier on [`PhysicsConfig::gravity`] vertical acceleration.
        pub gravity_scale: f32 [-10.0..=10.0] = 1.0,
        /// One-shot upward jump velocity consumed on the next physics tick (when `> 0.0`).
        pub jump_impulse: f32 ["m/s"] [0.0..=500.0] = 0.0,
        /// `true` when resting on a walkable floor surface (`normal.y >= cos(max_slope_deg)`).
        pub grounded: bool = false,
        /// Surface normal of the current walkable ground contact (`Vec3::Y` when airborne).
        pub ground_normal: Vec3 = Vec3::Y,
        /// Supporting ground entity (`None` when airborne or resting on analytic `floor_y`).
        pub ground_entity: Option<Entity> = None,
        /// `true` if upward motion was blocked by an overhead ceiling on the last tick.
        pub ceiling_hit: bool = false,
        /// `true` if horizontal motion hit a steep/vertical wall on the last tick.
        pub wall_hit: bool = false,
        /// Last wall contact normal encountered during horizontal collide-and-slide.
        pub wall_normal: Vec3 = Vec3::ZERO,
    }
}

impl CharacterController {
    /// Queues a one-shot upward jump speed (`m/s`) applied on the next physics step.
    ///
    /// Applies unconditionally on the next step regardless of `grounded` (gameplay
    /// systems should check `cc.grounded` before calling if mid-air jumps are disallowed).
    /// Non-finite inputs are ignored.
    pub fn request_jump(&mut self, speed: f32) {
        if speed.is_finite() {
            self.jump_impulse = dmath::max(self.jump_impulse, dmath::clamp(speed, 0.0, 500.0));
        }
    }

    /// Minimum `normal.y` considered walkable ground (`cos(max_slope_deg)`).
    pub fn min_ground_ny(&self) -> f32 {
        let rad = dmath::clamp(self.max_slope_deg, 0.0, 89.0) * (std::f32::consts::PI / 180.0);
        dmath::cos(rad)
    }

    /// Validates numeric fields strictly against declared `reflect!` `[lo..=hi]` ranges.
    pub fn validate(&self, entity: Entity) -> Result<(), Error> {
        if !vec3_in_range(self.desired_velocity, -500.0, 500.0) {
            return Err(physics_err(format!(
                "entity {:?} CharacterController desired_velocity={:?} must be finite and in [-500.0, 500.0]",
                entity, self.desired_velocity
            )));
        }
        if !self.vertical_velocity.is_finite()
            || !(-500.0..=500.0).contains(&self.vertical_velocity)
        {
            return Err(physics_err(format!(
                "entity {:?} CharacterController vertical_velocity={} must be finite and in [-500.0, 500.0]",
                entity, self.vertical_velocity
            )));
        }
        if !self.max_slope_deg.is_finite() || !(0.0..=89.0).contains(&self.max_slope_deg) {
            return Err(physics_err(format!(
                "entity {:?} CharacterController max_slope_deg={} must be finite and in [0.0, 89.0]",
                entity, self.max_slope_deg
            )));
        }
        if !self.step_height.is_finite() || !(0.0..=5.0).contains(&self.step_height) {
            return Err(physics_err(format!(
                "entity {:?} CharacterController step_height={} must be finite and in [0.0, 5.0]",
                entity, self.step_height
            )));
        }
        if !self.skin_width.is_finite() || !(0.0001..=0.25).contains(&self.skin_width) {
            return Err(physics_err(format!(
                "entity {:?} CharacterController skin_width={} must be finite and in [0.0001, 0.25]",
                entity, self.skin_width
            )));
        }
        if !self.gravity_scale.is_finite() || !(-10.0..=10.0).contains(&self.gravity_scale) {
            return Err(physics_err(format!(
                "entity {:?} CharacterController gravity_scale={} must be finite and in [-10.0, 10.0]",
                entity, self.gravity_scale
            )));
        }
        if !self.jump_impulse.is_finite() || !(0.0..=500.0).contains(&self.jump_impulse) {
            return Err(physics_err(format!(
                "entity {:?} CharacterController jump_impulse={} must be finite and in [0.0, 500.0]",
                entity, self.jump_impulse
            )));
        }
        if !self.ground_normal.is_finite() || !self.wall_normal.is_finite() {
            return Err(physics_err(format!(
                "entity {:?} CharacterController contains non-finite surface normal",
                entity
            )));
        }
        Ok(())
    }
}

reflect! {
    /// Global deterministic physics solver configuration resource.
    pub struct PhysicsConfig {
        /// World gravitational acceleration (`m/s^2`, default `-9.81` on Y).
        pub gravity: Vec3 ["m/s^2"] [-1000.0..=1000.0] = Vec3::new(0.0, -9.81, 0.0),
        /// Fixed deterministic substeps executed per simulation tick (`1..=16`).
        pub substeps: u32 [1..=16] = 2,
        /// Projected Gauss-Seidel velocity solver iterations per substep (`1..=32`); also scales the stateless per-island positional projection iteration cap (`min(4 * solver_iterations, 64)`) for unconstrained contact islands (dynamic islands coupled to enabled `DistanceConstraint`s use the fixed 4-pass interleaved rigid+contact pass).
        pub solver_iterations: u32 [1..=32] = 6,
        /// Positional depenetration fraction applied per substep (`0.0..=1.0`; `0.0` disables positional separation).
        pub baumgarte: f32 [0.0..=1.0] = 0.25,
        /// Small penetration allowance (`m`) before positional separation engages.
        pub slop: f32 ["m"] [0.0..=0.5] = 0.002,
        /// Maximum linear body speed clamp (`m/s`) preventing numerical blowup.
        pub max_speed: f32 ["m/s"] [0.1..=10_000.0] = 500.0,
        /// Minimum contact `normal.y` marking a [`RigidBody`] as `grounded`.
        pub min_ground_ny: f32 [0.0..=1.0] = 0.707,
        /// Minimum closing speed (`m/s`) below which restitution is zeroed to stop micro-bounce.
        pub restitution_threshold: f32 ["m/s"] [0.0..=100.0] = 1.0,
        /// Optional infinite horizontal floor plane at `y = floor_y` (`None` disables).
        pub floor_y: Option<f32> ["m"] [-1_000_000.0..=1_000_000.0] = None,
    }
}

impl PhysicsConfig {
    /// Validates all solver configuration parameters strictly against `reflect!` ranges.
    pub fn validate(&self) -> Result<(), Error> {
        if !vec3_in_range(self.gravity, -1000.0, 1000.0) {
            return Err(physics_err(format!(
                "PhysicsConfig.gravity={:?} must be finite and in [-1000.0, 1000.0]",
                self.gravity
            )));
        }
        if let Some(fy) = self.floor_y
            && (!fy.is_finite() || !(-1_000_000.0..=1_000_000.0).contains(&fy))
        {
            return Err(physics_err(format!(
                "PhysicsConfig.floor_y={fy} must be finite and in [-1000000.0, 1000000.0]"
            )));
        }
        if !(1..=16).contains(&self.substeps) {
            return Err(physics_err(format!(
                "PhysicsConfig.substeps={} must be in 1..=16",
                self.substeps
            )));
        }
        if !(1..=32).contains(&self.solver_iterations) {
            return Err(physics_err(format!(
                "PhysicsConfig.solver_iterations={} must be in 1..=32",
                self.solver_iterations
            )));
        }
        if !self.baumgarte.is_finite() || !(0.0..=1.0).contains(&self.baumgarte) {
            return Err(physics_err(format!(
                "PhysicsConfig.baumgarte={} must be finite and in [0.0, 1.0]",
                self.baumgarte
            )));
        }
        if !self.slop.is_finite() || !(0.0..=0.5).contains(&self.slop) {
            return Err(physics_err(format!(
                "PhysicsConfig.slop={} must be finite and in [0.0, 0.5]",
                self.slop
            )));
        }
        if !self.max_speed.is_finite() || !(0.1..=10_000.0).contains(&self.max_speed) {
            return Err(physics_err(format!(
                "PhysicsConfig.max_speed={} must be finite and in [0.1, 10000.0]",
                self.max_speed
            )));
        }
        if !self.min_ground_ny.is_finite() || !(0.0..=1.0).contains(&self.min_ground_ny) {
            return Err(physics_err(format!(
                "PhysicsConfig.min_ground_ny={} must be finite and in [0.0, 1.0]",
                self.min_ground_ny
            )));
        }
        if !self.restitution_threshold.is_finite()
            || !(0.0..=100.0).contains(&self.restitution_threshold)
        {
            return Err(physics_err(format!(
                "PhysicsConfig.restitution_threshold={} must be finite and in [0.0, 100.0]",
                self.restitution_threshold
            )));
        }
        Ok(())
    }
}

reflect! {
    /// Deterministic physics step telemetry resource for agent inspection and assertions.
    pub struct PhysicsTelemetry {
        /// Total non-paused physics ticks executed.
        pub steps: u64 = 0,
        /// Number of solid bodies simulated on the last tick.
        pub active_bodies: u32 = 0,
        /// Number of character controllers simulated on the last tick.
        pub active_characters: u32 = 0,
        /// Number of broadphase candidate pairs tested on the last tick.
        pub broadphase_pairs: u32 = 0,
        /// Number of deduplicated contacts emitted on the last tick.
        pub contact_count: u32 = 0,
        /// Maximum true post-step solid contact penetration measured on final poses (`m`).
        pub max_penetration: f32 ["m"] [0.0..=10_000.0] = 0.0,
    }
}

reflect! {
    /// Deterministic contact event emitted by `physics::step` in canonical `(a, b)` order.
    pub struct ContactEvent {
        /// Primary contacting entity (always `a < b` when `b` is `Some(ent)`).
        pub a: Entity = Entity::default(),
        /// Counterpart entity (`None` when contacting the analytic `PhysicsConfig::floor_y` plane).
        pub b: Option<Entity> = None,
        /// Unit contact normal pointing from `b` toward `a` (separation direction for `a`).
        pub normal: Vec3 = Vec3::Y,
        /// World-space representative contact point.
        pub point: Vec3 ["m"] = Vec3::ZERO,
        /// Penetration depth (`>= 0.0`).
        pub depth: f32 ["m"] [0.0..=10_000.0] = 0.0,
        /// Total accumulated normal impulse resolved across substeps (`0.0` for sensors).
        pub normal_impulse: f32 ["N*s"] [0.0..=1_000_000.0] = 0.0,
        /// `true` when either collider is marked `sensor = true`.
        pub sensor: bool = false,
    }
}

reflect! {
    /// Opt-in, replay-safe per-substep rigid-body contact event emitted by `physics::step`
    /// when registered (via [`crate::SUBSTEP_CONTACTS_PLUGIN`] or
    /// `App::event::<SubstepContactEvent>()`).
    ///
    /// Unlike host-only [`crate::ContactImpulseTrace`] (which is hash-invisible and excluded
    /// from snapshots/replays), `SubstepContactEvent` is a first-class reflected ECS event
    /// hashed into `Sim::hash()`, persisted across `Sim::snapshot()`/`Sim::restore()`, and
    /// safe for deterministic gameplay systems (`after = ["physics::step"]`,
    /// `.reads::<SubstepContactEvent>()`).
    ///
    /// Emitted in strict chronological canonical `(substep, a, b)` order (`a < b` whenever
    /// `b` is `Some`, matching [`ContactEvent`]). Covers every rigid-body substep contact
    /// evaluated in step 2 (including sensors with `normal_impulse == 0.0`, dynamic bodies
    /// hitting solid character proxies, and analytic `PhysicsConfig::floor_y` contacts).
    /// `relative_velocity` and `normal_velocity` are captured after substep forces, damping,
    /// and external impulses and strictly **before** the first PGS contact impulse in that
    /// substep.
    pub struct SubstepContactEvent {
        /// Zero-based substep index in `0..PhysicsConfig::substeps` per `physics::step` invocation.
        pub substep: u32 = 0,
        /// Primary contacting entity (always `a < b` when `b` is `Some(ent)`).
        pub a: Entity = Entity::default(),
        /// Counterpart entity (`None` when contacting the analytic `PhysicsConfig::floor_y` plane).
        pub b: Option<Entity> = None,
        /// Unit contact normal pointing from `b` toward `a` (separation direction for `a`).
        pub normal: Vec3 = Vec3::Y,
        /// World-space contact point (`m`) at which this substep contact occurred.
        pub point: Vec3 ["m"] = Vec3::ZERO,
        /// Penetration depth (`>= 0.0`, meters).
        pub depth: f32 ["m"] [0.0..=10_000.0] = 0.0,
        /// Pre-impulse world-space relative contact-point velocity
        /// `(v_a + ω_a × r_a) - (v_b + ω_b × r_b)` (`m/s`), captured after substep forces and
        /// strictly before the first PGS contact impulse in this substep.
        pub relative_velocity: Vec3 ["m/s"] = Vec3::ZERO,
        /// Pre-impulse signed normal component `dot(relative_velocity, normal)` (`m/s`).
        ///
        /// Negative values denote closing (approaching) motion; see [`Self::closing_speed`].
        pub normal_velocity: f32 ["m/s"] = 0.0,
        /// Converged substep PGS normal impulse magnitude (`>= 0.0`, `N·s`, clamped to
        /// `1_000_000.0` matching [`ContactEvent`]; `0.0` for sensors).
        pub normal_impulse: f32 ["N*s"] [0.0..=1_000_000.0] = 0.0,
        /// `true` when either collider is marked `sensor = true`.
        pub sensor: bool = false,
    }
}

impl SubstepContactEvent {
    /// Non-negative incoming closing speed along the contact normal (`max(-normal_velocity, 0.0)`, `m/s`).
    ///
    /// Invariant under swapping entity spawn order. Returns `0.0` when separating or stationary
    /// and propagates `NaN` consistently with [`Self::tangent_speed`].
    #[inline]
    #[must_use]
    pub fn closing_speed(&self) -> f32 {
        if self.normal_velocity.is_nan() {
            return f32::NAN;
        }
        crate::angular::canon_f32(dmath::max(-self.normal_velocity, 0.0))
    }

    /// Pre-impulse tangential sliding velocity at the contact point (`relative_velocity - normal * normal_velocity`, `m/s`).
    ///
    /// Directed as `a` relative to `b` (`v_t,a - v_t,b`); useful for scrape/slide audio scaling.
    #[inline]
    #[must_use]
    pub fn tangent_velocity(&self) -> Vec3 {
        let rv = crate::angular::v3_to_f64(self.relative_velocity);
        let n = crate::angular::v3_to_f64(self.normal);
        let vn = f64::from(self.normal_velocity);
        crate::trace::canon_vec3_zero(crate::angular::f64_to_v3(crate::angular::sub3(
            rv,
            crate::angular::scale3(n, vn),
        )))
    }

    /// Non-negative pre-impulse tangential sliding speed at the contact point (`m/s`).
    ///
    /// Invariant under swapping entity spawn order.
    #[inline]
    #[must_use]
    pub fn tangent_speed(&self) -> f32 {
        let vt = self.tangent_velocity();
        let x = f64::from(vt.x);
        let y = f64::from(vt.y);
        let z = f64::from(vt.z);
        crate::angular::canon_f32((x * x + y * y + z * z).sqrt() as f32)
    }

    /// Returns `true` iff `entity` is either side (`a` or `b`) of this contact.
    #[inline]
    #[must_use]
    pub fn involves(&self, entity: Entity) -> bool {
        self.a == entity || self.b == Some(entity)
    }

    /// Returns `Some(counterpart)` (`Some(None)` for the analytic floor plane) if `entity`
    /// is part of this contact, or `None` if `entity` is unrelated.
    #[inline]
    #[must_use]
    pub fn other(&self, entity: Entity) -> Option<Option<Entity>> {
        if self.a == entity {
            Some(self.b)
        } else if self.b == Some(entity) {
            Some(Some(self.a))
        } else {
            None
        }
    }

    /// Pre-impulse world-space relative contact-point velocity of `entity` minus its
    /// counterpart (`v_entity - v_other`, flipping sign automatically when `entity == b`),
    /// or `None` if `entity` is not part of this contact.
    #[inline]
    #[must_use]
    pub fn relative_velocity_of(&self, entity: Entity) -> Option<Vec3> {
        if self.a == entity {
            Some(crate::trace::canon_vec3_zero(self.relative_velocity))
        } else if self.b == Some(entity) {
            Some(crate::trace::canon_vec3_zero(-self.relative_velocity))
        } else {
            None
        }
    }
}

/// Validates that `transform` has finite translation, finite non-zero rotation, and unit scale.
///
/// Physics shapes are sized exclusively by [`Collider`] dimensions (`half_extents`,
/// `radius`, `half_height`); non-unit `Transform::scale` is rejected loudly with `E-PHYSICS`
/// so render transforms and collision shapes never silently diverge.
pub fn validate_transform(entity: Entity, transform: &Transform) -> Result<Quat, Error> {
    if !transform.translation.is_finite()
        || !transform.rotation.x.is_finite()
        || !transform.rotation.y.is_finite()
        || !transform.rotation.z.is_finite()
        || !transform.rotation.w.is_finite()
        || !transform.scale.is_finite()
    {
        return Err(physics_err(format!(
            "entity {:?} Transform contains non-finite component",
            entity
        )));
    }
    if (transform.scale.x - 1.0).abs() > 1e-4
        || (transform.scale.y - 1.0).abs() > 1e-4
        || (transform.scale.z - 1.0).abs() > 1e-4
    {
        return Err(physics_err(format!(
            "entity {:?} Transform.scale={:?} must be Vec3::ONE for physics entities (size collision shapes via Collider half_extents/radius/half_height instead)",
            entity, transform.scale
        )));
    }
    spatial::try_normalize4(transform.rotation).ok_or_else(|| {
        physics_err(format!(
            "entity {:?} Transform.rotation has degenerate zero length",
            entity
        ))
    })
}
