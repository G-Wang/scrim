//! Clean, strongly-typed Rust Render IR (`Frame`, `Camera`, `Environment`,
//! `DirectionalLight`, `PointLight`, `Material`, `Primitive`, `Instance`).
//!
//! Replaces stringly-typed JSON scene trees with explicit, validated Rust
//! structures. JSON is produced strictly on demand via [`Frame::to_inspect_json`]
//! for agent diagnostics — never mutated as live frame state.
//!
//! [`Frame::ir_hash`] computes a bit-exact cross-architecture (`x86_64 == arm64`)
//! FNV-1a digest of the validated Render IR, proving the `sim -> view`
//! extraction boundary is deterministic before any GPU draw call runs.

use crate::mesh::skin::{
    MAX_SKIN_BONES, SkinInfluence, validate_and_bounds_skinned, validate_skin_influences,
    validate_skin_palette,
};
use crate::mesh::{
    Aabb, MAX_INDICES_PER_MESH, MAX_VERTICES_PER_MESH, MeshData, Vertex, primitive_local_aabb,
};
use crate::surface_shader::{MAX_SURFACE_SHADERS, SurfaceShaderData};
use scrim_core::glam::{Mat4, Quat, Vec2, Vec3, Vec4};
use scrim_core::{Error, Sim, Value};
use scrim_math::dmath;
use scrim_math::hash::Fnv1a64;
use scrim_math::spatial;
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::collections::BTreeMap;
use std::f32::consts::PI;

/// Maximum point lights supported per frame.
pub const MAX_POINT_LIGHTS: usize = 8;
/// Maximum shadow-casting point lights supported per frame (`6 × 4` cube atlas).
pub const MAX_SHADOWED_POINT_LIGHTS: usize = 4;
/// Maximum rectangular LTC area lights supported per frame.
pub const MAX_AREA_LIGHTS: usize = 8;
/// Maximum analytical local fog volumes supported per HDR frame.
pub const MAX_LOCAL_FOG_VOLUMES: usize = 8;
/// Maximum shadow-map raymarch steps allowed for directional sun shafts.
pub const MAX_SUN_SHAFT_STEPS: u32 = 32;
/// Maximum draw instances accepted per frame.
pub const MAX_INSTANCES: usize = 65_536;
/// Maximum custom meshes registered per frame.
pub const MAX_CUSTOM_MESHES: usize = 1_024;
/// Maximum tessellation segments/rings/subdivisions for procedural primitives.
pub const MAX_PRIMITIVE_DETAIL: u16 = 256;
/// Maximum distinct skin palettes registered in a single frame.
pub const MAX_SKIN_PALETTES: usize = 256;
/// Maximum total joint matrices across all skin palettes in a single frame (1 MiB raw).
pub const MAX_FRAME_SKIN_MATRICES: usize = 16_384;
/// Maximum total skin influence stream bytes registered across all custom meshes in a frame (64 MiB).
pub const MAX_FRAME_SKIN_INFLUENCE_BYTES: usize = 64 * 1024 * 1024;
/// Maximum total independent lightmap UV stream bytes registered across all custom meshes in a frame (32 MiB).
pub const MAX_FRAME_LIGHTMAP_UV_BYTES: usize = 32 * 1024 * 1024;

/// Constructs a prescriptive `E-RENDER` error.
#[inline]
pub fn render_err(msg: impl Into<String>) -> Error {
    Error::new("E-RENDER", msg)
}

/// Pure read-only extraction function from immutable [`Sim`] state to a typed [`Frame`].
///
/// Taking `&Sim` guarantees rendering can never mutate simulation state or
/// perturb `Sim::hash()`.
pub type ExtractFn = fn(&Sim) -> Result<Frame, Error>;

/// Trait for stateful or closure-based read-only `sim -> Frame` extractors.
pub trait SceneExtractor: Send + Sync {
    fn extract(&self, sim: &Sim) -> Result<Frame, Error>;
}

impl<F> SceneExtractor for F
where
    F: Fn(&Sim) -> Result<Frame, Error> + Send + Sync,
{
    fn extract(&self, sim: &Sim) -> Result<Frame, Error> {
        (self)(sim)
    }
}

/// Perspective camera in right-handed Y-up world coordinates (`+Y` up).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Camera {
    #[serde(with = "crate::mesh::serde_vec3")]
    pub eye: Vec3,
    #[serde(with = "crate::mesh::serde_vec3")]
    pub target: Vec3,
    #[serde(with = "crate::mesh::serde_vec3")]
    pub up: Vec3,
    /// Vertical field of view in degrees (`1.0..=179.0`).
    pub fov_y_deg: f32,
    /// Near clip plane (`> 0.0`).
    pub near: f32,
    /// Far clip plane (`> near`).
    pub far: f32,
}

impl Default for Camera {
    fn default() -> Self {
        Self {
            eye: Vec3::new(0.0, 8.0, 14.0),
            target: Vec3::new(0.0, 1.0, 0.0),
            up: Vec3::Y,
            fov_y_deg: 50.0,
            near: 0.1,
            far: 200.0,
        }
    }
}

impl Camera {
    /// Validates camera parameters against degenerate positions, zero/inverted
    /// clip ranges, out-of-range FOV, or collinear up vectors.
    pub fn validate(&self) -> Result<(), Error> {
        if !vec3_finite(self.eye) || !vec3_finite(self.target) || !vec3_finite(self.up) {
            return Err(render_err("camera contains non-finite vector component"));
        }
        let fwd = self.target - self.eye;
        let fwd_len = fwd.length();
        if !fwd_len.is_finite() || fwd_len <= 1e-6 {
            return Err(render_err(
                "camera `eye` and `target` must not coincide (distance <= 1e-6)",
            ));
        }
        let up_len = self.up.length();
        if !up_len.is_finite() || up_len <= 1e-6 {
            return Err(render_err("camera `up` vector must be non-zero"));
        }
        let fwd_n = fwd / fwd_len;
        let up_n = self.up / up_len;
        let side = fwd_n.cross(up_n);
        if side.length() <= 1e-5 {
            return Err(render_err(
                "camera `up` vector is collinear with viewing direction `target - eye`",
            ));
        }
        if !self.fov_y_deg.is_finite() || !(1.0..=179.0).contains(&self.fov_y_deg) {
            return Err(render_err(format!(
                "camera `fov_y_deg` = {} must be in [1.0, 179.0]",
                self.fov_y_deg
            )));
        }
        if !self.near.is_finite() || self.near <= 0.0 {
            return Err(render_err(format!(
                "camera `near` = {} must be finite and > 0.0",
                self.near
            )));
        }
        if !self.far.is_finite() || self.far <= self.near {
            return Err(render_err(format!(
                "camera `far` = {} must be finite and > near ({})",
                self.far, self.near
            )));
        }
        let inv_range = 1.0 / (self.near - self.far);
        if !inv_range.is_finite()
            || !(self.far * inv_range).is_finite()
            || !(self.near * self.far * inv_range).is_finite()
        {
            return Err(render_err(format!(
                "camera clip range ({}, {}) overflows projection matrix entries",
                self.near, self.far
            )));
        }
        if !mat4_finite(self.view_matrix()) || !mat4_finite(self.projection_matrix(1.0)) {
            return Err(render_err(
                "camera parameters produce non-finite view or projection matrix",
            ));
        }
        Ok(())
    }

    /// Deterministic right-handed look-at view matrix.
    pub fn view_matrix(&self) -> Mat4 {
        let f = (self.target - self.eye).normalize();
        let s = f.cross(self.up.normalize()).normalize();
        let u = s.cross(f);
        Mat4::from_cols(
            Vec4::new(s.x, u.x, -f.x, 0.0),
            Vec4::new(s.y, u.y, -f.y, 0.0),
            Vec4::new(s.z, u.z, -f.z, 0.0),
            Vec4::new(-s.dot(self.eye), -u.dot(self.eye), f.dot(self.eye), 1.0),
        )
    }

    /// Deterministic right-handed perspective projection into WebGPU NDC (`z ∈ [0, 1]`).
    pub fn projection_matrix(&self, aspect: f32) -> Mat4 {
        let half_rad = (self.fov_y_deg * 0.5) * (PI / 180.0);
        let (sin_h, cos_h) = dmath::sin_cos(half_rad);
        let f = cos_h / sin_h;
        let inv_range = 1.0 / (self.near - self.far);
        Mat4::from_cols(
            Vec4::new(f / aspect, 0.0, 0.0, 0.0),
            Vec4::new(0.0, f, 0.0, 0.0),
            Vec4::new(0.0, 0.0, self.far * inv_range, -1.0),
            Vec4::new(0.0, 0.0, self.near * self.far * inv_range, 0.0),
        )
    }

    /// Combined `projection * view` transform for aspect ratio `width / height`.
    pub fn view_projection(&self, width: u32, height: u32) -> Mat4 {
        let aspect = (width as f32) / (height.max(1) as f32);
        self.projection_matrix(aspect) * self.view_matrix()
    }
}

/// Sky dome gradient, hemisphere ambient, and distance fog settings (linear RGB).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Environment {
    pub sky_top: [f32; 3],
    pub sky_horizon: [f32; 3],
    pub ground_color: [f32; 3],
    pub ambient_intensity: f32,
    pub fog_color: [f32; 3],
    pub fog_density: f32,
    /// When `true`, skips the background sky dome pass and clears the color target
    /// to transparent `(0, 0, 0, 0)` for compositing over UI or backdrop art.
    ///
    /// Hemisphere ambient lighting (`sky_top`, `sky_horizon`, `ground_color`) and
    /// geometry distance fog (`fog_*` when `fog_density > 0.0`) still apply to drawn
    /// surfaces. Opaque and alpha-cutout pixels write alpha `1.0`; translucent pixels
    /// accumulate coverage using premultiplied-alpha Porter-Duff OVER
    /// (`rgb = src_rgb * src_a + dst_rgb * (1 - src_a)`, `a = src_a + dst_a * (1 - src_a)`).
    /// On `Unorm` targets (`Renderer::render`), sRGB encoding happens in-shader before
    /// blending; on `*Srgb` host targets (`Renderer::render_to_view`), blending runs in
    /// linear light before hardware sRGB encoding, matching linear-space GPU compositors.
    ///
    /// Cannot be combined with `post_fx.hdr_pipeline` (rejected during [`Frame::validate`]).
    #[serde(default, skip_serializing_if = "is_false")]
    pub transparent_background: bool,
}

impl Default for Environment {
    fn default() -> Self {
        Self {
            sky_top: [0.06, 0.16, 0.42],
            sky_horizon: [0.28, 0.40, 0.56],
            ground_color: [0.06, 0.06, 0.07],
            ambient_intensity: 0.32,
            fog_color: [0.26, 0.37, 0.52],
            fog_density: 0.006,
            transparent_background: false,
        }
    }
}

impl Environment {
    /// Enables or disables transparent background coverage (`(0, 0, 0, 0)` clear,
    /// sky dome skipped, premultiplied-alpha OVER coverage for translucent draws).
    pub fn with_transparent_background(mut self, enabled: bool) -> Self {
        self.transparent_background = enabled;
        self
    }

    pub fn validate(&self) -> Result<(), Error> {
        validate_rgb("environment.sky_top", self.sky_top)?;
        validate_rgb("environment.sky_horizon", self.sky_horizon)?;
        validate_rgb("environment.ground_color", self.ground_color)?;
        validate_rgb("environment.fog_color", self.fog_color)?;
        if !self.ambient_intensity.is_finite() || self.ambient_intensity < 0.0 {
            return Err(render_err(format!(
                "environment.ambient_intensity = {} must be finite and >= 0.0",
                self.ambient_intensity
            )));
        }
        if !self.fog_density.is_finite() || self.fog_density < 0.0 {
            return Err(render_err(format!(
                "environment.fog_density = {} must be finite and >= 0.0",
                self.fog_density
            )));
        }
        Ok(())
    }
}

/// Opt-in directional shadow receiver bias policy (`None` on [`DirectionalLight::shadow_bias`]
/// preserves the legacy `0.02` world-unit normal offset, `0.0015` clip-space depth bias,
/// and `4.0` world-unit minimum orthographic radius floor bit-identically).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "mode", rename_all = "snake_case", deny_unknown_fields)]
pub enum DirectionalShadowBias {
    /// Scale-invariant bias expressed in directional shadow-map texels.
    ///
    /// Also lifts the legacy `4.0` world-unit orthographic shadow radius floor down to
    /// `0.01` with `near = radius * 0.025`, so uniform world-scale changes (e.g. 1:1 metre
    /// tabletop props vs. 10× scaled scenes) keep identical shadow footprints and bias.
    TexelScaled {
        /// Receiver offset along the geometric normal in shadow-map texels (`0.0..=16.0`).
        normal_texels: f32,
        /// Light-ray depth bias in shadow-map texels (`0.0..=16.0`).
        depth_texels: f32,
    },
    /// Explicit world-space normal offset and light-clip depth bias.
    ///
    /// Also lifts the legacy `4.0` world-unit orthographic shadow radius floor down to
    /// `0.01` with `near = radius * 0.025`.
    Fixed {
        /// Receiver offset along the geometric normal in world units (`0.0..=10.0`).
        normal_bias: f32,
        /// Light-clip NDC depth bias (`0.0..=0.1`).
        depth_bias: f32,
    },
}

impl DirectionalShadowBias {
    /// Constructs a scale-invariant texel-scaled directional shadow bias.
    #[must_use]
    pub const fn texel_scaled(normal_texels: f32, depth_texels: f32) -> Self {
        Self::TexelScaled {
            normal_texels,
            depth_texels,
        }
    }

    /// Recommended scale-invariant texel bias (`1.5` normal texels, `2.0` depth texels)
    /// balancing crisp small-scale contact shadows against slope shadow-acne suppression.
    #[must_use]
    pub const fn texel_default() -> Self {
        Self::TexelScaled {
            normal_texels: 1.5,
            depth_texels: 2.0,
        }
    }

    /// Constructs an explicit world-space normal offset and light-clip NDC depth bias.
    #[must_use]
    pub const fn fixed(normal_bias: f32, depth_bias: f32) -> Self {
        Self::Fixed {
            normal_bias,
            depth_bias,
        }
    }

    /// Validates that bias parameters are finite and within safe non-negative bounds.
    pub fn validate(self) -> Result<(), Error> {
        match self {
            Self::TexelScaled {
                normal_texels,
                depth_texels,
            } => {
                if !normal_texels.is_finite() || !(0.0..=16.0).contains(&normal_texels) {
                    return Err(render_err(format!(
                        "sun.shadow_bias.normal_texels = {normal_texels} must be finite in [0.0, 16.0]"
                    )));
                }
                if !depth_texels.is_finite() || !(0.0..=16.0).contains(&depth_texels) {
                    return Err(render_err(format!(
                        "sun.shadow_bias.depth_texels = {depth_texels} must be finite in [0.0, 16.0]"
                    )));
                }
            }
            Self::Fixed {
                normal_bias,
                depth_bias,
            } => {
                if !normal_bias.is_finite() || !(0.0..=10.0).contains(&normal_bias) {
                    return Err(render_err(format!(
                        "sun.shadow_bias.normal_bias = {normal_bias} must be finite in [0.0, 10.0]"
                    )));
                }
                if !depth_bias.is_finite() || !(0.0..=0.1).contains(&depth_bias) {
                    return Err(render_err(format!(
                        "sun.shadow_bias.depth_bias = {depth_bias} must be finite in [0.0, 0.1]"
                    )));
                }
            }
        }
        Ok(())
    }
}

/// Primary directional sun light (with optional PCF shadow map).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DirectionalLight {
    /// Direction rays travel (e.g., `(-0.4, -0.85, -0.35)` shines downward).
    #[serde(with = "crate::mesh::serde_vec3")]
    pub direction: Vec3,
    pub color: [f32; 3],
    pub intensity: f32,
    pub casts_shadow: bool,
    /// Fixed world-space box for the shadow projection. By default the renderer
    /// fits shadow casters every frame, falling back to scene bounds.
    /// See [`Self::with_shadow_bounds`] for coverage limits.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shadow_bounds: Option<Aabb>,
    /// Opt-in receiver bias policy and tight small-scale shadow fit.
    /// `None` preserves the legacy `0.02` world-unit normal offset, `0.0015` clip-space
    /// depth bias, and `4.0` world-unit radius floor bit-identically.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shadow_bias: Option<DirectionalShadowBias>,
}

impl Default for DirectionalLight {
    fn default() -> Self {
        Self {
            direction: Vec3::new(-0.45, -0.82, -0.35),
            color: [1.0, 0.96, 0.88],
            intensity: 2.6,
            casts_shadow: true,
            shadow_bounds: None,
            shadow_bias: None,
        }
    }
}

impl DirectionalLight {
    /// Stabilize the sun projection across frames, cameras and random seeks.
    /// Enclose the relevant casters and receivers. This is a projection fit,
    /// not a filter on which instances cast shadows.
    ///
    /// By default (`shadow_bias == None`), the orthographic half-width and half-height are
    /// `radius = clamp(half_diagonal * 1.15, 4.0, 120.0)` in world units, with `near = 0.1`
    /// and `far = radius * 4.5`. When [`Self::shadow_bias`] is `Some(_)`, the radius floor
    /// lifts down to `0.01` with `near = radius * 0.025` for crisp 1:1 close-up shadows.
    /// The eye is two radii toward the sun from the box center. A large box
    /// can therefore extend outside the projection.
    #[must_use]
    pub fn with_shadow_bounds(mut self, bounds: Aabb) -> Self {
        self.shadow_bounds = Some(bounds);
        self
    }

    /// Sets an opt-in directional shadow receiver bias policy and enables tight
    /// small-scale shadow projection bounds (`radius >= 0.01`, `near = radius * 0.025`).
    #[must_use]
    pub fn with_shadow_bias(mut self, bias: DirectionalShadowBias) -> Self {
        self.shadow_bias = Some(bias);
        self
    }

    pub fn validate(&self) -> Result<(), Error> {
        let len = self.direction.length();
        if !vec3_finite(self.direction) || !len.is_finite() || len <= 1e-6 {
            return Err(render_err(
                "sun.direction must have finite non-zero length without overflow",
            ));
        }
        if let Some(bounds) = self.shadow_bounds {
            if !aabb_finite(bounds) || !bounds.min.cmplt(bounds.max).all() {
                return Err(render_err(
                    "sun.shadow_bounds must be finite with min < max on every axis",
                ));
            }
            if bounds.center_and_half_diagonal().is_none() {
                return Err(render_err(
                    "sun.shadow_bounds center or half-diagonal overflowed",
                ));
            }
        }
        if let Some(bias) = self.shadow_bias {
            bias.validate()?;
        }
        validate_rgb("sun.color", self.color)?;
        if !self.intensity.is_finite() || self.intensity < 0.0 {
            return Err(render_err(format!(
                "sun.intensity = {} must be finite and >= 0.0",
                self.intensity
            )));
        }
        Ok(())
    }
}

/// Local omnidirectional point light with smooth distance attenuation.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PointLight {
    #[serde(with = "crate::mesh::serde_vec3")]
    pub position: Vec3,
    pub color: [f32; 3],
    pub intensity: f32,
    pub range: f32,
    /// When `true`, renders a 6-face rectilinear depth cube atlas for this light
    /// (at most [`MAX_SHADOWED_POINT_LIGHTS`] per frame). Defaults to `false`.
    #[serde(default, skip_serializing_if = "is_false")]
    pub casts_shadow: bool,
}

impl PointLight {
    /// Builder helper to enable or disable cube-atlas shadow casting on this point light.
    #[must_use]
    pub fn with_casts_shadow(mut self, casts_shadow: bool) -> Self {
        self.casts_shadow = casts_shadow;
        self
    }

    pub fn validate(&self, idx: usize) -> Result<(), Error> {
        if !vec3_finite(self.position) {
            return Err(render_err(format!(
                "point_lights[{idx}].position contains non-finite component"
            )));
        }
        validate_rgb(&format!("point_lights[{idx}].color"), self.color)?;
        if !self.intensity.is_finite() || self.intensity < 0.0 {
            return Err(render_err(format!(
                "point_lights[{idx}].intensity = {} must be finite and >= 0.0",
                self.intensity
            )));
        }
        if !self.range.is_finite() || self.range <= 0.0 {
            return Err(render_err(format!(
                "point_lights[{idx}].range = {} must be finite and > 0.0",
                self.range
            )));
        }
        Ok(())
    }
}

/// Opt-in rectangular area light evaluated via Linearly Transformed Cosines (LTC).
///
/// Emits uniform linear radiance `color * intensity` from a rectangle centered at
/// `position`, spanning `[-half_extents[0], +half_extents[0]]` along its local `+X`
/// axis and `[-half_extents[1], +half_extents[1]]` along its local `+Y` axis, with
/// emitting face oriented along local `+Z` rotated by `rotation`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct AreaLight {
    /// World-space rectangle center `[x, y, z]`.
    #[serde(with = "crate::mesh::serde_vec3")]
    pub position: Vec3,
    /// Orientation quaternion `[x, y, z, w]` rotating local `+X` (width), `+Y` (height),
    /// and `+Z` (emitting normal) into world space (default identity: emitting toward `+Z`).
    ///
    /// Note: like [`Instance::rotation`], [`Frame::ir_hash`] hashes the raw quaternion
    /// components directly (with `-0.0` canonicalized), while shading normalizes the
    /// quaternion deterministically before computing world axes.
    #[serde(with = "crate::mesh::serde_quat")]
    pub rotation: Quat,
    /// Positive rectangle half-extents `[half_width, half_height]` in meters (`[1e-4, 10_000.0]`).
    pub half_extents: [f32; 2],
    /// Linear RGB light color (finite `>= 0.0`, default white `[1.0, 1.0, 1.0]`).
    pub color: [f32; 3],
    /// Uniform radiance multiplier (finite `>= 0.0`, default `1.0`).
    pub intensity: f32,
    /// When `true`, both sides of the rectangle emit light; when `false` (default),
    /// only the rotated `+Z` front side emits.
    #[serde(default, skip_serializing_if = "is_false")]
    pub two_sided: bool,
}

impl Default for AreaLight {
    fn default() -> Self {
        Self {
            position: Vec3::ZERO,
            rotation: Quat::IDENTITY,
            half_extents: [1.0, 1.0],
            color: [1.0, 1.0, 1.0],
            intensity: 1.0,
            two_sided: false,
        }
    }
}

impl AreaLight {
    /// Constructs a single-sided rectangular area light at `position` with `[half_width, half_height]`,
    /// linear `color`, and radiance `intensity`, initially emitting along `+Z`.
    #[must_use]
    pub fn new(position: Vec3, half_extents: [f32; 2], color: [f32; 3], intensity: f32) -> Self {
        Self {
            position,
            rotation: Quat::IDENTITY,
            half_extents,
            color,
            intensity,
            two_sided: false,
        }
    }

    /// Builder helper to orient the area light rectangle via a quaternion.
    #[must_use]
    pub fn with_rotation(mut self, rotation: Quat) -> Self {
        self.rotation = rotation;
        self
    }

    /// Builder helper to enable or disable two-sided emission.
    #[must_use]
    pub fn with_two_sided(mut self, two_sided: bool) -> Self {
        self.two_sided = two_sided;
        self
    }

    pub fn validate(&self, idx: usize) -> Result<(), Error> {
        if !vec3_finite(self.position) {
            return Err(render_err(format!(
                "area_lights[{idx}].position contains non-finite component"
            )));
        }
        if !self.position.abs().cmple(Vec3::splat(1.0e18)).all() {
            return Err(render_err(format!(
                "area_lights[{idx}].position exceeds finite world coordinate bound (1e18)"
            )));
        }
        let q_len_sq = spatial::length_squared4(self.rotation);
        if !quat_finite(self.rotation) || !q_len_sq.is_finite() || q_len_sq <= 1e-12 {
            return Err(render_err(format!(
                "area_lights[{idx}].rotation is non-finite, zero-length, or overflowing"
            )));
        }
        for (axis, val) in ["half_width", "half_height"]
            .into_iter()
            .zip(self.half_extents)
        {
            if !val.is_finite() || !(1e-4..=10_000.0).contains(&val) {
                return Err(render_err(format!(
                    "area_lights[{idx}].half_extents.{axis} = {val} must be finite in [1e-4, 10000.0]"
                )));
            }
        }
        // Defense-in-depth finiteness check on expanded world corners.
        let q = spatial::normalize4(self.rotation);
        let rx = (q * Vec3::X) * self.half_extents[0];
        let uy = (q * Vec3::Y) * self.half_extents[1];
        for corner in [
            self.position - rx - uy,
            self.position - rx + uy,
            self.position + rx + uy,
            self.position + rx - uy,
        ] {
            if !vec3_finite(corner) {
                return Err(render_err(format!(
                    "area_lights[{idx}] corner coordinates overflow to non-finite values"
                )));
            }
        }
        validate_rgb(&format!("area_lights[{idx}].color"), self.color)?;
        if !self.intensity.is_finite() || self.intensity < 0.0 {
            return Err(render_err(format!(
                "area_lights[{idx}].intensity = {} must be finite and >= 0.0",
                self.intensity
            )));
        }
        Ok(())
    }
}

fn bounded_area_lights<'de, D: serde::Deserializer<'de>>(d: D) -> Result<Vec<AreaLight>, D::Error> {
    struct Lights;
    impl<'de> serde::de::Visitor<'de> for Lights {
        type Value = Vec<AreaLight>;
        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("bounded sequence of area lights")
        }
        fn visit_seq<A: serde::de::SeqAccess<'de>>(
            self,
            mut seq: A,
        ) -> Result<Self::Value, A::Error> {
            let mut out = Vec::new();
            while out.len() < MAX_AREA_LIGHTS {
                match seq.next_element::<AreaLight>()? {
                    Some(v) => out.push(v),
                    None => return Ok(out),
                }
            }
            if seq.next_element::<serde::de::IgnoredAny>()?.is_some() {
                return Err(serde::de::Error::custom(format!(
                    "area_lights exceed MAX_AREA_LIGHTS ({MAX_AREA_LIGHTS})"
                )));
            }
            Ok(out)
        }
    }
    d.deserialize_seq(Lights)
}

/// Per-image limits for tightly packed RGBA8 data (`Srgb` or `Linear`).
pub const MAX_TEXTURE_DIMENSION: u32 = 4096;
/// 64 MiB, including the linear alpha channel.
pub const MAX_TEXTURE_BYTES: usize = 64 * 1024 * 1024;
/// Maximum registered images, including those unused by this view.
pub const MAX_TEXTURES: usize = 256;
/// Logical byte cap across all registered keys, even shared or unused images.
pub const MAX_REGISTERED_TEXTURE_BYTES: usize = 256 * 1024 * 1024;
/// Absolute limit on a texture scale, offset or sampled source UV. This leaves
/// headroom for interpolation, affine transforms and the sampler's derivatives.
pub const MAX_UV_MAGNITUDE: f32 = 1_048_576.;
/// Maximum distinct texture keys referenced across all material slots in one frame.
pub const MAX_FRAME_TEXTURES: usize = 128;
/// Maximum total bytes of distinct images used by one frame.
pub const MAX_FRAME_TEXTURE_BYTES: usize = 128 * 1024 * 1024;

/// Color-space interpretation for RGBA8 pixels stored in [`TextureData`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TextureColorSpace {
    /// sRGB RGB with straight linear alpha (`base_color_texture`, `emissive_texture`).
    #[default]
    Srgb,
    /// Linear RGBA data without gamma decoding (`normal_texture`, `metallic_roughness_texture`).
    Linear,
}

/// Immutable pixels, left-to-right and top-to-bottom, UV (0,0) at the top left.
/// The game is responsible for decoding. Color maps use [`TextureColorSpace::Srgb`]
/// (sRGB RGB + straight linear alpha) and data maps use [`TextureColorSpace::Linear`].
/// Cloning shares storage. Neither validation nor hashing a frame scans the pixels.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TextureData {
    width: u32,
    height: u32,
    color_space: TextureColorSpace,
    rgba: std::sync::Arc<[u8]>,
    content_hash: [u64; 2],
    has_alpha: bool,
}

impl TextureData {
    /// Creates an sRGB color texture (base color, emissive) from tightly packed RGBA8 pixels.
    pub fn from_rgba_srgb(
        width: u32,
        height: u32,
        rgba: impl AsRef<[u8]> + Into<std::sync::Arc<[u8]>>,
    ) -> Result<Self, Error> {
        Self::from_rgba_with_space(width, height, rgba, TextureColorSpace::Srgb)
    }

    /// Creates a linear data texture (normal map, metallic-roughness map) from tightly packed RGBA8 pixels.
    pub fn from_rgba_linear(
        width: u32,
        height: u32,
        rgba: impl AsRef<[u8]> + Into<std::sync::Arc<[u8]>>,
    ) -> Result<Self, Error> {
        Self::from_rgba_with_space(width, height, rgba, TextureColorSpace::Linear)
    }

    fn from_rgba_with_space(
        width: u32,
        height: u32,
        rgba: impl AsRef<[u8]> + Into<std::sync::Arc<[u8]>>,
        color_space: TextureColorSpace,
    ) -> Result<Self, Error> {
        // Reject invalid borrowed lengths before allocating an owned copy.
        // A custom Into implementation can differ, so check the stored bytes too.
        Self::check_size(width, height, rgba.as_ref().len())?;
        let rgba = rgba.into();
        Self::check_size(width, height, rgba.len())?;
        let mut a = Fnv1a64::new();
        let mut b = Fnv1a64::from_seed(0x8422_2325_cbf2_9ce4);
        a.write_bytes(&rgba);
        b.write_bytes(&rgba);
        let has_alpha = rgba.as_chunks::<4>().0.iter().any(|p| p[3] != 255);
        Ok(Self {
            width,
            height,
            color_space,
            rgba,
            has_alpha,
            content_hash: [a.finish(), b.finish()],
        })
    }

    fn check_size(w: u32, h: u32, len: usize) -> Result<(), Error> {
        if !(1..=MAX_TEXTURE_DIMENSION).contains(&w) || !(1..=MAX_TEXTURE_DIMENSION).contains(&h) {
            return Err(render_err(format!(
                "texture dimensions {w}x{h} must each be in 1..={MAX_TEXTURE_DIMENSION}"
            )));
        }
        let bytes = (w as usize)
            .checked_mul(h as usize)
            .and_then(|n| n.checked_mul(4));
        if bytes != Some(len) || len > MAX_TEXTURE_BYTES {
            return Err(render_err(format!(
                "texture {w}x{h} requires {} tightly packed RGBA bytes, got {len}",
                u64::from(w) * u64::from(h) * 4
            )));
        }
        Ok(())
    }

    pub fn width(&self) -> u32 {
        self.width
    }
    pub fn height(&self) -> u32 {
        self.height
    }
    pub fn color_space(&self) -> TextureColorSpace {
        self.color_space
    }
    pub fn rgba(&self) -> &[u8] {
        &self.rgba
    }
    pub fn byte_size(&self) -> usize {
        self.rgba.len()
    }
    pub fn has_alpha(&self) -> bool {
        self.has_alpha
    }
    /// Two FNV-1a lanes over the pixel bytes. Dimensions and color space are separate cache inputs.
    pub fn content_hash(&self) -> [u64; 2] {
        self.content_hash
    }
}

impl Serialize for TextureData {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeStruct;
        let field_count = if self.color_space == TextureColorSpace::Srgb {
            3
        } else {
            4
        };
        let mut fields = s.serialize_struct("TextureData", field_count)?;
        fields.serialize_field("width", &self.width)?;
        fields.serialize_field("height", &self.height)?;
        fields.serialize_field("rgba", self.rgba())?;
        if self.color_space != TextureColorSpace::Srgb {
            fields.serialize_field("color_space", &self.color_space)?;
        }
        fields.end()
    }
}

impl<'de> Deserialize<'de> for TextureData {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(rename = "TextureData", deny_unknown_fields)]
        struct Pixels {
            width: u32,
            height: u32,
            #[serde(deserialize_with = "bounded_rgba")]
            rgba: Vec<u8>,
            #[serde(default)]
            color_space: TextureColorSpace,
        }
        let p = Pixels::deserialize(d)?;
        Self::from_rgba_with_space(p.width, p.height, p.rgba, p.color_space)
            .map_err(serde::de::Error::custom)
    }
}

// A caller can provide JSON directly. Do not allocate an arbitrary BTreeMap
// before validation, or silently replace a duplicate key with its last value.
fn bounded_textures<'de, D: serde::Deserializer<'de>>(
    d: D,
) -> Result<BTreeMap<u64, TextureData>, D::Error> {
    struct Registry;
    impl<'de> serde::de::Visitor<'de> for Registry {
        type Value = BTreeMap<u64, TextureData>;
        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("a bounded map of unique texture keys")
        }
        fn visit_map<A: serde::de::MapAccess<'de>>(
            self,
            mut map: A,
        ) -> Result<Self::Value, A::Error> {
            let mut images = BTreeMap::new();
            let mut remaining = MAX_REGISTERED_TEXTURE_BYTES;
            while let Some(key) = map.next_key::<u64>()? {
                if images.len() == MAX_TEXTURES {
                    return Err(serde::de::Error::custom("textures exceed MAX_TEXTURES"));
                }
                if images.contains_key(&key) {
                    return Err(serde::de::Error::custom(format!(
                        "duplicate texture key {key}"
                    )));
                }
                let image = map.next_value::<TextureData>()?;
                remaining = remaining.checked_sub(image.byte_size()).ok_or_else(|| {
                    serde::de::Error::custom("textures exceed MAX_REGISTERED_TEXTURE_BYTES")
                })?;
                images.insert(key, image);
            }
            Ok(images)
        }
    }
    d.deserialize_map(Registry)
}

// Enforce the byte limit even for an untrusted sequence without a size hint.
fn bounded_rgba<'de, D: serde::Deserializer<'de>>(d: D) -> Result<Vec<u8>, D::Error> {
    struct Bytes;
    impl<'de> serde::de::Visitor<'de> for Bytes {
        type Value = Vec<u8>;
        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("tightly packed RGBA8 pixels")
        }
        fn visit_seq<A: serde::de::SeqAccess<'de>>(
            self,
            mut seq: A,
        ) -> Result<Self::Value, A::Error> {
            let mut bytes = Vec::new();
            while let Some(b) = seq.next_element()? {
                if bytes.len() == MAX_TEXTURE_BYTES {
                    return Err(serde::de::Error::custom(
                        "RGBA8 texture exceeds MAX_TEXTURE_BYTES",
                    ));
                }
                bytes.push(b);
            }
            Ok(bytes)
        }
    }
    d.deserialize_seq(Bytes)
}

/// Immutable, validated column-major skinning matrix palette (`1..=MAX_SKIN_BONES`).
///
/// Cloning shares storage (`Arc`). Neither `Frame::ir_hash` nor repeated frame builds
/// re-scan the matrices once constructed.
#[derive(Clone, Debug, PartialEq)]
pub struct SkinPaletteData {
    matrices: std::sync::Arc<[[f32; 16]]>,
    content_hash: [u64; 2],
}

impl SkinPaletteData {
    /// Validates and stores a column-major joint matrix palette (`model * inv_bind`).
    pub fn new(
        matrices: impl AsRef<[[f32; 16]]> + Into<std::sync::Arc<[[f32; 16]]>>,
    ) -> Result<Self, Error> {
        validate_skin_palette(matrices.as_ref())?;
        let matrices = matrices.into();
        validate_skin_palette(&matrices)?;
        let mut a = Fnv1a64::new();
        let mut b = Fnv1a64::from_seed(0x9e37_79b9_7f4a_7c15);
        a.write_u64(matrices.len() as u64);
        b.write_u64(matrices.len() as u64);
        for mat in matrices.iter() {
            for &v in mat {
                a.write_f32(v);
                b.write_f32(v);
            }
        }
        Ok(Self {
            matrices,
            content_hash: [a.finish(), b.finish()],
        })
    }

    /// Column-major 4×4 skinning matrices (`model * inv_bind`).
    #[inline]
    pub fn matrices(&self) -> &[[f32; 16]] {
        &self.matrices
    }

    /// Number of bones (`1..=MAX_SKIN_BONES`).
    #[inline]
    pub fn bone_count(&self) -> usize {
        self.matrices.len()
    }

    /// Tightly packed byte size (`bone_count * 64`).
    #[inline]
    pub fn byte_size(&self) -> usize {
        self.matrices.len() * 64
    }

    /// Two FNV-1a lanes over canonicalized matrix float values.
    #[inline]
    pub fn content_hash(&self) -> [u64; 2] {
        self.content_hash
    }
}

impl Serialize for SkinPaletteData {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeStruct;
        let mut fields = s.serialize_struct("SkinPaletteData", 1)?;
        fields.serialize_field("matrices", self.matrices())?;
        fields.end()
    }
}

impl<'de> Deserialize<'de> for SkinPaletteData {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(rename = "SkinPaletteData", deny_unknown_fields)]
        struct Raw {
            #[serde(deserialize_with = "bounded_skin_matrices")]
            matrices: Vec<[f32; 16]>,
        }
        let raw = Raw::deserialize(d)?;
        Self::new(raw.matrices).map_err(serde::de::Error::custom)
    }
}

fn bounded_skin_matrices<'de, D: serde::Deserializer<'de>>(
    d: D,
) -> Result<Vec<[f32; 16]>, D::Error> {
    struct Mats;
    impl<'de> serde::de::Visitor<'de> for Mats {
        type Value = Vec<[f32; 16]>;
        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("bounded sequence of column-major 4x4 skin matrices")
        }
        fn visit_seq<A: serde::de::SeqAccess<'de>>(
            self,
            mut seq: A,
        ) -> Result<Self::Value, A::Error> {
            let mut out = Vec::new();
            while let Some(m) = seq.next_element::<[f32; 16]>()? {
                if out.len() == MAX_SKIN_BONES {
                    return Err(serde::de::Error::custom(
                        "skin palette exceeds MAX_SKIN_BONES",
                    ));
                }
                out.push(m);
            }
            Ok(out)
        }
    }
    d.deserialize_seq(Mats)
}

fn bounded_skin_palettes<'de, D: serde::Deserializer<'de>>(
    d: D,
) -> Result<BTreeMap<u64, SkinPaletteData>, D::Error> {
    struct Registry;
    impl<'de> serde::de::Visitor<'de> for Registry {
        type Value = BTreeMap<u64, SkinPaletteData>;
        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("a bounded map of unique skin palette keys")
        }
        fn visit_map<A: serde::de::MapAccess<'de>>(
            self,
            mut map: A,
        ) -> Result<Self::Value, A::Error> {
            let mut palettes = BTreeMap::new();
            let mut remaining = MAX_FRAME_SKIN_MATRICES;
            while let Some(key) = map.next_key::<u64>()? {
                if palettes.len() == MAX_SKIN_PALETTES {
                    return Err(serde::de::Error::custom(
                        "skin_palettes exceed MAX_SKIN_PALETTES",
                    ));
                }
                if palettes.contains_key(&key) {
                    return Err(serde::de::Error::custom(format!(
                        "duplicate skin palette key {key}"
                    )));
                }
                let palette = map.next_value::<SkinPaletteData>()?;
                remaining = remaining.checked_sub(palette.bone_count()).ok_or_else(|| {
                    serde::de::Error::custom("skin_palettes exceed MAX_FRAME_SKIN_MATRICES")
                })?;
                palettes.insert(key, palette);
            }
            Ok(palettes)
        }
    }
    d.deserialize_map(Registry)
}

// Test-only, scoped to one influence stream (and its clones). Counting
// across a whole operation catches accidental revalidation by consumers.
#[cfg(all(test, feature = "gpu"))]
#[derive(Debug, Default, Clone)]
struct BoundsWalks(std::sync::Arc<std::sync::atomic::AtomicUsize>);

#[cfg(all(test, feature = "gpu"))]
impl PartialEq for BoundsWalks {
    fn eq(&self, _: &Self) -> bool {
        true // Observations are never part of value equality.
    }
}

/// Immutable, validated per-vertex [`SkinInfluence`] stream paired with a custom mesh key.
///
/// Cloning shares storage (`Arc`). Neither `Frame::ir_hash` nor repeated frame builds
/// re-scan the influences once constructed.
#[derive(Clone, Debug, PartialEq)]
pub struct SkinInfluenceData {
    #[cfg(all(test, feature = "gpu"))]
    walks: BoundsWalks,
    influences: std::sync::Arc<[SkinInfluence]>,
    content_hash: [u64; 2],
}

impl SkinInfluenceData {
    /// Validates and stores a per-vertex [`SkinInfluence`] stream (joints `< MAX_SKIN_BONES`,
    /// weights finite, nonnegative, summing to `1.0 ± 1e-3`).
    pub fn new(
        influences: impl AsRef<[SkinInfluence]> + Into<std::sync::Arc<[SkinInfluence]>>,
    ) -> Result<Self, Error> {
        validate_skin_influences(influences.as_ref(), MAX_SKIN_BONES)?;
        let influences = influences.into();
        validate_skin_influences(&influences, MAX_SKIN_BONES)?;
        let byte_size = influences
            .len()
            .checked_mul(std::mem::size_of::<SkinInfluence>())
            .ok_or_else(|| render_err("skin influence stream byte size overflow"))?;
        if byte_size > MAX_FRAME_SKIN_INFLUENCE_BYTES {
            return Err(render_err(format!(
                "skin influence stream ({byte_size} bytes) exceeds {MAX_FRAME_SKIN_INFLUENCE_BYTES}"
            )));
        }
        let mut a = Fnv1a64::new();
        let mut b = Fnv1a64::from_seed(0x517c_c1b7_2722_0a95);
        a.write_u64(influences.len() as u64);
        b.write_u64(influences.len() as u64);
        for inf in influences.iter() {
            for &j in &inf.joints {
                a.write_u32(u32::from(j));
                b.write_u32(u32::from(j));
            }
            for &w in &inf.weights {
                a.write_f32(w);
                b.write_f32(w);
            }
        }
        Ok(Self {
            #[cfg(all(test, feature = "gpu"))]
            walks: BoundsWalks::default(),
            influences,
            content_hash: [a.finish(), b.finish()],
        })
    }

    fn posed_bounds(&self, mesh: &MeshData, palette: &SkinPaletteData) -> Result<Aabb, Error> {
        #[cfg(all(test, feature = "gpu"))]
        self.walks
            .0
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        validate_and_bounds_skinned(&mesh.vertices, self.influences(), palette.matrices())
    }

    #[cfg(all(test, feature = "gpu"))]
    pub(crate) fn count_walks<T>(&self, count: &mut usize, f: impl FnOnce() -> T) -> T {
        use std::sync::atomic::Ordering::Relaxed;
        let before = self.walks.0.load(Relaxed);
        let result = f();
        *count += self.walks.0.load(Relaxed) - before;
        result
    }

    /// Validated per-vertex skin influences.
    #[inline]
    pub fn influences(&self) -> &[SkinInfluence] {
        &self.influences
    }

    /// Number of vertices in this influence stream.
    #[inline]
    pub fn len(&self) -> usize {
        self.influences.len()
    }

    /// Returns `true` if empty (always `false` for validated streams).
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.influences.is_empty()
    }

    /// Tightly packed byte size (`len * 24`).
    #[inline]
    pub fn byte_size(&self) -> usize {
        self.influences.len() * std::mem::size_of::<SkinInfluence>()
    }

    /// Two FNV-1a lanes over canonicalized joint indices and weights.
    #[inline]
    pub fn content_hash(&self) -> [u64; 2] {
        self.content_hash
    }
}

impl Serialize for SkinInfluenceData {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeStruct;
        let mut fields = s.serialize_struct("SkinInfluenceData", 1)?;
        fields.serialize_field("influences", self.influences())?;
        fields.end()
    }
}

impl<'de> Deserialize<'de> for SkinInfluenceData {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(rename = "SkinInfluenceData", deny_unknown_fields)]
        struct Raw {
            #[serde(deserialize_with = "bounded_skin_influence_vec")]
            influences: Vec<SkinInfluence>,
        }
        let raw = Raw::deserialize(d)?;
        Self::new(raw.influences).map_err(serde::de::Error::custom)
    }
}

fn bounded_skin_influence_vec<'de, D: serde::Deserializer<'de>>(
    d: D,
) -> Result<Vec<SkinInfluence>, D::Error> {
    struct Stream;
    impl<'de> serde::de::Visitor<'de> for Stream {
        type Value = Vec<SkinInfluence>;
        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("bounded sequence of SkinInfluence entries")
        }
        fn visit_seq<A: serde::de::SeqAccess<'de>>(
            self,
            mut seq: A,
        ) -> Result<Self::Value, A::Error> {
            let max_len = MAX_VERTICES_PER_MESH
                .min(MAX_FRAME_SKIN_INFLUENCE_BYTES / std::mem::size_of::<SkinInfluence>());
            let mut out = Vec::new();
            while let Some(inf) = seq.next_element::<SkinInfluence>()? {
                if out.len() == max_len {
                    return Err(serde::de::Error::custom(
                        "skin influence stream exceeds MAX_VERTICES_PER_MESH or byte cap",
                    ));
                }
                out.push(inf);
            }
            Ok(out)
        }
    }
    d.deserialize_seq(Stream)
}

fn bounded_skin_influences<'de, D: serde::Deserializer<'de>>(
    d: D,
) -> Result<BTreeMap<String, SkinInfluenceData>, D::Error> {
    struct Registry;
    impl<'de> serde::de::Visitor<'de> for Registry {
        type Value = BTreeMap<String, SkinInfluenceData>;
        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("a bounded map of unique custom mesh skin influence streams")
        }
        fn visit_map<A: serde::de::MapAccess<'de>>(
            self,
            mut map: A,
        ) -> Result<Self::Value, A::Error> {
            let mut streams = BTreeMap::new();
            let mut remaining = MAX_FRAME_SKIN_INFLUENCE_BYTES;
            while let Some(key) = map.next_key::<String>()? {
                if streams.len() == MAX_CUSTOM_MESHES {
                    return Err(serde::de::Error::custom(
                        "skin_influences exceed MAX_CUSTOM_MESHES",
                    ));
                }
                if streams.contains_key(&key) {
                    return Err(serde::de::Error::custom(format!(
                        "duplicate skin_influences key {key:?}"
                    )));
                }
                let data = map.next_value::<SkinInfluenceData>()?;
                remaining = remaining.checked_sub(data.byte_size()).ok_or_else(|| {
                    serde::de::Error::custom(
                        "skin_influences exceed MAX_FRAME_SKIN_INFLUENCE_BYTES",
                    )
                })?;
                streams.insert(key, data);
            }
            Ok(streams)
        }
    }
    d.deserialize_map(Registry)
}

/// Immutable, validated per-vertex independent lightmap UV stream (`UV1`) paired with a custom mesh key.
///
/// Cloning shares storage (`Arc`). Neither `Frame::ir_hash` nor repeated frame builds
/// re-scan the UVs once constructed.
#[derive(Clone, Debug, PartialEq)]
pub struct LightmapUvData {
    uvs: std::sync::Arc<[[f32; 2]]>,
    content_hash: [u64; 2],
}

impl LightmapUvData {
    /// Validates and stores a per-vertex lightmap UV stream (non-empty, `<= MAX_VERTICES_PER_MESH`,
    /// byte size `<= MAX_FRAME_LIGHTMAP_UV_BYTES`, finite coordinates with `|u|, |v| <= MAX_UV_MAGNITUDE`).
    /// Canonicalizes `-0.0 -> +0.0` for bit-exact hashing and GPU uploads.
    pub fn new(uvs: impl AsRef<[[f32; 2]]>) -> Result<Self, Error> {
        let slice = uvs.as_ref();
        if slice.is_empty() {
            return Err(render_err("lightmap UV stream must not be empty"));
        }
        if slice.len() > MAX_VERTICES_PER_MESH {
            return Err(render_err(format!(
                "lightmap UV stream length {} exceeds MAX_VERTICES_PER_MESH ({MAX_VERTICES_PER_MESH})",
                slice.len()
            )));
        }
        let byte_size = slice
            .len()
            .checked_mul(std::mem::size_of::<[f32; 2]>())
            .ok_or_else(|| render_err("lightmap UV stream byte size overflow"))?;
        if byte_size > MAX_FRAME_LIGHTMAP_UV_BYTES {
            return Err(render_err(format!(
                "lightmap UV stream ({byte_size} bytes) exceeds {MAX_FRAME_LIGHTMAP_UV_BYTES}"
            )));
        }
        let mut canonical = Vec::with_capacity(slice.len());
        let mut a = Fnv1a64::new();
        let mut b = Fnv1a64::from_seed(0x9e37_79b9_7f4a_7c15);
        a.write_u64(slice.len() as u64);
        b.write_u64(slice.len() as u64);
        for (i, &[u, v]) in slice.iter().enumerate() {
            if !u.is_finite()
                || !v.is_finite()
                || u.abs() > MAX_UV_MAGNITUDE
                || v.abs() > MAX_UV_MAGNITUDE
            {
                return Err(render_err(format!(
                    "lightmap_uvs[{i}] = [{u}, {v}] must be finite with magnitude <= {MAX_UV_MAGNITUDE}"
                )));
            }
            let cu = if u == 0.0 { 0.0 } else { u };
            let cv = if v == 0.0 { 0.0 } else { v };
            canonical.push([cu, cv]);
            a.write_f32(cu);
            a.write_f32(cv);
            b.write_f32(cu);
            b.write_f32(cv);
        }
        Ok(Self {
            uvs: std::sync::Arc::from(canonical),
            content_hash: [a.finish(), b.finish()],
        })
    }

    #[inline]
    pub fn uvs(&self) -> &[[f32; 2]] {
        &self.uvs
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.uvs.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.uvs.is_empty()
    }

    #[inline]
    pub fn byte_size(&self) -> usize {
        self.uvs.len() * std::mem::size_of::<[f32; 2]>()
    }

    #[inline]
    pub fn content_hash(&self) -> [u64; 2] {
        self.content_hash
    }
}

impl Serialize for LightmapUvData {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeStruct;
        let mut fields = s.serialize_struct("LightmapUvData", 1)?;
        fields.serialize_field("uvs", self.uvs())?;
        fields.end()
    }
}

impl<'de> Deserialize<'de> for LightmapUvData {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(rename = "LightmapUvData", deny_unknown_fields)]
        struct Raw {
            #[serde(deserialize_with = "bounded_lightmap_uv_vec")]
            uvs: Vec<[f32; 2]>,
        }
        let raw = Raw::deserialize(d)?;
        Self::new(raw.uvs).map_err(serde::de::Error::custom)
    }
}

fn bounded_lightmap_uv_vec<'de, D: serde::Deserializer<'de>>(
    d: D,
) -> Result<Vec<[f32; 2]>, D::Error> {
    struct Stream;
    impl<'de> serde::de::Visitor<'de> for Stream {
        type Value = Vec<[f32; 2]>;
        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("bounded sequence of per-vertex lightmap UV pairs")
        }
        fn visit_seq<A: serde::de::SeqAccess<'de>>(
            self,
            mut seq: A,
        ) -> Result<Self::Value, A::Error> {
            let mut out = Vec::new();
            while let Some(uv) = seq.next_element::<[f32; 2]>()? {
                if out.len() == MAX_VERTICES_PER_MESH {
                    return Err(serde::de::Error::custom(
                        "lightmap UV stream exceeds MAX_VERTICES_PER_MESH",
                    ));
                }
                out.push(uv);
            }
            Ok(out)
        }
    }
    d.deserialize_seq(Stream)
}

fn bounded_lightmap_uvs<'de, D: serde::Deserializer<'de>>(
    d: D,
) -> Result<BTreeMap<String, LightmapUvData>, D::Error> {
    struct Registry;
    impl<'de> serde::de::Visitor<'de> for Registry {
        type Value = BTreeMap<String, LightmapUvData>;
        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("a bounded map of unique custom mesh lightmap UV streams")
        }
        fn visit_map<A: serde::de::MapAccess<'de>>(
            self,
            mut map: A,
        ) -> Result<Self::Value, A::Error> {
            let mut streams = BTreeMap::new();
            let mut remaining = MAX_FRAME_LIGHTMAP_UV_BYTES;
            while let Some(key) = map.next_key::<String>()? {
                if streams.len() == MAX_CUSTOM_MESHES {
                    return Err(serde::de::Error::custom(
                        "lightmap_uvs exceed MAX_CUSTOM_MESHES",
                    ));
                }
                if streams.contains_key(&key) {
                    return Err(serde::de::Error::custom(format!(
                        "duplicate lightmap_uvs key {key:?}"
                    )));
                }
                let data = map.next_value::<LightmapUvData>()?;
                remaining = remaining.checked_sub(data.byte_size()).ok_or_else(|| {
                    serde::de::Error::custom("lightmap_uvs exceed MAX_FRAME_LIGHTMAP_UV_BYTES")
                })?;
                streams.insert(key, data);
            }
            Ok(streams)
        }
    }
    d.deserialize_map(Registry)
}

const fn default_uv_scale() -> [f32; 2] {
    [1.; 2]
}

fn is_default_uv_scale(v: &[f32; 2]) -> bool {
    *v == default_uv_scale()
}

fn is_zero_uv_offset(v: &[f32; 2]) -> bool {
    *v == [0.0; 2]
}

const fn default_lightmap_intensity() -> f32 {
    1.0
}

fn is_default_lightmap_intensity(v: &f32) -> bool {
    *v == default_lightmap_intensity()
}

const fn default_normal_scale() -> f32 {
    1.0
}

const fn default_sss_curvature() -> f32 {
    0.5
}

const fn default_micro_detail_scale() -> f32 {
    4.0
}

fn is_zero_f32(v: &f32) -> bool {
    *v == 0.0
}

fn is_default_sss_curvature(v: &f32) -> bool {
    *v == default_sss_curvature()
}

fn is_zero_rgb(v: &[f32; 3]) -> bool {
    *v == [0.0; 3]
}

fn is_default_micro_detail_scale(v: &f32) -> bool {
    *v == default_micro_detail_scale()
}

/// Metallic-roughness PBR surface material (linear RGB colors).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Material {
    pub albedo: [f32; 4],
    pub metallic: f32,
    pub roughness: f32,
    pub emissive: [f32; 3],
    /// When `> 0.0`, modulates albedo with a world-space XZ checker of this cell
    /// frequency (tiles per meter) for crisp spatial grounding without external textures.
    pub checker_scale: f32,
    /// Key into [`Frame::textures`] (`Srgb`). Samples multiply linear base color and alpha.
    #[serde(default)]
    pub base_color_texture: Option<u64>,
    /// Repeating, bilinearly sampled UVs are scaled before translation (shared across all maps).
    #[serde(default = "default_uv_scale")]
    pub uv_scale: [f32; 2],
    #[serde(default)]
    pub uv_offset: [f32; 2],
    /// Key into [`Frame::textures`] (`Linear`). glTF 2.0 tangent-space normal map (`+X` right, `+Y` up).
    #[serde(default)]
    pub normal_texture: Option<u64>,
    /// Multiplier on tangent-space X/Y normal map components (finite, `>= 0.0`, default `1.0`).
    #[serde(default = "default_normal_scale")]
    pub normal_scale: f32,
    /// Key into [`Frame::textures`] (`Linear`). glTF 2.0 packing: `G` multiplies `roughness`, `B` multiplies `metallic`.
    #[serde(default)]
    pub metallic_roughness_texture: Option<u64>,
    /// Key into [`Frame::textures`] (`Srgb`). Samples multiply linear `emissive`.
    #[serde(default)]
    pub emissive_texture: Option<u64>,
    /// Optional alpha-test cutoff in `[0.0, 1.0]`. When `Some(c)`, fragments with `alpha < c`
    /// are discarded in both the main opaque pass and the directional/point shadow passes, and
    /// surviving fragments render opaque (overriding alpha blending).
    ///
    /// Note: when combined with [`Material::surface_shader`], `eval_surface`'s returned `alpha`
    /// controls discards in the main and planar-reflection color passes, whereas shadow maps and
    /// occluded-highlight silhouettes evaluate cutout against base `albedo[3] * base_color_texture.a`
    /// (set `cast_shadow = false` for procedural dissolve effects or author shadow holes in
    /// `base_color_texture`).
    #[serde(default)]
    pub alpha_cutoff: Option<f32>,
    /// Pre-integrated subsurface scattering strength in `[0.0, 1.0]` (default `0.0`, disabled).
    #[serde(default, skip_serializing_if = "is_zero_f32")]
    pub sss_strength: f32,
    /// Normalized surface curvature in `[0.0, 1.0]` indexing the pre-integrated SSS LUT (default `0.5`).
    #[serde(
        default = "default_sss_curvature",
        skip_serializing_if = "is_default_sss_curvature"
    )]
    pub sss_curvature: f32,
    /// Linear RGB grazing-angle fuzz / velvet sheen color (finite `>= 0.0`, default `[0.0; 3]`).
    #[serde(default, skip_serializing_if = "is_zero_rgb")]
    pub fuzz_color: [f32; 3],
    /// Grazing-angle fuzz strength in `[0.0, 1.0]` (default `0.0`, disabled).
    #[serde(default, skip_serializing_if = "is_zero_f32")]
    pub fuzz_strength: f32,
    /// Key into [`Frame::textures`] (`Linear`). Triplanar micro-detail map (`R = dx`, `G = dy`, `B = cavity AO`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub micro_detail_texture: Option<u64>,
    /// World-space triplanar tiling scale in `(0.0, 1024.0]` tiles/meter (default `4.0`).
    #[serde(
        default = "default_micro_detail_scale",
        skip_serializing_if = "is_default_micro_detail_scale"
    )]
    pub micro_detail_scale: f32,
    /// Micro-detail perturbation and distance-roughness folding strength in `[0.0, 2.0]` (default `0.0`).
    #[serde(default, skip_serializing_if = "is_zero_f32")]
    pub micro_detail_strength: f32,
    /// Opt-in Layer 4 contact-driven skin & tissue shading channels (default all-zero, omitted on wire).
    #[serde(default, skip_serializing_if = "ContactShadingConfig::is_default")]
    pub contact_shading: ContactShadingConfig,
    /// Opt-in horizontal planar reflection weight in `[0.0, 1.0]` (default `0.0`, disabled).
    ///
    /// Surfaces with `reflection_strength > 0.0` sample the shared planar reflection pass
    /// when [`Frame::planar_reflection`] is enabled and are excluded as casters from the
    /// reflection pass to avoid self-reflection artifacts.
    #[serde(default, skip_serializing_if = "is_zero_f32")]
    pub reflection_strength: f32,
    /// Optional numeric key into [`Frame::surface_shaders`] selecting a bounded WGSL
    /// `eval_surface(in: SurfaceInput) -> SurfaceOutput` material hook.
    ///
    /// Runs in main and planar-reflection color passes; shadow-map and occluded-highlight
    /// depth cutouts follow base `albedo[3] * base_color_texture.a`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub surface_shader: Option<u64>,
    /// Sixteen bounded per-material scalar parameters (`array<vec4<f32>, 4>`) forwarded
    /// to `SurfaceInput.params` when `surface_shader` is set (default all zero).
    #[serde(default, skip_serializing_if = "is_zero_surface_params")]
    pub surface_params: [[f32; 4]; 4],
    /// Optional numeric key into [`Frame::textures`] (`TextureColorSpace::Linear`) providing
    /// baked static diffuse lightmap irradiance (default `None`).
    ///
    /// Samples with `ClampToEdge` using [`Frame::lightmap_uvs`] for custom meshes when
    /// registered, or falls back to vertex UV0 transformed independently by
    /// `lightmap_uv_scale` and `lightmap_uv_offset` (decoupled from `uv_scale` / `uv_offset`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lightmap_texture: Option<u64>,
    /// Independent UV scale applied to lightmap coordinates (default `[1.0, 1.0]`).
    #[serde(
        default = "default_uv_scale",
        skip_serializing_if = "is_default_uv_scale"
    )]
    pub lightmap_uv_scale: [f32; 2],
    /// Independent UV offset applied to lightmap coordinates (default `[0.0, 0.0]`).
    #[serde(default, skip_serializing_if = "is_zero_uv_offset")]
    pub lightmap_uv_offset: [f32; 2],
    /// Linear multiplier on sampled lightmap irradiance (finite, `>= 0.0`, default `1.0`).
    #[serde(
        default = "default_lightmap_intensity",
        skip_serializing_if = "is_default_lightmap_intensity"
    )]
    pub lightmap_intensity: f32,
}

fn is_zero_surface_params(v: &[[f32; 4]; 4]) -> bool {
    v.iter().all(|row| row.iter().all(|&x| x == 0.0))
}

const fn default_contact_fold_frequency() -> f32 {
    16.0
}

fn is_default_contact_fold_frequency(v: &f32) -> bool {
    *v == default_contact_fold_frequency()
}

/// Opt-in Layer 4 contact-driven skin & tissue shading parameters on [`Material`].
///
/// Mirrors the plain value structs emitted by Layer 3a (`scrim-anim::retarget::soft_pad`)
/// with zero Cargo coupling. At its default (all modulation weights `0.0`, `fold_frequency = 16.0`),
/// the GPU shader skips Layer 4 shading entirely and `Frame::ir_hash` omits the extension block so
/// non-contact scenes remain bit-identical.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ContactShadingConfig {
    /// Capillary blood-blanching intensity `[0.0, 1.0]` driven by peak Hertz contact pressure.
    #[serde(default, skip_serializing_if = "is_zero_f32")]
    pub blanch_intensity: f32,
    /// Tangential contact shear loading ratio `[0.0, 1.0]`.
    #[serde(default, skip_serializing_if = "is_zero_f32")]
    pub shear_norm: f32,
    /// Localized skin-crease darkening weight `[0.0, 1.0]`.
    #[serde(default, skip_serializing_if = "is_zero_f32")]
    pub crease_darkening: f32,
    /// Relief fold slope modulation `[0.0, 1.0]` driving WGSL `motion_fold_slope`.
    #[serde(default, skip_serializing_if = "is_zero_f32")]
    pub motion_fold_slope: f32,
    /// Contact footprint ambient-occlusion opacity weight `[0.0, 1.0]`.
    #[serde(default, skip_serializing_if = "is_zero_f32")]
    pub contact_ao_weight: f32,
    /// Normalized subcutaneous tendon/muscle tension `[0.0, 1.0]`.
    #[serde(default, skip_serializing_if = "is_zero_f32")]
    pub tension_norm: f32,
    /// Subcutaneous specular/normal relief contrast `[0.0, 1.0]`.
    #[serde(default, skip_serializing_if = "is_zero_f32")]
    pub subcutaneous_contrast: f32,
    /// World-space fold relief frequency in `[1e-3, 256.0]` folds/meter (default `16.0`).
    #[serde(
        default = "default_contact_fold_frequency",
        skip_serializing_if = "is_default_contact_fold_frequency"
    )]
    pub fold_frequency: f32,
}

impl Default for ContactShadingConfig {
    fn default() -> Self {
        Self::DEFAULT
    }
}

impl ContactShadingConfig {
    /// Neutral default configuration (all Layer 4 modulation weights zero; zero GPU/hash overhead).
    pub const DEFAULT: Self = Self {
        blanch_intensity: 0.0,
        shear_norm: 0.0,
        crease_darkening: 0.0,
        motion_fold_slope: 0.0,
        contact_ao_weight: 0.0,
        tension_norm: 0.0,
        subcutaneous_contrast: 0.0,
        fold_frequency: default_contact_fold_frequency(),
    };

    /// Returns `true` when every field equals [`Self::DEFAULT`].
    #[must_use]
    pub const fn is_default(&self) -> bool {
        self.blanch_intensity == 0.0
            && self.shear_norm == 0.0
            && self.crease_darkening == 0.0
            && self.motion_fold_slope == 0.0
            && self.contact_ao_weight == 0.0
            && self.tension_norm == 0.0
            && self.subcutaneous_contrast == 0.0
            && self.fold_frequency == default_contact_fold_frequency()
    }

    /// Validates all Layer 4 shading fields, failing with `E-RENDER` on non-finite or out-of-range values.
    pub fn validate(&self, ctx: &str) -> Result<(), Error> {
        for (name, val) in [
            ("blanch_intensity", self.blanch_intensity),
            ("shear_norm", self.shear_norm),
            ("crease_darkening", self.crease_darkening),
            ("motion_fold_slope", self.motion_fold_slope),
            ("contact_ao_weight", self.contact_ao_weight),
            ("tension_norm", self.tension_norm),
            ("subcutaneous_contrast", self.subcutaneous_contrast),
        ] {
            if !val.is_finite() || !(0.0..=1.0).contains(&val) {
                return Err(render_err(format!(
                    "{ctx}.contact_shading.{name} = {val} must be finite in [0.0, 1.0]"
                )));
            }
        }
        if !self.fold_frequency.is_finite() || !(1e-3..=256.0).contains(&self.fold_frequency) {
            return Err(render_err(format!(
                "{ctx}.contact_shading.fold_frequency = {} must be finite in [1e-3, 256.0]",
                self.fold_frequency
            )));
        }
        Ok(())
    }
}

impl Default for Material {
    fn default() -> Self {
        Self {
            albedo: [0.75, 0.76, 0.78, 1.0],
            metallic: 0.05,
            roughness: 0.55,
            emissive: [0.0, 0.0, 0.0],
            checker_scale: 0.0,
            base_color_texture: None,
            uv_scale: default_uv_scale(),
            uv_offset: [0.; 2],
            normal_texture: None,
            normal_scale: default_normal_scale(),
            metallic_roughness_texture: None,
            emissive_texture: None,
            alpha_cutoff: None,
            sss_strength: 0.0,
            sss_curvature: default_sss_curvature(),
            fuzz_color: [0.0; 3],
            fuzz_strength: 0.0,
            micro_detail_texture: None,
            micro_detail_scale: default_micro_detail_scale(),
            micro_detail_strength: 0.0,
            contact_shading: ContactShadingConfig::DEFAULT,
            reflection_strength: 0.0,
            surface_shader: None,
            surface_params: [[0.0; 4]; 4],
            lightmap_texture: None,
            lightmap_uv_scale: default_uv_scale(),
            lightmap_uv_offset: [0.0; 2],
            lightmap_intensity: default_lightmap_intensity(),
        }
    }
}

/// Converts a single sRGB channel in `[0.0, 1.0]` to linear light using
/// [`scrim_math::dmath::powf`] for bit-exact cross-architecture parity.
///
/// Non-finite or out-of-range inputs are preserved unchanged so
/// [`Material::validate`] rejects invalid colors loudly.
pub fn srgb_to_linear_channel(c: f32) -> f32 {
    if !c.is_finite() || !(0.0..=1.0).contains(&c) {
        return c;
    }
    if c == 0.0 {
        return 0.0;
    }
    if c <= 0.04045 {
        c / 12.92
    } else {
        dmath::clamp(dmath::powf((c + 0.055) / 1.055, 2.4), 0.0, 1.0)
    }
}

impl Material {
    /// Sample `mesh_uv * uv_scale + uv_offset` using the keyed sRGB base-color image.
    #[must_use]
    pub const fn with_base_color_texture(
        mut self,
        key: u64,
        uv_scale: [f32; 2],
        uv_offset: [f32; 2],
    ) -> Self {
        self.base_color_texture = Some(key);
        self.uv_scale = uv_scale;
        self.uv_offset = uv_offset;
        self
    }

    /// Sets the shared UV scale and offset applied across all material texture maps.
    #[must_use]
    pub const fn with_uv_transform(mut self, uv_scale: [f32; 2], uv_offset: [f32; 2]) -> Self {
        self.uv_scale = uv_scale;
        self.uv_offset = uv_offset;
        self
    }

    /// Binds a linear tangent-space normal map and sets `normal_scale`.
    #[must_use]
    pub const fn with_normal_texture(mut self, key: u64, normal_scale: f32) -> Self {
        self.normal_texture = Some(key);
        self.normal_scale = normal_scale;
        self
    }

    /// Binds a linear glTF metallic-roughness map (`G = roughness`, `B = metallic`).
    #[must_use]
    pub const fn with_metallic_roughness_texture(mut self, key: u64) -> Self {
        self.metallic_roughness_texture = Some(key);
        self
    }

    /// Binds an sRGB emissive map and sets the linear `emissive` multiplier.
    #[must_use]
    pub const fn with_emissive_texture(mut self, key: u64, emissive: [f32; 3]) -> Self {
        self.emissive_texture = Some(key);
        self.emissive = emissive;
        self
    }

    /// Enables alpha-cutout masking (`alpha < cutoff` discarded) in both main and shadow passes.
    #[must_use]
    pub const fn with_alpha_cutoff(mut self, cutoff: f32) -> Self {
        self.alpha_cutoff = Some(cutoff);
        self
    }

    /// Enables pre-integrated skin subsurface scattering with `strength` in `[0, 1]` and `curvature` in `[0, 1]`.
    #[must_use]
    pub const fn with_sss(mut self, strength: f32, curvature: f32) -> Self {
        self.sss_strength = strength;
        self.sss_curvature = curvature;
        self
    }

    /// Enables grazing-angle fuzz / sheen with linear `color` and `strength` in `[0, 1]`.
    #[must_use]
    pub const fn with_fuzz(mut self, color: [f32; 3], strength: f32) -> Self {
        self.fuzz_color = color;
        self.fuzz_strength = strength;
        self
    }

    /// Binds a linear triplanar micro-detail texture (`R = dx`, `G = dy`, `B = cavity AO`).
    #[must_use]
    pub const fn with_micro_detail_texture(mut self, key: u64, scale: f32, strength: f32) -> Self {
        self.micro_detail_texture = Some(key);
        self.micro_detail_scale = scale;
        self.micro_detail_strength = strength;
        self
    }

    /// Sets opt-in Layer 4 contact-driven skin & tissue shading channels.
    #[must_use]
    pub const fn with_contact_shading(mut self, config: ContactShadingConfig) -> Self {
        self.contact_shading = config;
        self
    }

    /// Sets opt-in horizontal planar reflection strength in `[0.0, 1.0]`.
    #[must_use]
    pub const fn with_reflection_strength(mut self, strength: f32) -> Self {
        self.reflection_strength = strength;
        self
    }

    /// Binds an opt-in [`Frame::surface_shaders`] numeric key (`eval_surface` WGSL hook)
    /// and sets its 4×`vec4<f32>` `surface_params`.
    ///
    /// `eval_surface` executes in main and planar-reflection color passes; directional/point
    /// shadow maps and occluded-highlight silhouettes evaluate `alpha_cutoff` from base
    /// `albedo[3] * base_color_texture.a`.
    #[must_use]
    pub const fn with_surface_shader(mut self, key: u64, params: [[f32; 4]; 4]) -> Self {
        self.surface_shader = Some(key);
        self.surface_params = params;
        self
    }

    /// Sets the 4×`vec4<f32>` per-material parameters forwarded to `SurfaceInput.params`.
    #[must_use]
    pub const fn with_surface_params(mut self, params: [[f32; 4]; 4]) -> Self {
        self.surface_params = params;
        self
    }

    /// Binds a linear baked static diffuse lightmap texture (`TextureColorSpace::Linear`)
    /// and sets its independent UV scale and offset.
    #[must_use]
    pub const fn with_lightmap_texture(
        mut self,
        key: u64,
        uv_scale: [f32; 2],
        uv_offset: [f32; 2],
    ) -> Self {
        self.lightmap_texture = Some(key);
        self.lightmap_uv_scale = uv_scale;
        self.lightmap_uv_offset = uv_offset;
        self
    }

    /// Sets the independent lightmap UV scale and offset (decoupled from `uv_scale` / `uv_offset`).
    #[must_use]
    pub const fn with_lightmap_uv_transform(
        mut self,
        uv_scale: [f32; 2],
        uv_offset: [f32; 2],
    ) -> Self {
        self.lightmap_uv_scale = uv_scale;
        self.lightmap_uv_offset = uv_offset;
        self
    }

    /// Sets the linear multiplier applied to sampled lightmap irradiance (`>= 0.0`, default `1.0`).
    #[must_use]
    pub const fn with_lightmap_intensity(mut self, intensity: f32) -> Self {
        self.lightmap_intensity = intensity;
        self
    }

    /// Returns `true` if any UV-sampled texture channel is bound on this material.
    #[must_use]
    pub const fn has_uv_texture(&self) -> bool {
        self.base_color_texture.is_some()
            || self.normal_texture.is_some()
            || self.metallic_roughness_texture.is_some()
            || self.emissive_texture.is_some()
    }

    /// Returns `true` if any texture channel (base UV, triplanar micro-detail, or lightmap) is bound on this material.
    #[must_use]
    pub const fn has_any_texture(&self) -> bool {
        self.has_uv_texture()
            || self.micro_detail_texture.is_some()
            || self.lightmap_texture.is_some()
    }

    /// Returns `true` if any lightmap field differs from its default (`None`, `[1, 1]`, `[0, 0]`, `1.0`).
    #[must_use]
    pub fn has_lightmap_config(&self) -> bool {
        self.lightmap_texture.is_some()
            || self.lightmap_uv_scale != default_uv_scale()
            || self.lightmap_uv_offset != [0.0; 2]
            || self.lightmap_intensity != default_lightmap_intensity()
    }

    /// Returns `true` if any PR 4a surface fidelity extension differs from its default.
    #[must_use]
    pub fn has_surface_ext(&self) -> bool {
        self.sss_strength != 0.0
            || self.sss_curvature != default_sss_curvature()
            || self.fuzz_color != [0.0; 3]
            || self.fuzz_strength != 0.0
            || self.micro_detail_texture.is_some()
            || self.micro_detail_scale != default_micro_detail_scale()
            || self.micro_detail_strength != 0.0
    }

    /// Returns `true` if any Layer 4 contact shading parameter differs from its default.
    #[must_use]
    pub const fn has_contact_shading(&self) -> bool {
        !self.contact_shading.is_default()
    }

    /// Returns `true` if `surface_shader` is set or any `surface_params` lane is non-zero.
    #[must_use]
    pub fn has_surface_shader_state(&self) -> bool {
        self.surface_shader.is_some() || !is_zero_surface_params(&self.surface_params)
    }

    /// Convenience constructor for a matte/dielectric PBR material (linear RGB).
    pub const fn matte(r: f32, g: f32, b: f32, roughness: f32) -> Self {
        Self {
            albedo: [r, g, b, 1.0],
            metallic: 0.0,
            roughness,
            emissive: [0.0, 0.0, 0.0],
            checker_scale: 0.0,
            base_color_texture: None,
            uv_scale: default_uv_scale(),
            uv_offset: [0.; 2],
            normal_texture: None,
            normal_scale: default_normal_scale(),
            metallic_roughness_texture: None,
            emissive_texture: None,
            alpha_cutoff: None,
            sss_strength: 0.0,
            sss_curvature: default_sss_curvature(),
            fuzz_color: [0.0; 3],
            fuzz_strength: 0.0,
            micro_detail_texture: None,
            micro_detail_scale: default_micro_detail_scale(),
            micro_detail_strength: 0.0,
            contact_shading: ContactShadingConfig::DEFAULT,
            reflection_strength: 0.0,
            surface_shader: None,
            surface_params: [[0.0; 4]; 4],
            lightmap_texture: None,
            lightmap_uv_scale: default_uv_scale(),
            lightmap_uv_offset: [0.0; 2],
            lightmap_intensity: default_lightmap_intensity(),
        }
    }

    /// Convenience constructor for a matte/dielectric PBR material from perceptual
    /// sRGB `[0.0, 1.0]` channels (converted deterministically to linear light).
    pub fn matte_srgb(r: f32, g: f32, b: f32, roughness: f32) -> Self {
        Self::matte(
            srgb_to_linear_channel(r),
            srgb_to_linear_channel(g),
            srgb_to_linear_channel(b),
            roughness,
        )
    }

    /// Convenience constructor for a metallic PBR material (linear RGB).
    pub const fn metal(r: f32, g: f32, b: f32, roughness: f32) -> Self {
        Self {
            albedo: [r, g, b, 1.0],
            metallic: 0.85,
            roughness,
            emissive: [0.0, 0.0, 0.0],
            checker_scale: 0.0,
            base_color_texture: None,
            uv_scale: default_uv_scale(),
            uv_offset: [0.; 2],
            normal_texture: None,
            normal_scale: default_normal_scale(),
            metallic_roughness_texture: None,
            emissive_texture: None,
            alpha_cutoff: None,
            sss_strength: 0.0,
            sss_curvature: default_sss_curvature(),
            fuzz_color: [0.0; 3],
            fuzz_strength: 0.0,
            micro_detail_texture: None,
            micro_detail_scale: default_micro_detail_scale(),
            micro_detail_strength: 0.0,
            contact_shading: ContactShadingConfig::DEFAULT,
            reflection_strength: 0.0,
            surface_shader: None,
            surface_params: [[0.0; 4]; 4],
            lightmap_texture: None,
            lightmap_uv_scale: default_uv_scale(),
            lightmap_uv_offset: [0.0; 2],
            lightmap_intensity: default_lightmap_intensity(),
        }
    }

    /// Convenience constructor for a metallic PBR material from perceptual sRGB
    /// `[0.0, 1.0]` channels (converted deterministically to linear light).
    pub fn metal_srgb(r: f32, g: f32, b: f32, roughness: f32) -> Self {
        Self::metal(
            srgb_to_linear_channel(r),
            srgb_to_linear_channel(g),
            srgb_to_linear_channel(b),
            roughness,
        )
    }

    /// Convenience constructor for a glowing emissive material.
    pub const fn emissive(r: f32, g: f32, b: f32, strength: f32) -> Self {
        Self {
            albedo: [r, g, b, 1.0],
            metallic: 0.0,
            roughness: 0.35,
            emissive: [r * strength, g * strength, b * strength],
            checker_scale: 0.0,
            base_color_texture: None,
            uv_scale: default_uv_scale(),
            uv_offset: [0.; 2],
            normal_texture: None,
            normal_scale: default_normal_scale(),
            metallic_roughness_texture: None,
            emissive_texture: None,
            alpha_cutoff: None,
            sss_strength: 0.0,
            sss_curvature: default_sss_curvature(),
            fuzz_color: [0.0; 3],
            fuzz_strength: 0.0,
            micro_detail_texture: None,
            micro_detail_scale: default_micro_detail_scale(),
            micro_detail_strength: 0.0,
            contact_shading: ContactShadingConfig::DEFAULT,
            reflection_strength: 0.0,
            surface_shader: None,
            surface_params: [[0.0; 4]; 4],
            lightmap_texture: None,
            lightmap_uv_scale: default_uv_scale(),
            lightmap_uv_offset: [0.0; 2],
            lightmap_intensity: default_lightmap_intensity(),
        }
    }

    pub fn validate(&self, ctx: &str) -> Result<(), Error> {
        for (c, &v) in self.albedo.iter().enumerate() {
            if !v.is_finite() || !(0.0..=1.0).contains(&v) {
                return Err(render_err(format!(
                    "{ctx}.albedo[{c}] = {v} must be finite in [0.0, 1.0]"
                )));
            }
        }
        if !self.metallic.is_finite() || !(0.0..=1.0).contains(&self.metallic) {
            return Err(render_err(format!(
                "{ctx}.metallic = {} must be finite in [0.0, 1.0]",
                self.metallic
            )));
        }
        if !self.roughness.is_finite() || !(0.04..=1.0).contains(&self.roughness) {
            return Err(render_err(format!(
                "{ctx}.roughness = {} must be finite in [0.04, 1.0]",
                self.roughness
            )));
        }
        validate_rgb(&format!("{ctx}.emissive"), self.emissive)?;
        for (name, values) in [
            ("uv_scale", self.uv_scale),
            ("uv_offset", self.uv_offset),
            ("lightmap_uv_scale", self.lightmap_uv_scale),
            ("lightmap_uv_offset", self.lightmap_uv_offset),
        ] {
            if !values
                .iter()
                .all(|v| v.is_finite() && v.abs() <= MAX_UV_MAGNITUDE)
            {
                return Err(render_err(format!(
                    "{ctx}.{name} must be finite with magnitude <= {MAX_UV_MAGNITUDE}"
                )));
            }
        }
        if !self.lightmap_intensity.is_finite() || self.lightmap_intensity < 0.0 {
            return Err(render_err(format!(
                "{ctx}.lightmap_intensity = {} must be finite and >= 0.0",
                self.lightmap_intensity
            )));
        }
        if !self.checker_scale.is_finite() || self.checker_scale < 0.0 {
            return Err(render_err(format!(
                "{ctx}.checker_scale = {} must be finite and >= 0.0",
                self.checker_scale
            )));
        }
        if !self.normal_scale.is_finite() || self.normal_scale < 0.0 {
            return Err(render_err(format!(
                "{ctx}.normal_scale = {} must be finite and >= 0.0",
                self.normal_scale
            )));
        }
        if let Some(cutoff) = self.alpha_cutoff
            && (!cutoff.is_finite() || !(0.0..=1.0).contains(&cutoff))
        {
            return Err(render_err(format!(
                "{ctx}.alpha_cutoff = {cutoff} must be finite in [0.0, 1.0]"
            )));
        }
        if !self.sss_strength.is_finite() || !(0.0..=1.0).contains(&self.sss_strength) {
            return Err(render_err(format!(
                "{ctx}.sss_strength = {} must be finite in [0.0, 1.0]",
                self.sss_strength
            )));
        }
        if !self.sss_curvature.is_finite() || !(0.0..=1.0).contains(&self.sss_curvature) {
            return Err(render_err(format!(
                "{ctx}.sss_curvature = {} must be finite in [0.0, 1.0]",
                self.sss_curvature
            )));
        }
        validate_rgb(&format!("{ctx}.fuzz_color"), self.fuzz_color)?;
        if !self.fuzz_strength.is_finite() || !(0.0..=1.0).contains(&self.fuzz_strength) {
            return Err(render_err(format!(
                "{ctx}.fuzz_strength = {} must be finite in [0.0, 1.0]",
                self.fuzz_strength
            )));
        }
        if !self.micro_detail_scale.is_finite()
            || self.micro_detail_scale <= 0.0
            || self.micro_detail_scale > 1024.0
        {
            return Err(render_err(format!(
                "{ctx}.micro_detail_scale = {} must be finite in (0.0, 1024.0]",
                self.micro_detail_scale
            )));
        }
        if !self.micro_detail_strength.is_finite()
            || !(0.0..=2.0).contains(&self.micro_detail_strength)
        {
            return Err(render_err(format!(
                "{ctx}.micro_detail_strength = {} must be finite in [0.0, 2.0]",
                self.micro_detail_strength
            )));
        }
        self.contact_shading.validate(ctx)?;
        if !self.reflection_strength.is_finite() || !(0.0..=1.0).contains(&self.reflection_strength)
        {
            return Err(render_err(format!(
                "{ctx}.reflection_strength = {} must be finite in [0.0, 1.0]",
                self.reflection_strength
            )));
        }
        for (r, row) in self.surface_params.iter().enumerate() {
            for (c, &v) in row.iter().enumerate() {
                if !v.is_finite() {
                    return Err(render_err(format!(
                        "{ctx}.surface_params[{r}][{c}] = {v} must be finite"
                    )));
                }
            }
        }
        Ok(())
    }
}

/// Strongly-typed procedural or custom mesh specification (zero magic strings).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum Primitive {
    Cube {
        #[serde(with = "crate::mesh::serde_vec3")]
        half_extents: Vec3,
    },
    Sphere {
        radius: f32,
        segments: u16,
        rings: u16,
    },
    Cylinder {
        radius: f32,
        half_height: f32,
        segments: u16,
    },
    Capsule {
        radius: f32,
        half_height: f32,
        segments: u16,
        rings: u16,
    },
    Plane {
        #[serde(with = "crate::mesh::serde_vec2")]
        half_extents: Vec2,
        subdivisions: u16,
    },
    /// Upright camera-facing card centered at [`Instance::position`] (`+Y` world up).
    ///
    /// [`Instance::rotation`] is ignored by upright billboards; `half_extents` are
    /// scaled by `instance.scale.xy`. Each view (including `MultiviewCapture`
    /// and horizontal planar reflections) orients the card independently in the vertex
    /// shader while shadow passes (directional and point-light) orient toward the
    /// directional sun (`+Z` fallback when the sun is strictly vertical) so shadows
    /// stay camera-independent. Pure emissive FX cards should typically set
    /// `cast_shadow = false`. All billboard instances share one unit quad mesh so cards
    /// of different sizes with matching materials batch into a single instanced draw call.
    Billboard {
        #[serde(with = "crate::mesh::serde_vec2")]
        half_extents: Vec2,
    },
    /// Key into [`Frame::custom_meshes`].
    Custom(String),
}

impl Primitive {
    pub fn cube(hx: f32, hy: f32, hz: f32) -> Self {
        Self::Cube {
            half_extents: Vec3::new(hx, hy, hz),
        }
    }

    pub fn sphere(radius: f32) -> Self {
        Self::Sphere {
            radius,
            segments: 20,
            rings: 12,
        }
    }

    pub fn cylinder(radius: f32, half_height: f32) -> Self {
        Self::Cylinder {
            radius,
            half_height,
            segments: 20,
        }
    }

    pub fn capsule(radius: f32, half_height: f32) -> Self {
        Self::Capsule {
            radius,
            half_height,
            segments: 20,
            rings: 8,
        }
    }

    pub fn plane(hx: f32, hz: f32) -> Self {
        Self::Plane {
            half_extents: Vec2::new(hx, hz),
            subdivisions: 1,
        }
    }

    /// Creates an upright (`+Y`) camera-facing billboard card with local half-extents `(hx, hy)`.
    pub fn billboard(hx: f32, hy: f32) -> Self {
        Self::Billboard {
            half_extents: Vec2::new(hx, hy),
        }
    }

    /// Canonical cache key (`String`) for deduplicating identical procedural meshes.
    #[cfg(feature = "gpu")]
    pub(crate) fn cache_key(&self) -> String {
        match self {
            Self::Cube { half_extents: h } => format!(
                "cube:{:08x}:{:08x}:{:08x}",
                f32_bits(h.x),
                f32_bits(h.y),
                f32_bits(h.z)
            ),
            Self::Sphere {
                radius,
                segments,
                rings,
            } => format!("sphere:{:08x}:{segments}:{rings}", f32_bits(*radius)),
            Self::Cylinder {
                radius,
                half_height,
                segments,
            } => format!(
                "cyl:{:08x}:{:08x}:{segments}",
                f32_bits(*radius),
                f32_bits(*half_height)
            ),
            Self::Capsule {
                radius,
                half_height,
                segments,
                rings,
            } => format!(
                "cap:{:08x}:{:08x}:{segments}:{rings}",
                f32_bits(*radius),
                f32_bits(*half_height)
            ),
            Self::Plane {
                half_extents: h,
                subdivisions,
            } => format!(
                "plane:{:08x}:{:08x}:{subdivisions}",
                f32_bits(h.x),
                f32_bits(h.y)
            ),
            Self::Billboard { .. } => "billboard".to_string(),
            Self::Custom(name) => format!("custom:{name}"),
        }
    }

    pub fn validate(
        &self,
        ctx: &str,
        custom_meshes: &BTreeMap<String, MeshData>,
    ) -> Result<(), Error> {
        self.validate_with_lookup(ctx, |name| custom_meshes.contains_key(name))
    }

    fn validate_with_lookup(
        &self,
        ctx: &str,
        has_custom_mesh: impl Fn(&str) -> bool,
    ) -> Result<(), Error> {
        match self {
            Self::Cube { half_extents: h } => {
                if !vec3_finite(*h)
                    || h.x <= 0.0
                    || h.y <= 0.0
                    || h.z <= 0.0
                    || !(h.x * 2.0).is_finite()
                    || !(h.y * 2.0).is_finite()
                    || !(h.z * 2.0).is_finite()
                {
                    return Err(render_err(format!(
                        "{ctx}: Cube half_extents ({}, {}, {}) must be finite, > 0, and non-overflowing",
                        h.x, h.y, h.z
                    )));
                }
            }
            Self::Sphere {
                radius,
                segments,
                rings,
            } => {
                if !radius.is_finite() || *radius <= 0.0 || !(*radius * 2.0).is_finite() {
                    return Err(render_err(format!(
                        "{ctx}: Sphere radius {radius} must be finite, > 0, and non-overflowing"
                    )));
                }
                if *segments < 3 || *segments > MAX_PRIMITIVE_DETAIL {
                    return Err(render_err(format!(
                        "{ctx}: Sphere segments {segments} must be in 3..={MAX_PRIMITIVE_DETAIL}"
                    )));
                }
                if *rings < 2 || *rings > MAX_PRIMITIVE_DETAIL {
                    return Err(render_err(format!(
                        "{ctx}: Sphere rings {rings} must be in 2..={MAX_PRIMITIVE_DETAIL}"
                    )));
                }
            }
            Self::Cylinder {
                radius,
                half_height,
                segments,
            } => {
                if !radius.is_finite() || *radius <= 0.0 || !(*radius * 2.0).is_finite() {
                    return Err(render_err(format!(
                        "{ctx}: Cylinder radius {radius} must be finite, > 0, and non-overflowing"
                    )));
                }
                if !half_height.is_finite()
                    || *half_height <= 0.0
                    || !(*half_height * 2.0).is_finite()
                {
                    return Err(render_err(format!(
                        "{ctx}: Cylinder half_height {half_height} must be finite, > 0, and non-overflowing"
                    )));
                }
                if *segments < 3 || *segments > MAX_PRIMITIVE_DETAIL {
                    return Err(render_err(format!(
                        "{ctx}: Cylinder segments {segments} must be in 3..={MAX_PRIMITIVE_DETAIL}"
                    )));
                }
            }
            Self::Capsule {
                radius,
                half_height,
                segments,
                rings,
            } => {
                if !radius.is_finite() || *radius <= 0.0 || !(*radius * 2.0).is_finite() {
                    return Err(render_err(format!(
                        "{ctx}: Capsule radius {radius} must be finite, > 0, and non-overflowing"
                    )));
                }
                if !half_height.is_finite()
                    || *half_height < 0.0
                    || !(*half_height + *radius).is_finite()
                    || !(2.0 * (*half_height + *radius)).is_finite()
                {
                    return Err(render_err(format!(
                        "{ctx}: Capsule half_height {half_height} + radius {radius} must be finite and non-overflowing"
                    )));
                }
                if *segments < 3 || *segments > MAX_PRIMITIVE_DETAIL {
                    return Err(render_err(format!(
                        "{ctx}: Capsule segments {segments} must be in 3..={MAX_PRIMITIVE_DETAIL}"
                    )));
                }
                if *rings < 2 || *rings > MAX_PRIMITIVE_DETAIL {
                    return Err(render_err(format!(
                        "{ctx}: Capsule rings {rings} must be in 2..={MAX_PRIMITIVE_DETAIL}"
                    )));
                }
            }
            Self::Plane {
                half_extents: h,
                subdivisions,
            } => {
                if !h.x.is_finite()
                    || !h.y.is_finite()
                    || h.x <= 0.0
                    || h.y <= 0.0
                    || !(h.x * 2.0).is_finite()
                    || !(h.y * 2.0).is_finite()
                {
                    return Err(render_err(format!(
                        "{ctx}: Plane half_extents ({}, {}) must be finite, > 0, and non-overflowing",
                        h.x, h.y
                    )));
                }
                if *subdivisions < 1 || *subdivisions > MAX_PRIMITIVE_DETAIL {
                    return Err(render_err(format!(
                        "{ctx}: Plane subdivisions {subdivisions} must be in 1..={MAX_PRIMITIVE_DETAIL}"
                    )));
                }
            }
            Self::Billboard { half_extents: h } => {
                if !h.x.is_finite()
                    || !h.y.is_finite()
                    || h.x <= 0.0
                    || h.y <= 0.0
                    || !(h.x * 2.0).is_finite()
                    || !(h.y * 2.0).is_finite()
                {
                    return Err(render_err(format!(
                        "{ctx}: Billboard half_extents ({}, {}) must be finite, > 0, and non-overflowing",
                        h.x, h.y
                    )));
                }
            }
            Self::Custom(name) => {
                if !has_custom_mesh(name) {
                    return Err(render_err(format!(
                        "{ctx}: Primitive::Custom({name:?}) not found in Frame::custom_meshes or Frame::prepared_meshes"
                    )));
                }
            }
        }
        Ok(())
    }
}

/// Opt-in per-instance first-order (L1) world-space RGB directional diffuse irradiance.
///
/// Evaluated against the final perturbed unit world normal `n` (after normal mapping,
/// micro-detail, contact shading, and any [`SurfaceShaderData`] hook) as:
/// `max(vec3(dot(vec4(n, 1.0), r), dot(vec4(n, 1.0), g), dot(vec4(n, 1.0), b)), vec3(0.0))`
/// (sanitized finite HDR), then multiplied by `albedo * kd_env` (and `kd_planar` on
/// planar-reflective receivers), matching hemisphere `diffuse_ibl` in both main and
/// planar-reflection passes without spending `surface_params` rows or breaking instancing.
///
/// Negative coefficients are valid (directional opposition and ringed L1 fits); non-finite
/// values are rejected during validation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DiffuseIrradianceL1 {
    /// Linear `[nx, ny, nz, constant]` coefficients for red irradiance.
    pub r: [f32; 4],
    /// Linear `[nx, ny, nz, constant]` coefficients for green irradiance.
    pub g: [f32; 4],
    /// Linear `[nx, ny, nz, constant]` coefficients for blue irradiance.
    pub b: [f32; 4],
}

impl DiffuseIrradianceL1 {
    /// Constructs a first-order RGB irradiance triplet from linear `[nx, ny, nz, constant]` rows.
    #[must_use]
    pub const fn new(r: [f32; 4], g: [f32; 4], b: [f32; 4]) -> Self {
        Self { r, g, b }
    }

    /// Validates that every coefficient is finite (`NaN` / `Inf` rejected; negatives allowed).
    pub fn validate(&self, ctx: &str) -> Result<(), Error> {
        for (channel, row) in [("r", self.r), ("g", self.g), ("b", self.b)] {
            for (lane, &v) in row.iter().enumerate() {
                if !v.is_finite() {
                    return Err(render_err(format!(
                        "{ctx}.diffuse_irradiance.{channel}[{lane}] = {v} must be finite"
                    )));
                }
            }
        }
        Ok(())
    }
}

/// One renderable 3D instance in a [`Frame`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Instance {
    /// Stable entity or draw identifier.
    pub id: u64,
    /// Semantic label used by `inspect` and spatial invariants (`grounded`, `subject_visible`, `no_aabb_overlap`).
    pub label: String,
    pub mesh: Primitive,
    #[serde(with = "crate::mesh::serde_vec3")]
    pub position: Vec3,
    #[serde(with = "crate::mesh::serde_quat")]
    pub rotation: Quat,
    #[serde(with = "crate::mesh::serde_vec3")]
    pub scale: Vec3,
    pub material: Material,
    pub cast_shadow: bool,
    /// Optional key into [`Frame::skin_palettes`] for GPU linear blend skinning of a custom mesh.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub skin_palette: Option<u64>,
    /// Optional per-instance first-order (L1) world-space RGB directional diffuse irradiance.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub diffuse_irradiance: Option<DiffuseIrradianceL1>,
}

impl Instance {
    /// Convenience constructor at `(position, Quat::IDENTITY, Vec3::ONE)` with shadow casting enabled.
    pub fn new(
        id: u64,
        label: impl Into<String>,
        mesh: Primitive,
        position: Vec3,
        material: Material,
    ) -> Self {
        Self {
            id,
            label: label.into(),
            mesh,
            position,
            rotation: Quat::IDENTITY,
            scale: Vec3::ONE,
            material,
            cast_shadow: true,
            skin_palette: None,
            diffuse_irradiance: None,
        }
    }

    /// Builder helper to set rotation.
    pub fn with_rotation(mut self, rotation: Quat) -> Self {
        self.rotation = rotation;
        self
    }

    /// Builder helper to set non-uniform scale.
    pub fn with_scale(mut self, scale: Vec3) -> Self {
        self.scale = scale;
        self
    }

    /// Builder helper to toggle shadow casting.
    pub fn with_cast_shadow(mut self, cast_shadow: bool) -> Self {
        self.cast_shadow = cast_shadow;
        self
    }

    /// Builder helper to bind a [`Frame::skin_palettes`] key for GPU linear blend skinning.
    #[must_use]
    pub const fn with_skin_palette(mut self, key: u64) -> Self {
        self.skin_palette = Some(key);
        self
    }

    /// Builder helper to attach per-instance first-order (L1) RGB directional diffuse irradiance.
    #[must_use]
    pub const fn with_diffuse_irradiance(mut self, irradiance: DiffuseIrradianceL1) -> Self {
        self.diffuse_irradiance = Some(irradiance);
        self
    }

    pub fn validate(
        &self,
        idx: usize,
        custom_meshes: &BTreeMap<String, MeshData>,
    ) -> Result<(), Error> {
        self.validate_with_lookup(idx, |name| custom_meshes.contains_key(name))
    }

    fn validate_with_lookup(
        &self,
        idx: usize,
        has_custom_mesh: impl Fn(&str) -> bool,
    ) -> Result<(), Error> {
        let ctx = format!("instances[{idx}] ({})", self.label);
        if !vec3_finite(self.position) {
            return Err(render_err(format!("{ctx}: non-finite position")));
        }
        let q_len_sq = spatial::length_squared4(self.rotation);
        if !quat_finite(self.rotation) || !q_len_sq.is_finite() || q_len_sq <= 1e-12 {
            return Err(render_err(format!(
                "{ctx}: non-finite, zero-length, or overflowing rotation quaternion"
            )));
        }
        if !vec3_finite(self.scale)
            || self.scale.x <= 0.0
            || self.scale.y <= 0.0
            || self.scale.z <= 0.0
            || !(1.0 / self.scale.x).is_finite()
            || !(1.0 / self.scale.y).is_finite()
            || !(1.0 / self.scale.z).is_finite()
        {
            return Err(render_err(format!(
                "{ctx}: scale ({}, {}, {}) must be finite, strictly positive, and have finite inverse",
                self.scale.x, self.scale.y, self.scale.z
            )));
        }
        if !mat4_finite(self.model_matrix()) || !mat4_finite(self.normal_matrix()) {
            return Err(render_err(format!(
                "{ctx}: transform produces non-finite model or normal matrix"
            )));
        }
        self.mesh.validate_with_lookup(&ctx, has_custom_mesh)?;
        if let Primitive::Billboard { half_extents: h } = self.mesh {
            let r_xz = h.x * self.scale.x.abs();
            let hy = h.y * self.scale.y.abs();
            let half = Vec3::new(r_xz, hy, r_xz);
            let wb = Aabb {
                min: self.position - half,
                max: self.position + half,
            };
            if !r_xz.is_finite() || !hy.is_finite() || !aabb_finite(wb) {
                return Err(render_err(format!(
                    "{ctx}: billboard scaled extents overflow to non-finite world bounds"
                )));
            }
        }
        self.material.validate(&ctx)?;
        if let Some(irradiance) = self.diffuse_irradiance {
            irradiance.validate(&ctx)?;
        }
        Ok(())
    }

    /// Deterministic TRS model matrix (`T * R * S`) using `scrim_math::spatial::normalize4`.
    pub fn model_matrix(&self) -> Mat4 {
        let q = spatial::normalize4(self.rotation);
        Mat4::from_scale_rotation_translation(self.scale, q, self.position)
    }

    /// Inverse-transpose of the upper 3x3 model matrix (padded to 4x4) for accurate
    /// world-space lighting normals under non-uniform scaling.
    pub fn normal_matrix(&self) -> Mat4 {
        let q = spatial::normalize4(self.rotation);
        let inv_scale = Vec3::new(1.0 / self.scale.x, 1.0 / self.scale.y, 1.0 / self.scale.z);
        Mat4::from_scale_rotation_translation(inv_scale, q, Vec3::ZERO)
    }

    /// Transforms the 8 corners of `local_aabb` by this instance's model matrix into
    /// a conservative world-space AABB.
    ///
    /// Note: rotating round primitives (spheres, cylinders, capsules) off-axis
    /// transforms their bounding box corners and may inflate extents by up to `sqrt(2)`.
    pub fn world_aabb(&self, local_aabb: Aabb) -> Aabb {
        let m = self.model_matrix();
        let corners = local_aabb.corners();
        let p0 = m.transform_point3(corners[0]);
        let mut min = p0;
        let mut max = p0;
        for c in &corners[1..] {
            let p = m.transform_point3(*c);
            min.x = dmath::min(min.x, p.x);
            min.y = dmath::min(min.y, p.y);
            min.z = dmath::min(min.z, p.z);
            max.x = dmath::max(max.x, p.x);
            max.y = dmath::max(max.y, p.y);
            max.z = dmath::max(max.z, p.z);
        }
        Aabb { min, max }
    }
}

/// Tone-mapping curve applied at the end of the opt-in linear HDR post-FX pipeline.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TonemapMode {
    /// Narkowicz ACES filmic rational fit (matches Scrim's default single-pass renderer).
    #[default]
    Aces,
    /// Global per-channel Reinhard curve `c / (1 + c)`.
    Reinhard,
    /// Analytical AgX curve (inset -> log2 -> 6th-order sigmoid -> outset; see `THIRD_PARTY.md`).
    #[serde(rename = "agx")]
    AgX,
}

const fn default_bloom_spread() -> f32 {
    1.0
}

fn is_default_bloom_spread(v: &f32) -> bool {
    *v == default_bloom_spread()
}

/// Multi-level Jimenez (2014) 13-tap / 3×3 tent bloom configuration (active only when `PostFxConfig::hdr_pipeline` is `true`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct BloomConfig {
    pub enabled: bool,
    /// Linear HDR luma threshold where bloom extraction begins in `[0.0, 65504.0]` (default `1.0`).
    pub threshold: f32,
    /// Soft transition knee width around `threshold` in `[0.0, 1.0]` (default `0.5`).
    pub soft_knee: f32,
    /// Additive bloom strength in `[0.0, 4.0]` (default `0.25`).
    pub intensity: f32,
    /// Pyramid depth in `1..=5` (default `4`).
    pub mip_levels: u8,
    /// Upsample 3×3 tent filter radius scale in source texels across `[0.25, 4.0]` (default `1.0`).
    #[serde(
        default = "default_bloom_spread",
        skip_serializing_if = "is_default_bloom_spread"
    )]
    pub spread: f32,
}

impl Default for BloomConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            threshold: 1.0,
            soft_knee: 0.5,
            intensity: 0.25,
            mip_levels: 4,
            spread: default_bloom_spread(),
        }
    }
}

/// Depth-discontinuity silhouette outline configuration (reads opaque/sky scene depth).
///
/// Uses a 4-neighbor relative view-space depth jump (`|d_n - z| / min(z, d_n)`). At very shallow
/// grazing angles against large flat planes (such as distant horizon floors at low resolution),
/// raise `depth_threshold` if perspective depth gradients exceed the threshold.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct OutlineConfig {
    pub enabled: bool,
    /// Linear RGB outline tint (finite, `>= 0.0`, default black `[0.0, 0.0, 0.0]`).
    pub color: [f32; 3],
    /// Blend opacity in `[0.0, 1.0]` (default `0.85`).
    pub strength: f32,
    /// Relative view-space depth jump threshold in `[1e-4, 10.0]` (default `0.08`).
    pub depth_threshold: f32,
}

impl Default for OutlineConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            color: [0.0, 0.0, 0.0],
            strength: 0.85,
            depth_threshold: 0.08,
        }
    }
}

const fn default_tint_key() -> [f32; 3] {
    [1.0, 1.0, 1.0]
}

fn is_default_contact_ao(v: &ContactAoConfig) -> bool {
    *v == ContactAoConfig::default()
}

fn is_default_ssgi(v: &SsgiConfig) -> bool {
    *v == SsgiConfig::default()
}

fn is_default_dof(v: &DofConfig) -> bool {
    *v == DofConfig::default()
}

fn is_default_spatial_aa(v: &SpatialAaConfig) -> bool {
    *v == SpatialAaConfig::default()
}

fn is_default_tint_key(v: &[f32; 3]) -> bool {
    *v == default_tint_key()
}

fn is_false(v: &bool) -> bool {
    !*v
}

/// 15-tap golden-angle depth-buffer contact ambient occlusion settings (`post_fx.wgsl`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ContactAoConfig {
    pub enabled: bool,
    /// Screen-space sampling radius in `[1.0, 64.0]` pixels (default `10.0`).
    pub radius_px: f32,
    /// World-space occlusion falloff radius in `[0.05, 10.0]` meters (default `0.6`).
    pub world_radius: f32,
    /// View-space depth bias in `[0.0, 0.5]` meters to avoid self-occlusion (default `0.05`).
    pub bias: f32,
    /// Occlusion darkening intensity in `[0.0, 2.0]` (default `0.6`).
    pub strength: f32,
}

impl Default for ContactAoConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            radius_px: 10.0,
            world_radius: 0.6,
            bias: 0.05,
            strength: 0.6,
        }
    }
}

/// Depth-buffer screen-space indirect bounce (`bounced` SSGI) settings (`post_fx.wgsl`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct SsgiConfig {
    pub enabled: bool,
    /// Screen-space bounce gather radius in `[1.0, 64.0]` pixels (default `12.0`).
    pub radius_px: f32,
    /// Indirect bounce multiplier in `[0.0, 4.0]` (default `0.35`).
    pub intensity: f32,
    /// Depth similarity falloff in `[0.05, 50.0]` meters (default `1.5`).
    pub depth_falloff: f32,
}

impl Default for SsgiConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            radius_px: 12.0,
            intensity: 0.35,
            depth_falloff: 1.5,
        }
    }
}

/// Depth-of-field bokeh blur (`focus_blur`) settings (`post_fx.wgsl`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct DofConfig {
    pub enabled: bool,
    /// In-focus view distance in `(0.0, 10000.0]` meters (default `8.0`).
    pub focus_dist: f32,
    /// Depth transition range to full circle-of-confusion in `[0.05, 10000.0]` meters (default `4.0`).
    pub focus_range: f32,
    /// Maximum blur radius in `[0.0, 24.0]` pixels (default `6.0`).
    pub max_blur_px: f32,
}

impl Default for DofConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            focus_dist: 8.0,
            focus_range: 4.0,
            max_blur_px: 6.0,
        }
    }
}

/// Single-pass edge-aware spatial anti-aliasing settings (`post_fx.wgsl`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct SpatialAaConfig {
    pub enabled: bool,
    /// Blend strength in `[0.0, 1.0]` (default `0.75`).
    pub strength: f32,
    /// Tonemapped luma contrast threshold in `[0.01, 1.0]` (default `0.125`).
    pub edge_threshold: f32,
}

impl Default for SpatialAaConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            strength: 0.75,
            edge_threshold: 0.125,
        }
    }
}

/// Opt-in shadowed directional sun shafts (`Issue #67`, requires `hdr_pipeline = true` and `sun.casts_shadow = true`).
///
/// Raymarches along the camera ray clamped to opaque scene depth using `textureSampleCompareLevel`
/// against the directional shadow map and stateless spatial pixel-hash jitter (zero temporal frame state).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct SunShaftsConfig {
    pub enabled: bool,
    /// Additive volumetric scatter intensity in `[0.0, 4.0]` (default `0.6`).
    pub intensity: f32,
    /// Medium scatter density per meter in `[0.0, 2.0]` (default `0.08`).
    pub density: f32,
    /// Henyey–Greenstein phase anisotropy `g` in `[-0.95, 0.95]` (default `0.65`).
    pub anisotropy: f32,
    /// Maximum world integration distance in `(0.0, 500.0]` meters (default `40.0`).
    pub max_distance: f32,
    /// Bounded shadow-map raymarch step count in `1..=MAX_SUN_SHAFT_STEPS` (default `16`).
    pub steps: u32,
}

impl Default for SunShaftsConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            intensity: 0.6,
            density: 0.08,
            anisotropy: 0.65,
            max_distance: 40.0,
            steps: 16,
        }
    }
}

fn is_default_sun_shafts(v: &SunShaftsConfig) -> bool {
    *v == SunShaftsConfig::default()
}

/// Analytical world-space ellipsoid fog volume (`Issue #67`, requires `hdr_pipeline = true`).
///
/// Integrated analytically in unit-sphere space along each camera ray clamped to opaque scene
/// depth (`min(opaque_world_dist, fog_max_distance)`) and composed with global `depth_fog`
/// via single-extinction blending. Stateless animation (drift/pulsing) is caller-driven from
/// `frame.elapsed_s`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct LocalFogVolume {
    /// World-space ellipsoid center `[x, y, z]`.
    #[serde(with = "crate::mesh::serde_vec3")]
    pub center: Vec3,
    /// Positive ellipsoid half-axes `[rx, ry, rz]` in meters (`(0.0, 10_000.0]`).
    #[serde(with = "crate::mesh::serde_vec3")]
    pub radii: Vec3,
    /// Linear RGB in-scatter color (finite `>= 0.0`).
    pub color: [f32; 3],
    /// Peak optical extinction density per meter in `[0.0, 10.0]` (default `0.0`).
    pub density: f32,
    /// Smoothness blend in `[0.0, 1.0]` (`0.0` = uniform slab, `1.0` = `C¹` quadratic falloff, default `1.0`).
    pub falloff: f32,
}

impl Default for LocalFogVolume {
    fn default() -> Self {
        Self {
            center: Vec3::ZERO,
            radii: Vec3::ONE,
            color: [0.65, 0.72, 0.80],
            density: 0.0,
            falloff: 1.0,
        }
    }
}

impl LocalFogVolume {
    /// Creates a smooth-falloff (`falloff = 1.0`) ellipsoid fog volume at `center` with `radii`.
    #[must_use]
    pub const fn new(center: Vec3, radii: Vec3, color: [f32; 3], density: f32) -> Self {
        Self {
            center,
            radii,
            color,
            density,
            falloff: 1.0,
        }
    }

    /// Sets the edge falloff blend in `[0.0, 1.0]` (`0.0` uniform, `1.0` smooth quadratic).
    #[must_use]
    pub const fn with_falloff(mut self, falloff: f32) -> Self {
        self.falloff = falloff;
        self
    }

    /// Validates all volume parameters, failing with `E-RENDER` on non-finite or out-of-range values.
    pub fn validate(&self, idx: usize) -> Result<(), Error> {
        if !vec3_finite(self.center) {
            return Err(render_err(format!(
                "local_fog_volumes[{idx}].center must be finite"
            )));
        }
        for (axis, val) in [
            ("x", self.radii.x),
            ("y", self.radii.y),
            ("z", self.radii.z),
        ] {
            if !val.is_finite() || val <= 0.0 || val > 10_000.0 {
                return Err(render_err(format!(
                    "local_fog_volumes[{idx}].radii.{axis} = {val} must be finite in (0.0, 10000.0]"
                )));
            }
        }
        validate_rgb(&format!("local_fog_volumes[{idx}].color"), self.color)?;
        if !self.density.is_finite() || !(0.0..=10.0).contains(&self.density) {
            return Err(render_err(format!(
                "local_fog_volumes[{idx}].density = {} must be finite in [0.0, 10.0]",
                self.density
            )));
        }
        if !self.falloff.is_finite() || !(0.0..=1.0).contains(&self.falloff) {
            return Err(render_err(format!(
                "local_fog_volumes[{idx}].falloff = {} must be finite in [0.0, 1.0]",
                self.falloff
            )));
        }
        Ok(())
    }
}

fn bounded_local_fog_volumes<'de, D: serde::Deserializer<'de>>(
    d: D,
) -> Result<Vec<LocalFogVolume>, D::Error> {
    struct Vols;
    impl<'de> serde::de::Visitor<'de> for Vols {
        type Value = Vec<LocalFogVolume>;
        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("bounded sequence of local fog volumes")
        }
        fn visit_seq<A: serde::de::SeqAccess<'de>>(
            self,
            mut seq: A,
        ) -> Result<Self::Value, A::Error> {
            let mut out = Vec::new();
            while let Some(v) = seq.next_element::<LocalFogVolume>()? {
                if out.len() == MAX_LOCAL_FOG_VOLUMES {
                    return Err(serde::de::Error::custom(
                        "local_fog_volumes exceed MAX_LOCAL_FOG_VOLUMES",
                    ));
                }
                out.push(v);
            }
            Ok(out)
        }
    }
    d.deserialize_seq(Vols)
}

/// Opt-in linear HDR (`Rgba16Float`) + sampleable `Depth32Float` + unified post-FX
/// settings shared identically across `render()`, `render_to_view()`, and `MultiviewCapture`.
///
/// Note: translucent instances blend in linear HDR without writing depth, so depth-based
/// post effects (`depth_fog`, `local_fog_volumes`, `sun_shafts`, `outline`, `contact_ao`,
/// `ssgi`, `dof`) sample the opaque/sky depth buffer; leave `depth_fog = false` to preserve
/// inline world-distance fog on glass.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct PostFxConfig {
    pub hdr_pipeline: bool,
    pub tonemap: TonemapMode,
    /// Linear exposure multiplier in `(0.0, 64.0]` (default `1.0`).
    pub exposure: f32,
    pub bloom: BloomConfig,
    pub outline: OutlineConfig,
    /// When `true` (and `hdr_pipeline` is `true`), applies `environment.fog_*` in the composite
    /// pass from reconstructed Euclidean ray depth instead of inline in `fs_main`.
    pub depth_fog: bool,
    /// 15-tap golden-angle depth-buffer contact AO (requires `hdr_pipeline = true`).
    #[serde(default, skip_serializing_if = "is_default_contact_ao")]
    pub contact_ao: ContactAoConfig,
    /// Depth-buffer screen-space indirect bounce (requires `hdr_pipeline = true`).
    #[serde(default, skip_serializing_if = "is_default_ssgi")]
    pub ssgi: SsgiConfig,
    /// Depth-of-field bokeh blur with near-field bleed guard (requires `hdr_pipeline = true`).
    #[serde(default, skip_serializing_if = "is_default_dof")]
    pub dof: DofConfig,
    /// Single-pass edge-aware spatial AA (requires `hdr_pipeline = true`).
    #[serde(default, skip_serializing_if = "is_default_spatial_aa")]
    pub spatial_aa: SpatialAaConfig,
    /// Luminance-preserving linear RGB key tint multipliers in `[0.0, 4.0]` (default `[1.0; 3]`).
    #[serde(
        default = "default_tint_key",
        skip_serializing_if = "is_default_tint_key"
    )]
    pub tint_key: [f32; 3],
    /// Opt-in deterministic per-pixel TPDF ±1-LSB quantization dither (default `false`).
    #[serde(default, skip_serializing_if = "is_false")]
    pub dither: bool,
    /// Optional world-space distance cap `(0.0, 100_000.0]` for HDR depth fog and local fog volumes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fog_max_distance: Option<f32>,
    /// Opt-in shadowed directional sun shafts (requires `hdr_pipeline = true` and `sun.casts_shadow = true`).
    #[serde(default, skip_serializing_if = "is_default_sun_shafts")]
    pub sun_shafts: SunShaftsConfig,
}

impl Default for PostFxConfig {
    fn default() -> Self {
        Self {
            hdr_pipeline: false,
            tonemap: TonemapMode::Aces,
            exposure: 1.0,
            bloom: BloomConfig::default(),
            outline: OutlineConfig::default(),
            depth_fog: false,
            contact_ao: ContactAoConfig::default(),
            ssgi: SsgiConfig::default(),
            dof: DofConfig::default(),
            spatial_aa: SpatialAaConfig::default(),
            tint_key: default_tint_key(),
            dither: false,
            fog_max_distance: None,
            sun_shafts: SunShaftsConfig::default(),
        }
    }
}

impl PostFxConfig {
    /// Returns `true` when the PR #47 base HDR/post-FX fields equal their defaults.
    #[must_use]
    pub fn is_v2_default(&self) -> bool {
        let b = BloomConfig::default();
        !self.hdr_pipeline
            && self.tonemap == TonemapMode::Aces
            && self.exposure == 1.0
            && self.bloom.enabled == b.enabled
            && self.bloom.threshold == b.threshold
            && self.bloom.soft_knee == b.soft_knee
            && self.bloom.intensity == b.intensity
            && self.bloom.mip_levels == b.mip_levels
            && self.outline == OutlineConfig::default()
            && !self.depth_fog
    }

    /// Returns `true` when the PR 4a quality post-FX fields equal their defaults.
    #[must_use]
    pub fn is_quality_default(&self) -> bool {
        self.contact_ao == ContactAoConfig::default()
            && self.ssgi == SsgiConfig::default()
            && self.dof == DofConfig::default()
            && self.spatial_aa == SpatialAaConfig::default()
            && self.tint_key == default_tint_key()
            && !self.dither
    }

    /// Returns `true` when the Issue #67 atmosphere fields (`fog_max_distance`, `sun_shafts`) equal their defaults.
    #[must_use]
    pub fn is_atmosphere_default(&self) -> bool {
        self.fog_max_distance.is_none() && self.sun_shafts == SunShaftsConfig::default()
    }

    /// Returns `true` when every field equals [`PostFxConfig::default()`] (with `-0.0 == +0.0`).
    #[must_use]
    pub fn is_default(&self) -> bool {
        self.is_v2_default()
            && is_default_bloom_spread(&self.bloom.spread)
            && self.is_quality_default()
            && self.is_atmosphere_default()
    }

    pub fn validate(&self) -> Result<(), Error> {
        if !self.exposure.is_finite() || self.exposure <= 0.0 || self.exposure > 64.0 {
            return Err(render_err(format!(
                "post_fx.exposure = {} must be finite in (0.0, 64.0]",
                self.exposure
            )));
        }
        if !self.bloom.threshold.is_finite() || !(0.0..=65504.0).contains(&self.bloom.threshold) {
            return Err(render_err(format!(
                "post_fx.bloom.threshold = {} must be finite in [0.0, 65504.0]",
                self.bloom.threshold
            )));
        }
        if !self.bloom.soft_knee.is_finite() || !(0.0..=1.0).contains(&self.bloom.soft_knee) {
            return Err(render_err(format!(
                "post_fx.bloom.soft_knee = {} must be finite in [0.0, 1.0]",
                self.bloom.soft_knee
            )));
        }
        if !self.bloom.intensity.is_finite() || !(0.0..=4.0).contains(&self.bloom.intensity) {
            return Err(render_err(format!(
                "post_fx.bloom.intensity = {} must be finite in [0.0, 4.0]",
                self.bloom.intensity
            )));
        }
        if !(1..=5).contains(&self.bloom.mip_levels) {
            return Err(render_err(format!(
                "post_fx.bloom.mip_levels = {} must be in 1..=5",
                self.bloom.mip_levels
            )));
        }
        if !self.bloom.spread.is_finite() || !(0.25..=4.0).contains(&self.bloom.spread) {
            return Err(render_err(format!(
                "post_fx.bloom.spread = {} must be finite in [0.25, 4.0]",
                self.bloom.spread
            )));
        }
        validate_rgb("post_fx.outline.color", self.outline.color)?;
        if !self.outline.strength.is_finite() || !(0.0..=1.0).contains(&self.outline.strength) {
            return Err(render_err(format!(
                "post_fx.outline.strength = {} must be finite in [0.0, 1.0]",
                self.outline.strength
            )));
        }
        if !self.outline.depth_threshold.is_finite()
            || !(1e-4..=10.0).contains(&self.outline.depth_threshold)
        {
            return Err(render_err(format!(
                "post_fx.outline.depth_threshold = {} must be finite in [1e-4, 10.0]",
                self.outline.depth_threshold
            )));
        }
        if !self.contact_ao.radius_px.is_finite()
            || !(1.0..=64.0).contains(&self.contact_ao.radius_px)
        {
            return Err(render_err(format!(
                "post_fx.contact_ao.radius_px = {} must be finite in [1.0, 64.0]",
                self.contact_ao.radius_px
            )));
        }
        if !self.contact_ao.world_radius.is_finite()
            || !(0.05..=10.0).contains(&self.contact_ao.world_radius)
        {
            return Err(render_err(format!(
                "post_fx.contact_ao.world_radius = {} must be finite in [0.05, 10.0]",
                self.contact_ao.world_radius
            )));
        }
        if !self.contact_ao.bias.is_finite() || !(0.0..=0.5).contains(&self.contact_ao.bias) {
            return Err(render_err(format!(
                "post_fx.contact_ao.bias = {} must be finite in [0.0, 0.5]",
                self.contact_ao.bias
            )));
        }
        if !self.contact_ao.strength.is_finite() || !(0.0..=2.0).contains(&self.contact_ao.strength)
        {
            return Err(render_err(format!(
                "post_fx.contact_ao.strength = {} must be finite in [0.0, 2.0]",
                self.contact_ao.strength
            )));
        }
        if !self.ssgi.radius_px.is_finite() || !(1.0..=64.0).contains(&self.ssgi.radius_px) {
            return Err(render_err(format!(
                "post_fx.ssgi.radius_px = {} must be finite in [1.0, 64.0]",
                self.ssgi.radius_px
            )));
        }
        if !self.ssgi.intensity.is_finite() || !(0.0..=4.0).contains(&self.ssgi.intensity) {
            return Err(render_err(format!(
                "post_fx.ssgi.intensity = {} must be finite in [0.0, 4.0]",
                self.ssgi.intensity
            )));
        }
        if !self.ssgi.depth_falloff.is_finite() || !(0.05..=50.0).contains(&self.ssgi.depth_falloff)
        {
            return Err(render_err(format!(
                "post_fx.ssgi.depth_falloff = {} must be finite in [0.05, 50.0]",
                self.ssgi.depth_falloff
            )));
        }
        if !self.dof.focus_dist.is_finite()
            || self.dof.focus_dist <= 0.0
            || self.dof.focus_dist > 10_000.0
        {
            return Err(render_err(format!(
                "post_fx.dof.focus_dist = {} must be finite in (0.0, 10000.0]",
                self.dof.focus_dist
            )));
        }
        if !self.dof.focus_range.is_finite() || !(0.05..=10_000.0).contains(&self.dof.focus_range) {
            return Err(render_err(format!(
                "post_fx.dof.focus_range = {} must be finite in [0.05, 10000.0]",
                self.dof.focus_range
            )));
        }
        if !self.dof.max_blur_px.is_finite() || !(0.0..=24.0).contains(&self.dof.max_blur_px) {
            return Err(render_err(format!(
                "post_fx.dof.max_blur_px = {} must be finite in [0.0, 24.0]",
                self.dof.max_blur_px
            )));
        }
        if !self.spatial_aa.strength.is_finite() || !(0.0..=1.0).contains(&self.spatial_aa.strength)
        {
            return Err(render_err(format!(
                "post_fx.spatial_aa.strength = {} must be finite in [0.0, 1.0]",
                self.spatial_aa.strength
            )));
        }
        if !self.spatial_aa.edge_threshold.is_finite()
            || !(0.01..=1.0).contains(&self.spatial_aa.edge_threshold)
        {
            return Err(render_err(format!(
                "post_fx.spatial_aa.edge_threshold = {} must be finite in [0.01, 1.0]",
                self.spatial_aa.edge_threshold
            )));
        }
        for (c, &v) in self.tint_key.iter().enumerate() {
            if !v.is_finite() || !(0.0..=4.0).contains(&v) {
                return Err(render_err(format!(
                    "post_fx.tint_key[{c}] = {v} must be finite in [0.0, 4.0]"
                )));
            }
        }
        if let Some(d) = self.fog_max_distance
            && (!d.is_finite() || d <= 0.0 || d > 100_000.0)
        {
            return Err(render_err(format!(
                "post_fx.fog_max_distance = {d} must be finite in (0.0, 100000.0]"
            )));
        }
        let ss = &self.sun_shafts;
        if !ss.intensity.is_finite() || !(0.0..=4.0).contains(&ss.intensity) {
            return Err(render_err(format!(
                "post_fx.sun_shafts.intensity = {} must be finite in [0.0, 4.0]",
                ss.intensity
            )));
        }
        if !ss.density.is_finite() || !(0.0..=2.0).contains(&ss.density) {
            return Err(render_err(format!(
                "post_fx.sun_shafts.density = {} must be finite in [0.0, 2.0]",
                ss.density
            )));
        }
        if !ss.anisotropy.is_finite() || !(-0.95..=0.95).contains(&ss.anisotropy) {
            return Err(render_err(format!(
                "post_fx.sun_shafts.anisotropy = {} must be finite in [-0.95, 0.95]",
                ss.anisotropy
            )));
        }
        if !ss.max_distance.is_finite() || ss.max_distance <= 0.0 || ss.max_distance > 500.0 {
            return Err(render_err(format!(
                "post_fx.sun_shafts.max_distance = {} must be finite in (0.0, 500.0]",
                ss.max_distance
            )));
        }
        if !(1..=MAX_SUN_SHAFT_STEPS).contains(&ss.steps) {
            return Err(render_err(format!(
                "post_fx.sun_shafts.steps = {} must be in 1..={MAX_SUN_SHAFT_STEPS}",
                ss.steps
            )));
        }
        Ok(())
    }
}

/// A depth-tested cue for the selected opaque objects hidden by other opaque geometry.
/// All parts sharing an ID participate. Alpha-tested holes stay open. Blended
/// geometry neither hides nor receives a cue, as it does not write scene depth.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OccludedHighlightConfig {
    /// One to 64 distinct instance IDs. Matching happens after view isolation.
    /// The IR hash preserves the list order. Sort IDs before submitting if
    /// differently ordered selections should produce the same hash.
    #[serde(deserialize_with = "bounded_highlight_ids")]
    pub ids: Vec<u64>,
    /// Linear display RGB in [0, 1], applied after post-processing.
    pub color: [f32; 3],
    /// Fraction of the highlight color blended over the image, in [0, 1].
    /// The hardware blends in linear light on `*UnormSrgb` targets and
    /// in sRGB-encoded space on `*Unorm` targets (including headless
    /// `Rgba8Unorm`). Half green over black gives green byte 188 or 128,
    /// respectively. The destination alpha is preserved.
    pub opacity: f32,
    /// Minimum separation in view-space metres. Must be finite and nonnegative.
    pub depth_threshold: f32,
}

const MAX_HIGHLIGHT_IDS: usize = 64;

fn bounded_highlight_ids<'de, D: serde::Deserializer<'de>>(d: D) -> Result<Vec<u64>, D::Error> {
    struct Ids;
    impl<'de> serde::de::Visitor<'de> for Ids {
        type Value = Vec<u64>;
        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("at most 64 highlight IDs")
        }
        fn visit_seq<A: serde::de::SeqAccess<'de>>(
            self,
            mut seq: A,
        ) -> Result<Self::Value, A::Error> {
            let mut ids = Vec::new();
            while let Some(id) = seq.next_element()? {
                if ids.len() == MAX_HIGHLIGHT_IDS {
                    return Err(serde::de::Error::custom(
                        "occluded_highlight.ids exceeds 64 IDs",
                    ));
                }
                ids.push(id);
            }
            Ok(ids)
        }
    }
    d.deserialize_seq(Ids)
}

impl OccludedHighlightConfig {
    fn validate(&self) -> Result<(), Error> {
        if !(1..=MAX_HIGHLIGHT_IDS).contains(&self.ids.len())
            || self
                .ids
                .iter()
                .enumerate()
                .any(|(i, id)| self.ids[..i].contains(id))
        {
            return Err(render_err(
                "occluded_highlight.ids requires 1..=64 distinct instance IDs",
            ));
        }
        if self.color.iter().any(|v| !(0.0..=1.0).contains(v)) {
            return Err(render_err(
                "occluded_highlight.color must be finite linear RGB in [0, 1]",
            ));
        }
        if !(0.0..=1.0).contains(&self.opacity) {
            return Err(render_err(
                "occluded_highlight.opacity must be finite in [0, 1]",
            ));
        }
        if !self.depth_threshold.is_finite() || self.depth_threshold < 0.0 {
            return Err(render_err(
                "occluded_highlight.depth_threshold must be finite and nonnegative",
            ));
        }
        Ok(())
    }
}

/// Maximum number of roughness-filtered downsample mip levels generated below mip 0
/// for opt-in horizontal planar reflections (`Issue #159`).
pub const MAX_PLANAR_REFLECTION_FILTER_MIPS: u32 = 5;

const fn default_planar_reflection_resolution_scale() -> f32 {
    0.5
}

const fn default_planar_reflection_clip_bias() -> f32 {
    0.02
}

const fn default_planar_reflection_distortion_scale() -> f32 {
    0.04
}

fn is_zero_u32(v: &u32) -> bool {
    *v == 0
}

/// Opt-in horizontal planar reflection configuration (`y = plane_y`) rendered
/// through the shared renderer across `render()`, `render_to_view()`, and
/// `MultiviewCapture`.
///
/// Reflects true off-camera geometry above (or below) the plane using a lazily
/// allocated `Rgba16Float` reflection buffer without MRT or raised WebGPU limits.
/// Surface ripples and wetness contrast remain caller-authored via existing PBR
/// `normal_texture`, `roughness`, `SurfaceShader`, and `elapsed_s`-driven `uv_offset`.
/// Setting `filter_mips > 0` generates an opt-in roughness-filtered mip chain (`1..=5`
/// downsample levels) so smooth puddles remain sharp while rougher damp stone softens
/// continuously across a single receiver.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct PlanarReflectionConfig {
    /// World-space height `Y` of the horizontal reflection plane (finite).
    pub plane_y: f32,
    /// Reflection target resolution scale relative to the main view in `[0.25, 1.0]` (default `0.5`).
    #[serde(default = "default_planar_reflection_resolution_scale")]
    pub resolution_scale: f32,
    /// World-space clip margin on the hidden side of the plane in `[0.0, 1.0]` to prevent
    /// waterline seam cracks (default `0.02`).
    #[serde(default = "default_planar_reflection_clip_bias")]
    pub clip_bias: f32,
    /// Screen-space UV distortion amplitude driven by perturbed surface normals in `[0.0, 0.5]`
    /// (default `0.04`).
    #[serde(default = "default_planar_reflection_distortion_scale")]
    pub distortion_scale: f32,
    /// Opt-in number of filtered downsample mip levels generated below mip 0 in
    /// `0..=MAX_PLANAR_REFLECTION_FILTER_MIPS` (`0..=5`; default `0` preserves single-mip sharp sampling
    /// with zero extra memory or blur passes).
    #[serde(default, skip_serializing_if = "is_zero_u32")]
    pub filter_mips: u32,
}

impl Default for PlanarReflectionConfig {
    fn default() -> Self {
        Self::new(0.0)
    }
}

impl PlanarReflectionConfig {
    /// Creates a horizontal planar reflection plane at `y = plane_y` with default settings
    /// (`resolution_scale = 0.5`, `clip_bias = 0.02`, `distortion_scale = 0.04`, `filter_mips = 0`).
    #[must_use]
    pub const fn new(plane_y: f32) -> Self {
        Self {
            plane_y,
            resolution_scale: default_planar_reflection_resolution_scale(),
            clip_bias: default_planar_reflection_clip_bias(),
            distortion_scale: default_planar_reflection_distortion_scale(),
            filter_mips: 0,
        }
    }

    /// Sets the reflection resolution scale relative to the viewport (`[0.25, 1.0]`).
    #[must_use]
    pub const fn with_resolution_scale(mut self, scale: f32) -> Self {
        self.resolution_scale = scale;
        self
    }

    /// Sets the waterline clip margin in world units (`[0.0, 1.0]`).
    #[must_use]
    pub const fn with_clip_bias(mut self, bias: f32) -> Self {
        self.clip_bias = bias;
        self
    }

    /// Sets the normal-driven screen-space UV distortion strength (`[0.0, 0.5]`).
    #[must_use]
    pub const fn with_distortion_scale(mut self, scale: f32) -> Self {
        self.distortion_scale = scale;
        self
    }

    /// Sets the number of opt-in roughness-filtered downsample mip levels
    /// (`0..=MAX_PLANAR_REFLECTION_FILTER_MIPS`, default `0`).
    #[must_use]
    pub const fn with_filter_mips(mut self, mips: u32) -> Self {
        self.filter_mips = mips;
        self
    }

    /// Validates all fields, failing with `E-RENDER` on non-finite or out-of-range values.
    pub fn validate(&self) -> Result<(), Error> {
        if !self.plane_y.is_finite() {
            return Err(render_err(format!(
                "frame.planar_reflection.plane_y = {} must be finite",
                self.plane_y
            )));
        }
        if !self.resolution_scale.is_finite() || !(0.25..=1.0).contains(&self.resolution_scale) {
            return Err(render_err(format!(
                "frame.planar_reflection.resolution_scale = {} must be finite in [0.25, 1.0]",
                self.resolution_scale
            )));
        }
        if !self.clip_bias.is_finite() || !(0.0..=1.0).contains(&self.clip_bias) {
            return Err(render_err(format!(
                "frame.planar_reflection.clip_bias = {} must be finite in [0.0, 1.0]",
                self.clip_bias
            )));
        }
        if !self.distortion_scale.is_finite() || !(0.0..=0.5).contains(&self.distortion_scale) {
            return Err(render_err(format!(
                "frame.planar_reflection.distortion_scale = {} must be finite in [0.0, 0.5]",
                self.distortion_scale
            )));
        }
        if self.filter_mips > MAX_PLANAR_REFLECTION_FILTER_MIPS {
            return Err(render_err(format!(
                "frame.planar_reflection.filter_mips = {} exceeds MAX_PLANAR_REFLECTION_FILTER_MIPS ({MAX_PLANAR_REFLECTION_FILTER_MIPS})",
                self.filter_mips
            )));
        }
        Ok(())
    }
}

#[derive(Debug)]
struct PreparedMeshInner {
    mesh: MeshData,
    content_hash: [u64; 2],
    ir_content_hash: [u64; 2],
    local_aabb: Aabb,
    uv_in_bounds: bool,
    raw_bytes: u64,
}

/// Validated, immutable, cheaply cloneable (`Arc`-backed) custom triangle mesh.
///
/// Precomputes mesh validation, local AABB, UV range check, and 128-bit content digests
/// once at construction so reusing static geometry across ticks in [`Frame::prepared_meshes`]
/// avoids both `Vec` cloning and per-frame CPU rehashing during GPU cache staging.
#[derive(Clone, Debug)]
pub struct PreparedMesh {
    inner: std::sync::Arc<PreparedMeshInner>,
}

impl PreparedMesh {
    /// Validates `mesh` and caches its local AABB, UV range check, and content hashes once.
    pub fn new(mesh: MeshData) -> Result<Self, Error> {
        mesh.validate("prepared_mesh")?;
        let local_aabb = mesh.local_aabb()?;
        let uv_in_bounds = mesh
            .vertices
            .iter()
            .all(|v| v.uv.iter().all(|c| c.abs() <= MAX_UV_MAGNITUDE));
        let content_hash = mesh.content_hash();
        let ir_content_hash = mesh.ir_content_hash();
        let raw_bytes = mesh.raw_byte_size();
        Ok(Self {
            inner: std::sync::Arc::new(PreparedMeshInner {
                mesh,
                content_hash,
                ir_content_hash,
                local_aabb,
                uv_in_bounds,
                raw_bytes,
            }),
        })
    }

    /// Underlying validated [`MeshData`].
    #[inline]
    pub fn mesh(&self) -> &MeshData {
        &self.inner.mesh
    }

    /// Deterministic 128-bit content hash over raw vertex/index bytes and counts
    /// (matches `CustomMeshCache` invalidation verbatim).
    #[inline]
    pub fn content_hash(&self) -> [u64; 2] {
        self.inner.content_hash
    }

    /// Precomputed local-space bounding box of this mesh.
    #[inline]
    pub fn local_aabb(&self) -> Aabb {
        self.inner.local_aabb
    }

    /// Raw GPU vertex + index buffer byte size.
    #[inline]
    pub fn byte_size(&self) -> u64 {
        self.inner.raw_bytes
    }

    /// Number of vertices in this mesh.
    #[inline]
    pub fn vertex_count(&self) -> usize {
        self.inner.mesh.vertices.len()
    }

    /// Number of triangle indices in this mesh.
    #[inline]
    pub fn index_count(&self) -> usize {
        self.inner.mesh.indices.len()
    }

    #[inline]
    pub(crate) fn uv_in_bounds(&self) -> bool {
        self.inner.uv_in_bounds
    }

    #[inline]
    pub(crate) fn ir_content_hash(&self) -> [u64; 2] {
        self.inner.ir_content_hash
    }
}

impl PartialEq for PreparedMesh {
    fn eq(&self, other: &Self) -> bool {
        std::sync::Arc::ptr_eq(&self.inner, &other.inner)
            || (self.inner.ir_content_hash == other.inner.ir_content_hash
                && self.inner.mesh == other.inner.mesh)
    }
}

impl Serialize for PreparedMesh {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        self.mesh().serialize(s)
    }
}

impl<'de> Deserialize<'de> for PreparedMesh {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(rename = "MeshData", deny_unknown_fields)]
        struct Raw {
            #[serde(deserialize_with = "bounded_mesh_vertices")]
            vertices: Vec<Vertex>,
            #[serde(deserialize_with = "bounded_mesh_indices")]
            indices: Vec<u32>,
        }
        let raw = Raw::deserialize(d)?;
        Self::new(MeshData {
            vertices: raw.vertices,
            indices: raw.indices,
        })
        .map_err(serde::de::Error::custom)
    }
}

fn bounded_mesh_vertices<'de, D: serde::Deserializer<'de>>(d: D) -> Result<Vec<Vertex>, D::Error> {
    struct Stream;
    impl<'de> serde::de::Visitor<'de> for Stream {
        type Value = Vec<Vertex>;
        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("bounded sequence of mesh Vertex entries")
        }
        fn visit_seq<A: serde::de::SeqAccess<'de>>(
            self,
            mut seq: A,
        ) -> Result<Self::Value, A::Error> {
            let mut out = Vec::new();
            while let Some(v) = seq.next_element::<Vertex>()? {
                if out.len() == MAX_VERTICES_PER_MESH {
                    return Err(serde::de::Error::custom(format!(
                        "prepared mesh vertex count exceeds MAX_VERTICES_PER_MESH ({MAX_VERTICES_PER_MESH})"
                    )));
                }
                out.push(v);
            }
            Ok(out)
        }
    }
    d.deserialize_seq(Stream)
}

fn bounded_mesh_indices<'de, D: serde::Deserializer<'de>>(d: D) -> Result<Vec<u32>, D::Error> {
    struct Stream;
    impl<'de> serde::de::Visitor<'de> for Stream {
        type Value = Vec<u32>;
        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("bounded sequence of mesh u32 triangle indices")
        }
        fn visit_seq<A: serde::de::SeqAccess<'de>>(
            self,
            mut seq: A,
        ) -> Result<Self::Value, A::Error> {
            let mut out = Vec::new();
            while let Some(idx) = seq.next_element::<u32>()? {
                if out.len() == MAX_INDICES_PER_MESH {
                    return Err(serde::de::Error::custom(format!(
                        "prepared mesh index count exceeds MAX_INDICES_PER_MESH ({MAX_INDICES_PER_MESH})"
                    )));
                }
                out.push(idx);
            }
            Ok(out)
        }
    }
    d.deserialize_seq(Stream)
}

fn bounded_prepared_meshes<'de, D: serde::Deserializer<'de>>(
    d: D,
) -> Result<BTreeMap<String, PreparedMesh>, D::Error> {
    struct Registry;
    impl<'de> serde::de::Visitor<'de> for Registry {
        type Value = BTreeMap<String, PreparedMesh>;
        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("a bounded map of unique prepared mesh names")
        }
        fn visit_map<A: serde::de::MapAccess<'de>>(
            self,
            mut map: A,
        ) -> Result<Self::Value, A::Error> {
            let mut meshes = BTreeMap::new();
            while let Some(key) = map.next_key::<String>()? {
                if meshes.len() == MAX_CUSTOM_MESHES {
                    return Err(serde::de::Error::custom(format!(
                        "prepared_meshes exceed MAX_CUSTOM_MESHES ({MAX_CUSTOM_MESHES})"
                    )));
                }
                if meshes.contains_key(&key) {
                    return Err(serde::de::Error::custom(format!(
                        "duplicate prepared_meshes key {key:?}"
                    )));
                }
                let mesh = map.next_value::<PreparedMesh>()?;
                meshes.insert(key, mesh);
            }
            Ok(meshes)
        }
    }
    d.deserialize_map(Registry)
}

/// Complete, immutable, strongly-typed 3D Render IR for a single simulation frame.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Frame {
    pub tick: u64,
    pub elapsed_s: f64,
    pub camera: Camera,
    pub environment: Environment,
    pub sun: DirectionalLight,
    pub point_lights: Vec<PointLight>,
    pub custom_meshes: BTreeMap<String, MeshData>,
    /// Opt-in validated, immutable [`PreparedMesh`] registry for zero-copy, zero-rehash
    /// static custom geometry shared across frames (`Primitive::Custom(name)` resolves
    /// against both `custom_meshes` and `prepared_meshes`; duplicate keys are rejected).
    #[serde(
        default,
        skip_serializing_if = "BTreeMap::is_empty",
        deserialize_with = "bounded_prepared_meshes"
    )]
    pub prepared_meshes: BTreeMap<String, PreparedMesh>,
    /// Optional per-vertex [`SkinInfluence`] streams keyed by custom mesh name.
    #[serde(
        default,
        skip_serializing_if = "BTreeMap::is_empty",
        deserialize_with = "bounded_skin_influences"
    )]
    pub skin_influences: BTreeMap<String, SkinInfluenceData>,
    /// Optional per-vertex UV1 lightmap coordinate streams keyed by custom mesh name.
    ///
    /// When present for a `Primitive::Custom(name)` mesh whose material binds
    /// `lightmap_texture`, lightmap sampling reads UV1 instead of vertex UV0 before
    /// applying `Material::lightmap_uv_scale` and `Material::lightmap_uv_offset`.
    #[serde(
        default,
        skip_serializing_if = "BTreeMap::is_empty",
        deserialize_with = "bounded_lightmap_uvs"
    )]
    pub lightmap_uvs: BTreeMap<String, LightmapUvData>,
    /// Optional validated column-major joint matrix palettes keyed by stable numeric ID.
    #[serde(
        default,
        skip_serializing_if = "BTreeMap::is_empty",
        deserialize_with = "bounded_skin_palettes"
    )]
    pub skin_palettes: BTreeMap<u64, SkinPaletteData>,
    /// Decoded, shareable images, ordered by the caller's stable key.
    #[serde(default, deserialize_with = "bounded_textures")]
    pub textures: BTreeMap<u64, TextureData>,
    pub instances: Vec<Instance>,
    /// Opt-in linear HDR + depth post-processing pipeline settings.
    #[serde(default, skip_serializing_if = "PostFxConfig::is_default")]
    pub post_fx: PostFxConfig,
    /// Optional silhouette visible only behind an opaque blocker.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub occluded_highlight: Option<OccludedHighlightConfig>,
    /// Opt-in horizontal planar reflection plane (`y = plane_y`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub planar_reflection: Option<PlanarReflectionConfig>,
    /// Opt-in analytical world-space HDR local fog volumes (capped at [`MAX_LOCAL_FOG_VOLUMES`]).
    #[serde(
        default,
        skip_serializing_if = "Vec::is_empty",
        deserialize_with = "bounded_local_fog_volumes"
    )]
    pub local_fog_volumes: Vec<LocalFogVolume>,
    /// Opt-in rectangular LTC area lights (capped at [`MAX_AREA_LIGHTS`]).
    #[serde(
        default,
        skip_serializing_if = "Vec::is_empty",
        deserialize_with = "bounded_area_lights"
    )]
    pub area_lights: Vec<AreaLight>,
    /// Opt-in bounded WGSL `eval_surface` surface shader snippets keyed by stable
    /// numeric ID (capped at [`MAX_SURFACE_SHADERS`]).
    #[serde(
        default,
        skip_serializing_if = "BTreeMap::is_empty",
        deserialize_with = "bounded_surface_shaders"
    )]
    pub surface_shaders: BTreeMap<u64, SurfaceShaderData>,
}

fn bounded_surface_shaders<'de, D: serde::Deserializer<'de>>(
    d: D,
) -> Result<BTreeMap<u64, SurfaceShaderData>, D::Error> {
    struct Registry;
    impl<'de> serde::de::Visitor<'de> for Registry {
        type Value = BTreeMap<u64, SurfaceShaderData>;
        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("a bounded map of unique surface shader keys")
        }
        fn visit_map<A: serde::de::MapAccess<'de>>(
            self,
            mut map: A,
        ) -> Result<Self::Value, A::Error> {
            let mut shaders = BTreeMap::new();
            while let Some(key) = map.next_key::<u64>()? {
                if shaders.len() == MAX_SURFACE_SHADERS {
                    return Err(serde::de::Error::custom(format!(
                        "surface_shaders exceed MAX_SURFACE_SHADERS ({MAX_SURFACE_SHADERS})"
                    )));
                }
                if shaders.contains_key(&key) {
                    return Err(serde::de::Error::custom(format!(
                        "duplicate surface_shaders key {key}"
                    )));
                }
                let shader = map.next_value::<SurfaceShaderData>()?;
                shaders.insert(key, shader);
            }
            Ok(shaders)
        }
    }
    d.deserialize_map(Registry)
}

impl Default for Frame {
    fn default() -> Self {
        Self {
            tick: 0,
            elapsed_s: 0.0,
            camera: Camera::default(),
            environment: Environment::default(),
            sun: DirectionalLight::default(),
            point_lights: Vec::new(),
            custom_meshes: BTreeMap::new(),
            prepared_meshes: BTreeMap::new(),
            skin_influences: BTreeMap::new(),
            lightmap_uvs: BTreeMap::new(),
            skin_palettes: BTreeMap::new(),
            textures: BTreeMap::new(),
            instances: Vec::new(),
            post_fx: PostFxConfig::default(),
            occluded_highlight: None,
            planar_reflection: None,
            local_fog_volumes: Vec::new(),
            area_lights: Vec::new(),
            surface_shaders: BTreeMap::new(),
        }
    }
}

/// Projected screen-space summary of one [`Instance`] for agent inspection and visual invariants.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ProjectedInstance {
    pub id: u64,
    pub label: String,
    pub world_aabb: Aabb,
    pub on_screen: bool,
    pub clipped: bool,
    /// Minimum WebGPU NDC depth in `[0.0, 1.0]` when in front of the camera, or `-1.0` when completely behind the near plane.
    pub depth_min: f32,
    /// Maximum WebGPU NDC depth in `[0.0, 1.0]` when in front of the camera, or `-1.0` when completely behind the near plane.
    pub depth_max: f32,
    /// Clamped viewport rectangle `[x0, y0, x1, y1]` in pixels (when `on_screen` is true).
    pub screen_bbox: Option<[f32; 4]>,
    /// Percentage (`0.0..=100.0`) of viewport pixels covered by `screen_bbox`.
    pub coverage_pct: f32,
}

type CustomBounds<'a> = BTreeMap<(&'a str, Option<u64>), Aabb>;
type CustomMeshHashes<'a> = BTreeMap<&'a str, std::sync::OnceLock<[u64; 2]>>;

/// One validated, immutable frame and the local bounds of every referenced
/// custom mesh in each pose. Share it across inspection, projection, hashing
/// and rendering. Drop it before changing any part of the source frame.
/// There is no cross-frame cache and no lookup by instance ID.
///
/// ```
/// use scrim_render::{Frame, PreparedFrame};
/// let frame = Frame::default();
/// let prepared = PreparedFrame::prepare(&frame)?;
/// let inspect = prepared.to_inspect_json(640, 360)?;
/// assert_eq!(inspect["ir_hash"], prepared.ir_hash());
/// # Ok::<(), scrim_core::Error>(())
/// ```
#[derive(Debug)]
pub struct PreparedFrame<'a> {
    frame: &'a Frame,
    custom_bounds: CustomBounds<'a>,
    custom_mesh_hashes: CustomMeshHashes<'a>,
}

impl<'a> PreparedFrame<'a> {
    /// Validate and collect local bounds once per distinct mesh/palette pair.
    pub fn prepare(frame: &'a Frame) -> Result<Self, Error> {
        let (custom_bounds, custom_mesh_hashes) = frame.validate_and_collect(true)?;
        Ok(Self {
            frame,
            custom_bounds,
            custom_mesh_hashes,
        })
    }

    /// The exact frame used for preparation.
    pub fn frame(&self) -> &'a Frame {
        self.frame
    }

    /// Canonical Render IR digest. Reuses validation, including skin checks.
    pub fn ir_hash(&self) -> String {
        self.frame.ir_hash_validated()
    }

    /// Returns `(content_hash, bytes_hashed_now)` for a custom or prepared mesh.
    ///
    /// `bytes_hashed_now` is `0` for [`PreparedMesh`] entries (hashed once at construction)
    /// and for repeat lookups of raw `Frame::custom_meshes` on the same [`PreparedFrame`].
    #[cfg_attr(not(feature = "gpu"), allow(dead_code))]
    pub(crate) fn custom_mesh_hash(&self, name: &str) -> Option<([u64; 2], u64)> {
        if let Some(pm) = self.frame.prepared_meshes.get(name) {
            return Some((pm.content_hash(), 0));
        }
        let cell = self.custom_mesh_hashes.get(name)?;
        let mut hashed_bytes = 0u64;
        let hash = *cell.get_or_init(|| {
            let mesh = &self.frame.custom_meshes[name];
            hashed_bytes = mesh.raw_byte_size();
            mesh.content_hash()
        });
        Some((hash, hashed_bytes))
    }

    /// World bounds of the entire scene, or the standard empty-scene box.
    pub fn scene_aabb(&self) -> Result<Aabb, Error> {
        self.instances_aabb(&self.frame.instances)
    }

    pub(crate) fn instances_aabb(&self, instances: &[Instance]) -> Result<Aabb, Error> {
        Ok(self
            .bounds_for(instances, |_| true)?
            .unwrap_or_else(empty_scene_bounds))
    }

    pub(crate) fn bounds_for(
        &self,
        instances: &[Instance],
        include: impl Fn(&Instance) -> bool,
    ) -> Result<Option<Aabb>, Error> {
        union_bounds(instances, include, |index, inst| {
            self.instance_world_aabb(index, inst)
        })
    }

    /// Accept an instance from the source frame or its ordered multiview subset.
    pub(crate) fn instance_world_aabb(&self, index: usize, inst: &Instance) -> Result<Aabb, Error> {
        let Primitive::Custom(name) = &inst.mesh else {
            return self.frame.instance_world_aabb(inst);
        };
        custom_world_bounds(index, inst, self.local(index, name, inst.skin_palette)?)
    }

    fn local(&self, index: usize, name: &str, palette: Option<u64>) -> Result<Aabb, Error> {
        self.custom_bounds
            .get(&(name, palette))
            .copied()
            .ok_or_else(|| {
                render_err(format!(
                    "instance {index} has no prepared bounds for {name:?}"
                ))
            })
    }

    /// Inspect projected geometry without revalidating or reskinning the frame.
    pub fn to_inspect_json(&self, width: u32, height: u32) -> Result<Value, Error> {
        let projected = self.project_instances(width, height)?;
        Ok(self
            .frame
            .inspect_projected(width, height, &self.ir_hash(), &projected))
    }
}

fn empty_scene_bounds() -> Aabb {
    Aabb {
        min: Vec3::splat(-5.0),
        max: Vec3::splat(5.0),
    }
}

fn projected_world_bounds(inst: &Instance, local: Aabb) -> Result<Aabb, Error> {
    let wb = inst.world_aabb(local);
    if !aabb_finite(wb) {
        return Err(render_err(format!(
            "instance {:?} (id={}): world_aabb overflowed to non-finite coordinates",
            inst.label, inst.id
        )));
    }
    Ok(wb)
}

fn custom_world_bounds(index: usize, inst: &Instance, local: Aabb) -> Result<Aabb, Error> {
    let b = inst.world_aabb(local);
    if !aabb_finite(b) {
        return Err(render_err(format!(
            "instance {index} (id {}, label {:?}) has non-finite bounds",
            inst.id, inst.label
        )));
    }
    Ok(b)
}

fn union_bounds<'a>(
    instances: &'a [Instance],
    include: impl Fn(&Instance) -> bool,
    mut world: impl FnMut(usize, &'a Instance) -> Result<Aabb, Error>,
) -> Result<Option<Aabb>, Error> {
    let mut bounds = None::<Aabb>;
    for (index, inst) in instances.iter().enumerate().filter(|(_, i)| include(i)) {
        let b = world(index, inst)?;
        bounds = Some(bounds.map_or(b, |a| a.union(b)));
    }
    Ok(bounds)
}

impl Frame {
    /// Creates a new [`Frame`] populated with `sim`'s current tick and elapsed
    /// game seconds (`sim.tick()`, `sim.try_elapsed()?`) and default camera,
    /// environment, and directional sunlight.
    pub fn from_sim(sim: &Sim) -> Result<Self, Error> {
        Ok(Self {
            tick: sim.tick(),
            elapsed_s: sim.try_elapsed()?,
            ..Self::default()
        })
    }

    /// Looks up a custom mesh by key in either [`Frame::custom_meshes`] or [`Frame::prepared_meshes`].
    #[inline]
    pub fn custom_mesh(&self, name: &str) -> Option<&MeshData> {
        self.custom_meshes
            .get(name)
            .or_else(|| self.prepared_meshes.get(name).map(PreparedMesh::mesh))
    }

    /// Returns `true` if `name` is registered in either [`Frame::custom_meshes`] or [`Frame::prepared_meshes`].
    #[inline]
    pub fn has_custom_mesh(&self, name: &str) -> bool {
        self.custom_meshes.contains_key(name) || self.prepared_meshes.contains_key(name)
    }

    /// Validates every camera, light, environment, custom mesh, skin registry, and instance field.
    pub fn validate(&self) -> Result<(), Error> {
        self.validate_and_collect(false).map(drop)
    }

    // Validation alone need not walk unskinned vertices a second time.
    fn validate_and_collect(
        &self,
        collect_static: bool,
    ) -> Result<(CustomBounds<'_>, CustomMeshHashes<'_>), Error> {
        if !self.elapsed_s.is_finite() || self.elapsed_s < 0.0 {
            return Err(render_err(format!(
                "frame.elapsed_s = {} must be finite and >= 0.0",
                self.elapsed_s
            )));
        }
        self.camera.validate()?;
        self.environment.validate()?;
        self.sun.validate()?;
        self.post_fx.validate()?;
        if let Some(highlight) = &self.occluded_highlight {
            highlight.validate()?;
        }
        if self.environment.transparent_background && self.post_fx.hdr_pipeline {
            return Err(render_err(
                "environment.transparent_background cannot be combined with post_fx.hdr_pipeline",
            ));
        }
        if let Some(refl) = self.planar_reflection {
            refl.validate()?;
        }
        if self.local_fog_volumes.len() > MAX_LOCAL_FOG_VOLUMES {
            return Err(render_err(format!(
                "frame has {} local fog volumes (maximum is {MAX_LOCAL_FOG_VOLUMES})",
                self.local_fog_volumes.len()
            )));
        }
        for (i, vol) in self.local_fog_volumes.iter().enumerate() {
            vol.validate(i)?;
        }
        if self.area_lights.len() > MAX_AREA_LIGHTS {
            return Err(render_err(format!(
                "frame has {} area lights (maximum is {MAX_AREA_LIGHTS})",
                self.area_lights.len()
            )));
        }
        for (i, al) in self.area_lights.iter().enumerate() {
            al.validate(i)?;
        }
        if self.point_lights.len() > MAX_POINT_LIGHTS {
            return Err(render_err(format!(
                "frame has {} point lights (maximum is {MAX_POINT_LIGHTS})",
                self.point_lights.len()
            )));
        }
        let mut shadowed_points = 0usize;
        for (i, pl) in self.point_lights.iter().enumerate() {
            pl.validate(i)?;
            if pl.casts_shadow {
                shadowed_points += 1;
            }
        }
        if shadowed_points > MAX_SHADOWED_POINT_LIGHTS {
            return Err(render_err(format!(
                "frame has {shadowed_points} shadowed point lights (maximum is {MAX_SHADOWED_POINT_LIGHTS})"
            )));
        }
        let total_custom_meshes = self
            .custom_meshes
            .len()
            .saturating_add(self.prepared_meshes.len());
        if total_custom_meshes > MAX_CUSTOM_MESHES {
            return Err(render_err(format!(
                "frame has {total_custom_meshes} custom meshes (maximum is {MAX_CUSTOM_MESHES})"
            )));
        }
        let mut custom_mesh_hashes = CustomMeshHashes::new();
        for (name, mesh) in &self.custom_meshes {
            if name.trim().is_empty() {
                return Err(render_err("custom_meshes key must not be empty"));
            }
            mesh.validate(&format!("custom_meshes[{name:?}]"))?;
            if collect_static {
                custom_mesh_hashes.insert(name.as_str(), std::sync::OnceLock::new());
            }
        }
        for name in self.prepared_meshes.keys() {
            if name.trim().is_empty() {
                return Err(render_err("prepared_meshes key must not be empty"));
            }
            if self.custom_meshes.contains_key(name) {
                return Err(render_err(format!(
                    "duplicate custom mesh key {name:?} in both Frame::custom_meshes and Frame::prepared_meshes"
                )));
            }
        }
        if self.skin_palettes.len() > MAX_SKIN_PALETTES {
            return Err(render_err(format!(
                "frame has {} skin palettes (maximum is {MAX_SKIN_PALETTES})",
                self.skin_palettes.len()
            )));
        }
        let mut total_skin_mats = 0usize;
        for (&key, pal) in &self.skin_palettes {
            validate_skin_palette(pal.matrices())
                .map_err(|e| render_err(format!("skin_palettes[{key}]: {}", e.message)))?;
            total_skin_mats = total_skin_mats
                .checked_add(pal.bone_count())
                .ok_or_else(|| render_err("skin_palettes matrix count overflow"))?;
            if total_skin_mats > MAX_FRAME_SKIN_MATRICES {
                return Err(render_err(format!(
                    "frame skin_palettes contain {total_skin_mats} matrices (maximum is {MAX_FRAME_SKIN_MATRICES})"
                )));
            }
        }
        if self.skin_influences.len() > MAX_CUSTOM_MESHES {
            return Err(render_err(format!(
                "frame has {} skin influence streams (maximum is {MAX_CUSTOM_MESHES})",
                self.skin_influences.len()
            )));
        }
        let mut remaining_skin_bytes = MAX_FRAME_SKIN_INFLUENCE_BYTES;
        for (name, inf) in &self.skin_influences {
            let mesh = self.custom_mesh(name).ok_or_else(|| {
                render_err(format!(
                    "skin_influences[{name:?}] has no matching custom_meshes or prepared_meshes entry"
                ))
            })?;
            validate_skin_influences(inf.influences(), MAX_SKIN_BONES)
                .map_err(|e| render_err(format!("skin_influences[{name:?}]: {}", e.message)))?;
            if inf.len() != mesh.vertices.len() {
                return Err(render_err(format!(
                    "skin_influences[{name:?}] length {} does not match custom mesh {name:?} vertex count {}",
                    inf.len(),
                    mesh.vertices.len()
                )));
            }
            remaining_skin_bytes = remaining_skin_bytes
                .checked_sub(inf.byte_size())
                .ok_or_else(|| {
                    render_err(format!(
                        "registered skin_influences exceed {MAX_FRAME_SKIN_INFLUENCE_BYTES} bytes"
                    ))
                })?;
        }
        if self.lightmap_uvs.len() > MAX_CUSTOM_MESHES {
            return Err(render_err(format!(
                "frame has {} lightmap UV streams (maximum is {MAX_CUSTOM_MESHES})",
                self.lightmap_uvs.len()
            )));
        }
        let mut remaining_lightmap_bytes = MAX_FRAME_LIGHTMAP_UV_BYTES;
        for (name, lm) in &self.lightmap_uvs {
            let mesh = self.custom_mesh(name).ok_or_else(|| {
                render_err(format!(
                    "lightmap_uvs[{name:?}] has no matching custom_meshes or prepared_meshes entry"
                ))
            })?;
            if lm.len() != mesh.vertices.len() {
                return Err(render_err(format!(
                    "lightmap_uvs[{name:?}] length {} does not match custom mesh {name:?} vertex count {}",
                    lm.len(),
                    mesh.vertices.len()
                )));
            }
            remaining_lightmap_bytes = remaining_lightmap_bytes
                .checked_sub(lm.byte_size())
                .ok_or_else(|| {
                    render_err(format!(
                        "registered lightmap_uvs exceed {MAX_FRAME_LIGHTMAP_UV_BYTES} bytes"
                    ))
                })?;
        }
        if self.instances.len() > MAX_INSTANCES {
            return Err(render_err(format!(
                "frame has {} instances (maximum is {MAX_INSTANCES})",
                self.instances.len()
            )));
        }
        if self.surface_shaders.len() > MAX_SURFACE_SHADERS {
            return Err(render_err(format!(
                "frame has {} surface shaders (maximum is {MAX_SURFACE_SHADERS})",
                self.surface_shaders.len()
            )));
        }
        if self.textures.len() > MAX_TEXTURES {
            return Err(render_err(format!(
                "frame has {} textures (maximum is {MAX_TEXTURES})",
                self.textures.len()
            )));
        }
        let mut remaining = MAX_REGISTERED_TEXTURE_BYTES;
        for tex in self.textures.values() {
            TextureData::check_size(tex.width, tex.height, tex.byte_size())?;
            remaining = remaining.checked_sub(tex.byte_size()).ok_or_else(|| {
                render_err(format!(
                    "registered texture bytes exceed {MAX_REGISTERED_TEXTURE_BYTES}"
                ))
            })?;
        }
        let mut sampled_meshes = std::collections::BTreeSet::new();
        let mut bounds = CustomBounds::new();
        let mut used = std::collections::BTreeSet::new();
        let mut bytes = 0;
        for (i, inst) in self.instances.iter().enumerate() {
            inst.validate_with_lookup(i, |name| self.has_custom_mesh(name))?;
            if let Some(pkey) = inst.skin_palette {
                let Primitive::Custom(name) = &inst.mesh else {
                    return Err(render_err(format!(
                        "instances[{i}] ({}) sets skin_palette={pkey} on non-custom primitive",
                        inst.label
                    )));
                };
                let pal = self.skin_palettes.get(&pkey).ok_or_else(|| {
                    render_err(format!(
                        "instances[{i}] ({}) references missing skin_palette key {pkey}",
                        inst.label
                    ))
                })?;
                let inf = self.skin_influences.get(name).ok_or_else(|| {
                    render_err(format!(
                        "instances[{i}] ({}) uses skin_palette={pkey} on custom mesh {name:?} without matching skin_influences",
                        inst.label
                    ))
                })?;
                if let std::collections::btree_map::Entry::Vacant(entry) =
                    bounds.entry((name.as_str(), Some(pkey)))
                {
                    let mesh = self
                        .custom_mesh(name)
                        .expect("validated custom mesh exists");
                    let local = inf.posed_bounds(mesh, pal).map_err(|e| {
                        render_err(format!(
                            "instances[{i}] ({}) skinning validation failed: {}",
                            inst.label, e.message
                        ))
                    })?;
                    entry.insert(local);
                }
            } else if collect_static
                && let Primitive::Custom(name) = &inst.mesh
                && let std::collections::btree_map::Entry::Vacant(entry) =
                    bounds.entry((name.as_str(), None))
            {
                let local = if let Some(pm) = self.prepared_meshes.get(name) {
                    pm.local_aabb()
                } else {
                    self.custom_meshes[name].local_aabb()?
                };
                entry.insert(local);
            }
            if let Some(shader_key) = inst.material.surface_shader
                && !self.surface_shaders.contains_key(&shader_key)
            {
                return Err(render_err(format!(
                    "instances[{i}].material.surface_shader references missing surface_shaders key {shader_key}"
                )));
            }
            // Check UV0-sampled custom meshes (base UV textures, surface-shader, or lightmap fallback without UV1), once per mesh.
            if let Primitive::Custom(name) = &inst.mesh
                && (inst.material.has_uv_texture()
                    || inst.material.surface_shader.is_some()
                    || (inst.material.lightmap_texture.is_some()
                        && !self.lightmap_uvs.contains_key(name.as_str())))
                && sampled_meshes.insert(name)
            {
                let uv_out_of_bounds = if let Some(pm) = self.prepared_meshes.get(name) {
                    !pm.uv_in_bounds()
                } else {
                    self.custom_meshes[name]
                        .vertices
                        .iter()
                        .any(|v| v.uv.iter().any(|c| c.abs() > MAX_UV_MAGNITUDE))
                };
                if uv_out_of_bounds {
                    return Err(render_err(format!(
                        "instances[{i}] samples custom mesh {name:?} with UV magnitude above {MAX_UV_MAGNITUDE}"
                    )));
                }
            }
            if !inst.material.has_any_texture() {
                continue;
            }
            let slots = [
                (
                    "base_color_texture",
                    inst.material.base_color_texture,
                    TextureColorSpace::Srgb,
                ),
                (
                    "normal_texture",
                    inst.material.normal_texture,
                    TextureColorSpace::Linear,
                ),
                (
                    "metallic_roughness_texture",
                    inst.material.metallic_roughness_texture,
                    TextureColorSpace::Linear,
                ),
                (
                    "emissive_texture",
                    inst.material.emissive_texture,
                    TextureColorSpace::Srgb,
                ),
                (
                    "micro_detail_texture",
                    inst.material.micro_detail_texture,
                    TextureColorSpace::Linear,
                ),
                (
                    "lightmap_texture",
                    inst.material.lightmap_texture,
                    TextureColorSpace::Linear,
                ),
            ];
            for (slot_name, opt_key, expected_space) in slots {
                let Some(key) = opt_key else {
                    continue;
                };
                let tex = self.textures.get(&key).ok_or_else(|| {
                    render_err(format!(
                        "instances[{i}].material.{slot_name} references missing texture key {key}"
                    ))
                })?;
                if tex.color_space != expected_space {
                    return Err(render_err(format!(
                        "instances[{i}].material.{slot_name} expects {expected_space:?} texture, but textures[{key}] is {:?}",
                        tex.color_space
                    )));
                }
                if used.insert(key) {
                    bytes += tex.byte_size();
                    if used.len() > MAX_FRAME_TEXTURES || bytes > MAX_FRAME_TEXTURE_BYTES {
                        return Err(render_err(format!(
                            "frame references {} textures ({bytes} bytes), maximum {MAX_FRAME_TEXTURES} textures ({MAX_FRAME_TEXTURE_BYTES} bytes)",
                            used.len()
                        )));
                    }
                }
            }
        }
        Ok((bounds, custom_mesh_hashes))
    }

    fn custom_local_aabb(
        &self,
        name: &str,
        skin_palette: Option<u64>,
        label: &str,
    ) -> Result<Aabb, Error> {
        if let Some(pkey) = skin_palette {
            let mesh = self.custom_mesh(name).ok_or_else(|| {
                render_err(format!("instance {label:?}: unknown custom mesh {name:?}"))
            })?;
            let pal = self.skin_palettes.get(&pkey).ok_or_else(|| {
                render_err(format!(
                    "instance {label:?}: missing skin_palette key {pkey}"
                ))
            })?;
            let inf = self.skin_influences.get(name).ok_or_else(|| {
                render_err(format!(
                    "instance {label:?}: custom mesh {name:?} has no matching skin_influences"
                ))
            })?;
            inf.posed_bounds(mesh, pal)
        } else if let Some(pm) = self.prepared_meshes.get(name) {
            Ok(pm.local_aabb())
        } else {
            let mesh = self.custom_meshes.get(name).ok_or_else(|| {
                render_err(format!("instance {label:?}: unknown custom mesh {name:?}"))
            })?;
            mesh.local_aabb()
        }
    }

    /// Computes the world-space AABB for `inst`, looking up custom meshes and applying
    /// bound skinning palettes if present.
    pub fn instance_world_aabb(&self, inst: &Instance) -> Result<Aabb, Error> {
        match &inst.mesh {
            Primitive::Custom(name) => {
                let local = self.custom_local_aabb(name, inst.skin_palette, &inst.label)?;
                projected_world_bounds(inst, local)
            }
            Primitive::Billboard { half_extents: h } => {
                if let Some(pkey) = inst.skin_palette {
                    return Err(render_err(format!(
                        "instance {:?} (id={}): skin_palette={pkey} is only supported on custom meshes",
                        inst.label, inst.id
                    )));
                }
                let r_xz = h.x * inst.scale.x.abs();
                let hy = h.y * inst.scale.y.abs();
                let half = Vec3::new(r_xz, hy, r_xz);
                let wb = Aabb {
                    min: inst.position - half,
                    max: inst.position + half,
                };
                if !r_xz.is_finite() || !hy.is_finite() || !aabb_finite(wb) {
                    return Err(render_err(format!(
                        "instance {:?} (id={}): world_aabb overflowed to non-finite coordinates",
                        inst.label, inst.id
                    )));
                }
                Ok(wb)
            }
            other => {
                if let Some(pkey) = inst.skin_palette {
                    return Err(render_err(format!(
                        "instance {:?} (id={}): skin_palette={pkey} is only supported on custom meshes",
                        inst.label, inst.id
                    )));
                }
                let local = primitive_local_aabb(other)
                    .expect("non-custom primitive always has local AABB");
                projected_world_bounds(inst, local)
            }
        }
    }

    /// Computes the union world-space AABB across all instances (or a default unit box if empty).
    pub fn scene_aabb(&self) -> Result<Aabb, Error> {
        // Retain the standalone geometry query: no unrelated camera,
        // material or environment validation is required to get bounds.
        let mut cache = CustomBounds::new();
        let bounds = union_bounds(
            &self.instances,
            |_| true,
            |index, inst| {
                let Primitive::Custom(key) = &inst.mesh else {
                    return self.instance_world_aabb(inst);
                };
                let local = match cache.entry((key.as_str(), inst.skin_palette)) {
                    std::collections::btree_map::Entry::Occupied(e) => *e.get(),
                    std::collections::btree_map::Entry::Vacant(e) => {
                        *e.insert(self.custom_local_aabb(key, inst.skin_palette, &inst.label)?)
                    }
                };
                custom_world_bounds(index, inst, local)
            },
        )?;
        Ok(bounds.unwrap_or_else(empty_scene_bounds))
    }

    /// Projects every instance in this frame into screen-space pixel coordinates
    /// for viewport `(width, height)`.
    pub fn project_instances(
        &self,
        width: u32,
        height: u32,
    ) -> Result<Vec<ProjectedInstance>, Error> {
        PreparedFrame::prepare(self)?.project_instances(width, height)
    }
}

impl PreparedFrame<'_> {
    /// Project each instance using the validated camera and stored pose bounds.
    pub fn project_instances(
        &self,
        width: u32,
        height: u32,
    ) -> Result<Vec<ProjectedInstance>, Error> {
        if width == 0 || height == 0 {
            return Err(render_err(format!(
                "viewport dimensions must be > 0, got {width}x{height}"
            )));
        }
        let vp = self.frame.camera.view_projection(width, height);
        if !mat4_finite(vp) {
            return Err(render_err(
                "camera view-projection matrix overflowed to non-finite values",
            ));
        }
        let wf = width as f32;
        let hf = height as f32;
        let area = wf * hf;
        let w_eps = self.frame.camera.near * 0.5;

        const EDGES: [(usize, usize); 12] = [
            (0, 1),
            (2, 3),
            (4, 5),
            (6, 7),
            (0, 2),
            (1, 3),
            (4, 6),
            (5, 7),
            (0, 4),
            (1, 5),
            (2, 6),
            (3, 7),
        ];

        let mut out = Vec::with_capacity(self.frame.instances.len());
        for (index, inst) in self.frame.instances.iter().enumerate() {
            let world_aabb = match &inst.mesh {
                Primitive::Custom(name) => {
                    projected_world_bounds(inst, self.local(index, name, inst.skin_palette)?)?
                }
                _ => self.frame.instance_world_aabb(inst)?,
            };
            let corners = world_aabb.corners();
            let mut clip_corners = [Vec4::ZERO; 8];
            let mut all_in_frustum = true;

            for (dst, c) in clip_corners.iter_mut().zip(corners) {
                let clip = vp * Vec4::new(c.x, c.y, c.z, 1.0);
                if !vec4_finite(clip) {
                    return Err(render_err(format!(
                        "instance {:?} (id={}): projected clip coordinate is non-finite",
                        inst.label, inst.id
                    )));
                }
                *dst = clip;
                // Positive NaN-safe frustum membership test.
                if !(clip.w >= self.frame.camera.near
                    && clip.z >= 0.0
                    && clip.z <= clip.w
                    && clip.x.abs() <= clip.w
                    && clip.y.abs() <= clip.w)
                {
                    all_in_frustum = false;
                }
            }

            let mut any_in_front = false;
            let mut min_x = f32::INFINITY;
            let mut max_x = f32::NEG_INFINITY;
            let mut min_y = f32::INFINITY;
            let mut max_y = f32::NEG_INFINITY;
            let mut depth_min = f32::INFINITY;
            let mut depth_max = f32::NEG_INFINITY;

            let mut accumulate = |clip: Vec4| {
                if clip.w >= w_eps {
                    let ndc_x = clip.x / clip.w;
                    let ndc_y = clip.y / clip.w;
                    let ndc_z = clip.z / clip.w;
                    if ndc_x.is_finite() && ndc_y.is_finite() && ndc_z.is_finite() {
                        any_in_front = true;
                        let px = (ndc_x * 0.5 + 0.5) * wf;
                        let py = (0.5 - ndc_y * 0.5) * hf;
                        min_x = dmath::min(min_x, px);
                        max_x = dmath::max(max_x, px);
                        min_y = dmath::min(min_y, py);
                        max_y = dmath::max(max_y, py);
                        depth_min = dmath::min(depth_min, ndc_z);
                        depth_max = dmath::max(depth_max, ndc_z);
                    }
                }
            };

            for &c in &clip_corners {
                if c.z >= 0.0 && c.w >= w_eps {
                    accumulate(c);
                }
            }
            // Clip edges crossing the near plane (`clip.z == 0.0`) so large surfaces
            // extending behind the camera still cover the foreground viewport accurately.
            // Analytically, `clip.z == 0.0` implies `view_z == -near` => `clip.w == near`,
            // eliminating catastrophic cancellation on huge world extents.
            for (i, j) in EDGES {
                let a = clip_corners[i];
                let b = clip_corners[j];
                let a_in = a.z >= 0.0 && a.w >= w_eps;
                let b_in = b.z >= 0.0 && b.w >= w_eps;
                if a_in != b_in {
                    let denom = a.z - b.z;
                    if denom.abs() > 0.0 && denom.is_finite() {
                        let t = dmath::clamp(a.z / denom, 0.0, 1.0);
                        let p = Vec4::new(
                            a.x + (b.x - a.x) * t,
                            a.y + (b.y - a.y) * t,
                            0.0,
                            self.frame.camera.near,
                        );
                        accumulate(p);
                    }
                }
            }

            let (on_screen, screen_bbox, coverage_pct) =
                if any_in_front && depth_max >= 0.0 && depth_min <= 1.0 {
                    let cx0 = dmath::clamp(min_x, 0.0, wf);
                    let cy0 = dmath::clamp(min_y, 0.0, hf);
                    let cx1 = dmath::clamp(max_x, 0.0, wf);
                    let cy1 = dmath::clamp(max_y, 0.0, hf);
                    let bw = dmath::max(0.0, cx1 - cx0);
                    let bh = dmath::max(0.0, cy1 - cy0);
                    let visible = bw > 0.0 && bh > 0.0;
                    let cov = if visible {
                        (bw * bh / area) * 100.0
                    } else {
                        0.0
                    };
                    (visible, visible.then_some([cx0, cy0, cx1, cy1]), cov)
                } else {
                    (false, None, 0.0)
                };

            out.push(ProjectedInstance {
                id: inst.id,
                label: inst.label.clone(),
                world_aabb,
                on_screen,
                clipped: on_screen && !all_in_frustum,
                depth_min: if depth_min.is_finite() {
                    depth_min
                } else {
                    -1.0
                },
                depth_max: if depth_max.is_finite() {
                    depth_max
                } else {
                    -1.0
                },
                screen_bbox,
                coverage_pct,
            });
        }
        Ok(out)
    }
}

impl Frame {
    /// Computes a canonical 64-bit FNV-1a hex digest of this validated Render IR
    /// (bit-identical across `x86_64` and `arm64`, `dev` and `release`).
    pub fn ir_hash(&self) -> Result<String, Error> {
        self.validate()?;
        Ok(self.ir_hash_validated())
    }

    fn ir_hash_validated(&self) -> String {
        self.ir_hash_with(&self.camera, &self.instances)
    }

    /// Only for a validated source, validated camera and an ordered subset
    /// of the original instances. Preserve the entire asset registry in the hash.
    pub(crate) fn ir_hash_with(&self, camera: &Camera, instances: &[Instance]) -> String {
        let mut h = Fnv1a64::new();
        h.write_str("scrim-render-ir-v1");
        h.write_u64(self.tick);
        h.write_f64(self.elapsed_s);

        // Camera
        hash_vec3(&mut h, camera.eye);
        hash_vec3(&mut h, camera.target);
        hash_vec3(&mut h, camera.up);
        h.write_f32(camera.fov_y_deg);
        h.write_f32(camera.near);
        h.write_f32(camera.far);

        // Environment
        hash_f32_slice(&mut h, &self.environment.sky_top);
        hash_f32_slice(&mut h, &self.environment.sky_horizon);
        hash_f32_slice(&mut h, &self.environment.ground_color);
        h.write_f32(self.environment.ambient_intensity);
        hash_f32_slice(&mut h, &self.environment.fog_color);
        h.write_f32(self.environment.fog_density);
        if self.environment.transparent_background {
            h.write_str("scrim-render-ir-transparent-bg-v1");
            h.write_bool(true);
        }

        // Sun
        hash_vec3(&mut h, self.sun.direction);
        hash_f32_slice(&mut h, &self.sun.color);
        h.write_f32(self.sun.intensity);
        h.write_u8(u8::from(self.sun.casts_shadow));
        if let Some(bounds) = self.sun.shadow_bounds {
            h.write_str("scrim-render-ir-sun-shadow-bounds-v1");
            hash_vec3(&mut h, bounds.min);
            hash_vec3(&mut h, bounds.max);
        }
        if let Some(bias) = self.sun.shadow_bias {
            h.write_str("scrim-render-ir-sun-shadow-bias-v1");
            match bias {
                DirectionalShadowBias::TexelScaled {
                    normal_texels,
                    depth_texels,
                } => {
                    h.write_u8(0);
                    h.write_f32(normal_texels);
                    h.write_f32(depth_texels);
                }
                DirectionalShadowBias::Fixed {
                    normal_bias,
                    depth_bias,
                } => {
                    h.write_u8(1);
                    h.write_f32(normal_bias);
                    h.write_f32(depth_bias);
                }
            }
        }

        if let Some(cue) = &self.occluded_highlight {
            h.write_str("scrim-render-ir-occluded-highlight-v1");
            h.write_u64(cue.ids.len() as u64);
            for &id in &cue.ids {
                h.write_u64(id);
            }
            hash_f32_slice(&mut h, &cue.color);
            h.write_f32(cue.opacity);
            h.write_f32(cue.depth_threshold);
        }

        // Point lights
        h.write_u64(self.point_lights.len() as u64);
        for pl in &self.point_lights {
            hash_vec3(&mut h, pl.position);
            hash_f32_slice(&mut h, &pl.color);
            h.write_f32(pl.intensity);
            h.write_f32(pl.range);
        }
        if self.point_lights.iter().any(|pl| pl.casts_shadow) {
            h.write_str("scrim-render-ir-point-shadow-v1");
            for pl in &self.point_lights {
                h.write_u8(u8::from(pl.casts_shadow));
            }
        }

        // Custom meshes (BTreeMap iteration order is deterministic)
        h.write_u64(self.custom_meshes.len() as u64);
        for (name, mesh) in &self.custom_meshes {
            h.write_str(name);
            h.write_u64(mesh.vertices.len() as u64);
            for v in &mesh.vertices {
                hash_f32_slice(&mut h, &v.position);
                hash_f32_slice(&mut h, &v.normal);
                hash_f32_slice(&mut h, &v.uv);
            }
            h.write_u64(mesh.indices.len() as u64);
            for &idx in &mesh.indices {
                h.write_u32(idx);
            }
        }

        // Instances
        h.write_u64(instances.len() as u64);
        for inst in instances {
            h.write_u64(inst.id);
            h.write_str(&inst.label);
            match &inst.mesh {
                Primitive::Cube { half_extents } => {
                    h.write_u8(1);
                    hash_vec3(&mut h, *half_extents);
                }
                Primitive::Sphere {
                    radius,
                    segments,
                    rings,
                } => {
                    h.write_u8(2);
                    h.write_f32(*radius);
                    h.write_u32(u32::from(*segments));
                    h.write_u32(u32::from(*rings));
                }
                Primitive::Cylinder {
                    radius,
                    half_height,
                    segments,
                } => {
                    h.write_u8(3);
                    h.write_f32(*radius);
                    h.write_f32(*half_height);
                    h.write_u32(u32::from(*segments));
                }
                Primitive::Capsule {
                    radius,
                    half_height,
                    segments,
                    rings,
                } => {
                    h.write_u8(4);
                    h.write_f32(*radius);
                    h.write_f32(*half_height);
                    h.write_u32(u32::from(*segments));
                    h.write_u32(u32::from(*rings));
                }
                Primitive::Plane {
                    half_extents,
                    subdivisions,
                } => {
                    h.write_u8(5);
                    h.write_f32(half_extents.x);
                    h.write_f32(half_extents.y);
                    h.write_u32(u32::from(*subdivisions));
                }
                Primitive::Custom(name) => {
                    h.write_u8(6);
                    h.write_str(name);
                }
                Primitive::Billboard { half_extents } => {
                    h.write_u8(7);
                    h.write_f32(half_extents.x);
                    h.write_f32(half_extents.y);
                }
            }
            hash_vec3(&mut h, inst.position);
            h.write_f32(inst.rotation.x);
            h.write_f32(inst.rotation.y);
            h.write_f32(inst.rotation.z);
            h.write_f32(inst.rotation.w);
            hash_vec3(&mut h, inst.scale);
            hash_f32_slice(&mut h, &inst.material.albedo);
            h.write_f32(inst.material.metallic);
            h.write_f32(inst.material.roughness);
            hash_f32_slice(&mut h, &inst.material.emissive);
            h.write_f32(inst.material.checker_scale);
            h.write_u8(u8::from(inst.cast_shadow));
        }

        // Leave the entire v1 byte stream intact on frames without texture state.
        if !self.textures.is_empty()
            || instances.iter().any(|i| {
                let m = &i.material;
                m.base_color_texture.is_some()
                    || m.uv_scale != default_uv_scale()
                    || m.uv_offset != [0.; 2]
            })
        {
            h.write_str("scrim-render-ir-tex-ext-v1");
            h.write_u64(self.textures.len() as u64);
            for (&key, t) in &self.textures {
                h.write_u64(key);
                h.write_u32(t.width);
                h.write_u32(t.height);
                for word in t.content_hash {
                    h.write_u64(word);
                }
            }
            for inst in instances {
                let m = &inst.material;
                h.write_bool(m.base_color_texture.is_some());
                if let Some(key) = m.base_color_texture {
                    h.write_u64(key);
                }
                hash_f32_slice(&mut h, &m.uv_scale);
                hash_f32_slice(&mut h, &m.uv_offset);
            }
        }

        // Leave both v1 and tex-ext-v1 byte streams intact when no v2 PBR channel
        // or Linear texture is present.
        if self
            .textures
            .values()
            .any(|t| t.color_space != TextureColorSpace::Srgb)
            || instances.iter().any(|i| {
                let m = &i.material;
                m.normal_texture.is_some()
                    || m.normal_scale != default_normal_scale()
                    || m.metallic_roughness_texture.is_some()
                    || m.emissive_texture.is_some()
                    || m.alpha_cutoff.is_some()
            })
        {
            h.write_str("scrim-render-ir-pbr-ext-v2");
            h.write_u64(self.textures.len() as u64);
            for (&key, t) in &self.textures {
                h.write_u64(key);
                h.write_u8(match t.color_space {
                    TextureColorSpace::Srgb => 0,
                    TextureColorSpace::Linear => 1,
                });
            }
            for inst in instances {
                let m = &inst.material;
                h.write_bool(m.normal_texture.is_some());
                if let Some(key) = m.normal_texture {
                    h.write_u64(key);
                }
                h.write_f32(m.normal_scale);
                h.write_bool(m.metallic_roughness_texture.is_some());
                if let Some(key) = m.metallic_roughness_texture {
                    h.write_u64(key);
                }
                h.write_bool(m.emissive_texture.is_some());
                if let Some(key) = m.emissive_texture {
                    h.write_u64(key);
                }
                h.write_bool(m.alpha_cutoff.is_some());
                if let Some(cutoff) = m.alpha_cutoff {
                    h.write_f32(cutoff);
                }
            }
        }

        // Leave all v1 / tex-ext-v1 / pbr-ext-v2 byte streams intact when PR #47 post_fx is default.
        if !self.post_fx.is_v2_default() {
            let p = &self.post_fx;
            h.write_str("scrim-render-ir-postfx-v2");
            h.write_bool(p.hdr_pipeline);
            h.write_u8(match p.tonemap {
                TonemapMode::Aces => 0,
                TonemapMode::Reinhard => 1,
                TonemapMode::AgX => 2,
            });
            h.write_f32(p.exposure);
            h.write_bool(p.depth_fog);
            h.write_bool(p.bloom.enabled);
            h.write_f32(p.bloom.threshold);
            h.write_f32(p.bloom.soft_knee);
            h.write_f32(p.bloom.intensity);
            h.write_u8(p.bloom.mip_levels);
            h.write_bool(p.outline.enabled);
            hash_f32_slice(&mut h, &p.outline.color);
            h.write_f32(p.outline.strength);
            h.write_f32(p.outline.depth_threshold);
        }

        // Gated PR 4a surface extension block (preserves all v1/tex/pbr/postfx-v2 digests).
        if instances.iter().any(|i| i.material.has_surface_ext()) {
            h.write_str("scrim-render-ir-surface-ext-v1");
            for inst in instances {
                let m = &inst.material;
                h.write_f32(m.sss_strength);
                h.write_f32(m.sss_curvature);
                hash_f32_slice(&mut h, &m.fuzz_color);
                h.write_f32(m.fuzz_strength);
                h.write_bool(m.micro_detail_texture.is_some());
                if let Some(key) = m.micro_detail_texture {
                    h.write_u64(key);
                }
                h.write_f32(m.micro_detail_scale);
                h.write_f32(m.micro_detail_strength);
            }
        }

        // Gated PR 4a post-FX quality extension block (preserves all PR #47 digests).
        if !self.post_fx.is_quality_default() {
            let p = &self.post_fx;
            h.write_str("scrim-render-ir-postfx-quality-v1");
            h.write_bool(p.contact_ao.enabled);
            h.write_f32(p.contact_ao.radius_px);
            h.write_f32(p.contact_ao.world_radius);
            h.write_f32(p.contact_ao.bias);
            h.write_f32(p.contact_ao.strength);
            h.write_bool(p.ssgi.enabled);
            h.write_f32(p.ssgi.radius_px);
            h.write_f32(p.ssgi.intensity);
            h.write_f32(p.ssgi.depth_falloff);
            h.write_bool(p.dof.enabled);
            h.write_f32(p.dof.focus_dist);
            h.write_f32(p.dof.focus_range);
            h.write_f32(p.dof.max_blur_px);
            h.write_bool(p.spatial_aa.enabled);
            h.write_f32(p.spatial_aa.strength);
            h.write_f32(p.spatial_aa.edge_threshold);
            hash_f32_slice(&mut h, &p.tint_key);
            h.write_bool(p.dither);
        }

        // Gated PR 3 skinning extension block (preserves all 22 prior golden digests).
        if !self.skin_palettes.is_empty()
            || !self.skin_influences.is_empty()
            || instances.iter().any(|i| i.skin_palette.is_some())
        {
            h.write_str("scrim-render-ir-skin-ext-v1");
            h.write_u64(self.skin_palettes.len() as u64);
            for (&key, pal) in &self.skin_palettes {
                h.write_u64(key);
                h.write_u64(pal.bone_count() as u64);
                for word in pal.content_hash() {
                    h.write_u64(word);
                }
            }
            h.write_u64(self.skin_influences.len() as u64);
            for (name, inf) in &self.skin_influences {
                h.write_str(name);
                h.write_u64(inf.len() as u64);
                for word in inf.content_hash() {
                    h.write_u64(word);
                }
            }
            for inst in instances {
                h.write_bool(inst.skin_palette.is_some());
                if let Some(key) = inst.skin_palette {
                    h.write_u64(key);
                }
            }
        }

        // Gated M8.3b-A Layer 4 contact shading block (preserves all 26 prior golden digests).
        if instances.iter().any(|i| i.material.has_contact_shading()) {
            h.write_str("scrim-render-ir-contact-shading-v1");
            for inst in instances {
                let cs = &inst.material.contact_shading;
                h.write_f32(cs.blanch_intensity);
                h.write_f32(cs.shear_norm);
                h.write_f32(cs.crease_darkening);
                h.write_f32(cs.motion_fold_slope);
                h.write_f32(cs.contact_ao_weight);
                h.write_f32(cs.tension_norm);
                h.write_f32(cs.subcutaneous_contrast);
                h.write_f32(cs.fold_frequency);
            }
        }

        // Gated Issue #66 horizontal planar reflection block (preserves all 29 prior golden digests).
        if self.planar_reflection.is_some()
            || instances
                .iter()
                .any(|i| i.material.reflection_strength != 0.0)
        {
            h.write_str("scrim-render-ir-planar-reflection-v1");
            h.write_bool(self.planar_reflection.is_some());
            if let Some(refl) = self.planar_reflection {
                h.write_f32(refl.plane_y);
                h.write_f32(refl.resolution_scale);
                h.write_f32(refl.clip_bias);
                h.write_f32(refl.distortion_scale);
            }
            for inst in instances {
                h.write_f32(inst.material.reflection_strength);
            }
        }
        if let Some(refl) = self.planar_reflection
            && refl.filter_mips > 0
        {
            h.write_str("scrim-render-ir-planar-reflection-filter-v1");
            h.write_u32(refl.filter_mips);
        }

        // Gated Issue #67 HDR local fog volumes + sun shafts block (preserves all 29 prior golden digests).
        if !self.local_fog_volumes.is_empty() || !self.post_fx.is_atmosphere_default() {
            h.write_str("scrim-render-ir-atmosphere-v1");
            h.write_bool(self.post_fx.fog_max_distance.is_some());
            if let Some(d) = self.post_fx.fog_max_distance {
                h.write_f32(d);
            }
            let ss = &self.post_fx.sun_shafts;
            h.write_bool(ss.enabled);
            h.write_f32(ss.intensity);
            h.write_f32(ss.density);
            h.write_f32(ss.anisotropy);
            h.write_f32(ss.max_distance);
            h.write_u32(ss.steps);
            h.write_u64(self.local_fog_volumes.len() as u64);
            for vol in &self.local_fog_volumes {
                hash_vec3(&mut h, vol.center);
                hash_vec3(&mut h, vol.radii);
                hash_f32_slice(&mut h, &vol.color);
                h.write_f32(vol.density);
                h.write_f32(vol.falloff);
            }
        }

        // Gated Issue #112 bloom spread block (preserves all 29 prior golden digests when spread == 1.0).
        if !is_default_bloom_spread(&self.post_fx.bloom.spread) {
            h.write_str("scrim-render-ir-bloom-spread-v1");
            h.write_f32(self.post_fx.bloom.spread);
        }

        // Gated Issue #114 rectangular LTC area lights block (preserves all 29 prior golden digests when empty).
        if !self.area_lights.is_empty() {
            h.write_str("scrim-render-ir-area-lights-v1");
            h.write_u64(self.area_lights.len() as u64);
            for al in &self.area_lights {
                hash_vec3(&mut h, al.position);
                h.write_f32(al.rotation.x);
                h.write_f32(al.rotation.y);
                h.write_f32(al.rotation.z);
                h.write_f32(al.rotation.w);
                hash_f32_slice(&mut h, &al.half_extents);
                hash_f32_slice(&mut h, &al.color);
                h.write_f32(al.intensity);
                h.write_bool(al.two_sided);
            }
        }

        // Gated Issue #121 bounded SurfaceShader block (preserves all 30 prior golden digests when unused).
        if !self.surface_shaders.is_empty()
            || instances
                .iter()
                .any(|i| i.material.has_surface_shader_state())
        {
            h.write_str("scrim-render-ir-surface-shader-v1");
            h.write_u64(self.surface_shaders.len() as u64);
            for (&key, shader) in &self.surface_shaders {
                h.write_u64(key);
                h.write_u64(shader.byte_size() as u64);
                for word in shader.content_hash() {
                    h.write_u64(word);
                }
            }
            for inst in instances {
                let m = &inst.material;
                h.write_bool(m.surface_shader.is_some());
                if let Some(key) = m.surface_shader {
                    h.write_u64(key);
                }
                for row in &m.surface_params {
                    hash_f32_slice(&mut h, row);
                }
            }
        }

        // Gated Issue #142 PreparedMesh block (O(1) per mesh; preserves all 30 prior golden digests when empty).
        if !self.prepared_meshes.is_empty() {
            h.write_str("scrim-render-ir-prepared-meshes-v1");
            h.write_u64(self.prepared_meshes.len() as u64);
            for (name, pm) in &self.prepared_meshes {
                h.write_str(name);
                h.write_u64(pm.vertex_count() as u64);
                h.write_u64(pm.index_count() as u64);
                for word in pm.ir_content_hash() {
                    h.write_u64(word);
                }
            }
        }

        // Gated Issue #149 static diffuse lightmap block (preserves all 30 prior golden digests when unused).
        if !self.lightmap_uvs.is_empty()
            || instances.iter().any(|i| i.material.has_lightmap_config())
        {
            h.write_str("scrim-render-ir-lightmap-v1");
            h.write_u64(self.lightmap_uvs.len() as u64);
            for (name, lm) in &self.lightmap_uvs {
                h.write_str(name);
                h.write_u64(lm.len() as u64);
                for word in lm.content_hash() {
                    h.write_u64(word);
                }
            }
            for inst in instances {
                let m = &inst.material;
                h.write_bool(m.lightmap_texture.is_some());
                if let Some(key) = m.lightmap_texture {
                    h.write_u64(key);
                }
                hash_f32_slice(&mut h, &m.lightmap_uv_scale);
                hash_f32_slice(&mut h, &m.lightmap_uv_offset);
                h.write_f32(m.lightmap_intensity);
            }
        }

        // Gated Issue #165 per-instance L1 diffuse irradiance block (preserves all 30 prior golden digests when unused).
        if instances.iter().any(|i| i.diffuse_irradiance.is_some()) {
            h.write_str("scrim-render-ir-instance-diffuse-l1-v1");
            for inst in instances {
                h.write_bool(inst.diffuse_irradiance.is_some());
                if let Some(irr) = inst.diffuse_irradiance {
                    hash_f32_slice(&mut h, &irr.r);
                    hash_f32_slice(&mut h, &irr.g);
                    hash_f32_slice(&mut h, &irr.b);
                }
            }
        }
        format!("{:016x}", h.finish())
    }

    /// Emits a structured JSON inspection snapshot (camera, lights, `ir_hash`,
    /// scene bounds, and per-instance projected screen-space bounding boxes) for
    /// coding agents to verify visual framing and spatial placement numerically.
    pub fn to_inspect_json(&self, width: u32, height: u32) -> Result<Value, Error> {
        PreparedFrame::prepare(self)?.to_inspect_json(width, height)
    }

    pub(crate) fn inspect_projected(
        &self,
        width: u32,
        height: u32,
        ir_hash: &str,
        projected: &[ProjectedInstance],
    ) -> Value {
        let scene_aabb = if let Some(first) = projected.first() {
            let mut b = first.world_aabb;
            for p in &projected[1..] {
                b = b.union(p.world_aabb);
            }
            b
        } else {
            Aabb {
                min: Vec3::splat(-5.0),
                max: Vec3::splat(5.0),
            }
        };
        let visible_count = projected.iter().filter(|p| p.on_screen).count();
        let instances_json: Vec<Value> = projected
            .iter()
            .zip(&self.instances)
            .map(|(p, inst)| {
                let mut m = serde_json::Map::new();
                m.insert("id".into(), json!(p.id));
                m.insert("skin_palette".into(), json!(inst.skin_palette));
                if let Some(irr) = inst.diffuse_irradiance {
                    m.insert("diffuse_irradiance".into(), json!(irr));
                }
                m.insert(
                    "base_color_texture".into(),
                    json!(inst.material.base_color_texture),
                );
                m.insert("normal_texture".into(), json!(inst.material.normal_texture));
                m.insert("normal_scale".into(), json!(inst.material.normal_scale));
                m.insert(
                    "metallic_roughness_texture".into(),
                    json!(inst.material.metallic_roughness_texture),
                );
                m.insert(
                    "emissive_texture".into(),
                    json!(inst.material.emissive_texture),
                );
                m.insert(
                    "micro_detail_texture".into(),
                    json!(inst.material.micro_detail_texture),
                );
                m.insert(
                    "micro_detail_scale".into(),
                    json!(inst.material.micro_detail_scale),
                );
                m.insert(
                    "micro_detail_strength".into(),
                    json!(inst.material.micro_detail_strength),
                );
                m.insert(
                    "lightmap_texture".into(),
                    json!(inst.material.lightmap_texture),
                );
                m.insert(
                    "lightmap_uv_scale".into(),
                    json!(inst.material.lightmap_uv_scale),
                );
                m.insert(
                    "lightmap_uv_offset".into(),
                    json!(inst.material.lightmap_uv_offset),
                );
                m.insert(
                    "lightmap_intensity".into(),
                    json!(inst.material.lightmap_intensity),
                );
                m.insert("sss_strength".into(), json!(inst.material.sss_strength));
                m.insert("sss_curvature".into(), json!(inst.material.sss_curvature));
                m.insert("fuzz_color".into(), json!(inst.material.fuzz_color));
                m.insert("fuzz_strength".into(), json!(inst.material.fuzz_strength));
                m.insert(
                    "contact_shading".into(),
                    json!(inst.material.contact_shading),
                );
                m.insert(
                    "reflection_strength".into(),
                    json!(inst.material.reflection_strength),
                );
                m.insert("alpha_cutoff".into(), json!(inst.material.alpha_cutoff));
                m.insert("uv_scale".into(), json!(inst.material.uv_scale));
                m.insert("uv_offset".into(), json!(inst.material.uv_offset));
                m.insert("label".into(), json!(p.label));
                m.insert("on_screen".into(), json!(p.on_screen));
                m.insert("clipped".into(), json!(p.clipped));
                m.insert("depth_min".into(), json!(p.depth_min));
                m.insert("depth_max".into(), json!(p.depth_max));
                m.insert("screen_bbox".into(), json!(p.screen_bbox));
                m.insert("coverage_pct".into(), json!(p.coverage_pct));
                m.insert(
                    "world_aabb".into(),
                    json!({
                        "min": p.world_aabb.min.to_array(),
                        "max": p.world_aabb.max.to_array(),
                    }),
                );
                Value::Object(m)
            })
            .collect();
        let skin_palettes_json: Vec<Value> = self
            .skin_palettes
            .iter()
            .map(|(key, pal)| {
                json!({
                    "key": key,
                    "bone_count": pal.bone_count(),
                    "content_hash": format!("{:016x}{:016x}", pal.content_hash()[0], pal.content_hash()[1]),
                })
            })
            .collect();
        let mut report = json!({
            "tick": self.tick,
            "elapsed_s": self.elapsed_s,
            "viewport": [width, height],
            "ir_hash": ir_hash,
            "camera": {
                "eye": self.camera.eye.to_array(),
                "target": self.camera.target.to_array(),
                "up": self.camera.up.to_array(),
                "fov_y_deg": self.camera.fov_y_deg,
                "near": self.camera.near,
                "far": self.camera.far,
            },
            "environment": {
                "sky_top": self.environment.sky_top,
                "sky_horizon": self.environment.sky_horizon,
                "ground_color": self.environment.ground_color,
                "ambient_intensity": self.environment.ambient_intensity,
                "fog_color": self.environment.fog_color,
                "fog_density": self.environment.fog_density,
                "transparent_background": self.environment.transparent_background,
            },
            "sun": {
                "direction": self.sun.direction.to_array(),
                "color": self.sun.color,
                "intensity": self.sun.intensity,
                "casts_shadow": self.sun.casts_shadow,
                "shadow_bounds": self.sun.shadow_bounds,
                "shadow_bias": self.sun.shadow_bias,
            },
            "post_fx": self.post_fx,
            "planar_reflection": self.planar_reflection,
            "local_fog_volumes": self.local_fog_volumes,
            "area_light_count": self.area_lights.len(),
            "area_lights": self.area_lights,
            "point_light_count": self.point_lights.len(),
            "custom_mesh_count": self.custom_meshes.len() + self.prepared_meshes.len(),
            "skin_palette_count": self.skin_palettes.len(),
            "skin_palettes": skin_palettes_json,
            "skin_influence_count": self.skin_influences.len(),
            "lightmap_uv_count": self.lightmap_uvs.len(),
            "texture_count": self.textures.len(),
            "textures": self.textures.iter().map(|(key, tex)| json!({
                "key": key,
                "width": tex.width,
                "height": tex.height,
                "byte_size": tex.byte_size(),
                "color_space": tex.color_space,
                "has_alpha": tex.has_alpha,
                "content_hash": format!("{:016x}{:016x}", tex.content_hash[0], tex.content_hash[1]),
            })).collect::<Vec<_>>(),
            "instance_count": self.instances.len(),
            "visible_instance_count": visible_count,
            "scene_aabb": {
                "min": scene_aabb.min.to_array(),
                "max": scene_aabb.max.to_array(),
            },
            "instances": instances_json,
        });
        if let Some(cue) = &self.occluded_highlight {
            report["occluded_highlight"] = json!(cue);
        }
        report
    }
}

#[cfg(feature = "gpu")]
#[inline]
fn f32_bits(v: f32) -> u32 {
    if v == 0.0 {
        0.0_f32.to_bits()
    } else {
        v.to_bits()
    }
}

#[inline]
fn vec3_finite(v: Vec3) -> bool {
    v.x.is_finite() && v.y.is_finite() && v.z.is_finite()
}

#[inline]
fn vec4_finite(v: Vec4) -> bool {
    v.x.is_finite() && v.y.is_finite() && v.z.is_finite() && v.w.is_finite()
}

#[inline]
fn quat_finite(q: Quat) -> bool {
    q.x.is_finite() && q.y.is_finite() && q.z.is_finite() && q.w.is_finite()
}

#[inline]
fn mat4_finite(m: Mat4) -> bool {
    m.to_cols_array().iter().all(|v| v.is_finite())
}

#[inline]
fn aabb_finite(b: Aabb) -> bool {
    vec3_finite(b.min) && vec3_finite(b.max)
}

fn validate_rgb(ctx: &str, rgb: [f32; 3]) -> Result<(), Error> {
    for (c, &v) in rgb.iter().enumerate() {
        if !v.is_finite() || v < 0.0 {
            return Err(render_err(format!(
                "{ctx}[{c}] = {v} must be finite and >= 0.0"
            )));
        }
    }
    Ok(())
}

#[inline]
fn hash_vec3(h: &mut Fnv1a64, v: Vec3) {
    h.write_f32(v.x);
    h.write_f32(v.y);
    h.write_f32(v.z);
}

#[inline]
fn hash_f32_slice(h: &mut Fnv1a64, vals: &[f32]) {
    for &v in vals {
        h.write_f32(v);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fixed_sun_bounds_are_optional_inspectable_and_hashed() {
        let mut f = Frame::default();
        let automatic = f.ir_hash().unwrap();
        let legacy = serde_json::to_value(&f).unwrap();
        assert!(legacy["sun"].get("shadow_bounds").is_none());
        let old: Frame = serde_json::from_value(legacy).unwrap();
        assert_eq!(old.sun.shadow_bounds, None);
        assert_eq!(old.ir_hash().unwrap(), automatic);
        let bounds = Aabb {
            min: Vec3::new(-5.0, -1.0, -5.0),
            max: Vec3::new(11.0, 4.0, 5.0),
        };
        f.sun = f.sun.with_shadow_bounds(bounds);
        let fixed = f.ir_hash().unwrap();
        assert_ne!(fixed, automatic);
        let mut signed = f.clone();
        signed.sun.shadow_bounds.as_mut().unwrap().min.y = -0.;
        let neg = PreparedFrame::prepare(&signed).unwrap().ir_hash();
        signed.sun.shadow_bounds.as_mut().unwrap().min.y = 0.;
        assert_eq!(neg, signed.ir_hash().unwrap());
        let json = f.to_inspect_json(320, 200).unwrap();
        assert_eq!(
            json["sun"]["shadow_bounds"],
            serde_json::to_value(bounds).unwrap()
        );
        let stored: Frame = serde_json::from_slice(&serde_json::to_vec(&f).unwrap()).unwrap();
        assert_eq!(stored.sun.shadow_bounds, Some(bounds));
        assert_eq!(stored.ir_hash().unwrap(), fixed);
        for axis in 0..3 {
            for min in [false, true] {
                let mut moved = bounds;
                if min {
                    moved.min[axis] -= 0.25;
                } else {
                    moved.max[axis] += 0.25;
                }
                f.sun.shadow_bounds = Some(moved);
                assert_ne!(f.ir_hash().unwrap(), fixed);
            }
        }
        f.sun.shadow_bounds = None;
        assert_eq!(f.ir_hash().unwrap(), automatic);
    }

    #[test]
    fn invalid_fixed_sun_bounds_fail_in_ir_even_if_shadows_are_off() {
        let mut f = Frame::default();
        f.sun.casts_shadow = false;
        for axis in 0..3 {
            for (lo, hi) in [
                (f32::NAN, 1.0),
                (0.0, f32::NAN),
                (f32::NEG_INFINITY, 1.0),
                (0.0, f32::INFINITY),
                (1.0, 0.0),
                (-0.0, 0.0),
                (f32::MAX * 0.75, f32::MAX),
                (-f32::MAX, f32::MAX),
                (-1.0e20, 1.0e20),
            ] {
                let mut bounds = Aabb {
                    min: Vec3::ZERO,
                    max: Vec3::ONE,
                };
                bounds.min[axis] = lo;
                bounds.max[axis] = hi;
                f.sun.shadow_bounds = Some(bounds);
                let error = f.validate().unwrap_err();
                assert_eq!(error.code, "E-RENDER");
                assert!(error.message.contains("sun.shadow_bounds"));
                assert!(f.ir_hash().is_err());
            }
        }
    }

    #[test]
    fn sun_shadow_bias_hash_serde_and_validation_rules() {
        let mut f = Frame::default();
        let baseline = f.ir_hash().unwrap();
        let baseline_json = serde_json::to_string(&f).unwrap();
        assert!(
            !baseline_json.contains("shadow_bias"),
            "default frame JSON must omit shadow_bias"
        );

        let texel = DirectionalShadowBias::texel_default();
        f.sun = f.sun.with_shadow_bias(texel);
        let h_texel = f.ir_hash().unwrap();
        assert_ne!(h_texel, baseline);

        // Round-trip JSON + inspect JSON exposure.
        let decoded: Frame = serde_json::from_slice(&serde_json::to_vec(&f).unwrap()).unwrap();
        assert_eq!(decoded.sun.shadow_bias, Some(texel));
        assert_eq!(decoded.ir_hash().unwrap(), h_texel);
        let inspect = f.to_inspect_json(320, 200).unwrap();
        assert_eq!(
            inspect["sun"]["shadow_bias"],
            serde_json::to_value(texel).unwrap()
        );

        // Fixed mode hashes distinctly from TexelScaled even for identical floats, and -0.0 canonicalizes.
        let mut a = Frame::default();
        a.sun.shadow_bias = Some(DirectionalShadowBias::texel_scaled(-0.0, 0.0));
        let mut b = Frame::default();
        b.sun.shadow_bias = Some(DirectionalShadowBias::texel_scaled(0.0, -0.0));
        assert_eq!(a.ir_hash().unwrap(), b.ir_hash().unwrap());
        let mut c = Frame::default();
        c.sun.shadow_bias = Some(DirectionalShadowBias::fixed(0.0, 0.0));
        assert_ne!(a.ir_hash().unwrap(), c.ir_hash().unwrap());

        // Resetting back to None restores exact baseline hash.
        f.sun.shadow_bias = None;
        assert_eq!(f.ir_hash().unwrap(), baseline);

        // Reject invalid bias parameters even when casts_shadow == false.
        let invalid_cases = [
            DirectionalShadowBias::texel_scaled(-0.1, 1.0),
            DirectionalShadowBias::texel_scaled(16.1, 1.0),
            DirectionalShadowBias::texel_scaled(f32::NAN, 1.0),
            DirectionalShadowBias::texel_scaled(1.0, -0.01),
            DirectionalShadowBias::texel_scaled(1.0, 16.5),
            DirectionalShadowBias::texel_scaled(1.0, f32::INFINITY),
            DirectionalShadowBias::fixed(-0.001, 0.001),
            DirectionalShadowBias::fixed(10.5, 0.001),
            DirectionalShadowBias::fixed(f32::NAN, 0.001),
            DirectionalShadowBias::fixed(0.01, -0.0001),
            DirectionalShadowBias::fixed(0.01, 0.11),
            DirectionalShadowBias::fixed(0.01, f32::INFINITY),
        ];
        let mut bad = Frame::default();
        bad.sun.casts_shadow = false;
        for (idx, bias) in invalid_cases.into_iter().enumerate() {
            bad.sun.shadow_bias = Some(bias);
            let err = bad
                .validate()
                .expect_err(&format!("invalid shadow_bias case {idx} must fail"));
            assert_eq!(err.code, "E-RENDER");
            assert!(err.message.contains("sun.shadow_bias"), "{err}");
            assert!(bad.ir_hash().is_err());
        }
    }

    #[test]
    fn prepared_bounds_handle_unused_meshes_and_world_overflow() {
        let mut frame = Frame::default();
        frame
            .custom_meshes
            .insert("box".into(), crate::mesh::build_cube(Vec3::splat(2.)));
        let empty = PreparedFrame::prepare(&frame).unwrap();
        assert!(empty.custom_bounds.is_empty());
        assert_eq!(empty.scene_aabb().unwrap(), frame.scene_aabb().unwrap());
        assert_eq!(
            empty.to_inspect_json(100, 100).unwrap()["ir_hash"],
            empty.ir_hash()
        );
        let mut inst = Instance::new(
            1,
            "wide",
            Primitive::Custom("box".into()),
            Vec3::ZERO,
            Material::default(),
        );
        inst.scale.x = f32::MAX;
        frame.instances.push(inst);
        let wide = PreparedFrame::prepare(&frame).unwrap();
        assert_eq!(wide.custom_bounds.len(), 1);
        assert!(wide.scene_aabb().is_err());
        let overflow = frame
            .instance_world_aabb(&frame.instances[0])
            .unwrap_err()
            .message;
        assert!(overflow.contains("world_aabb overflowed"));
        assert_eq!(
            wide.project_instances(100, 100).unwrap_err().message,
            overflow
        );
        assert_eq!(
            wide.to_inspect_json(100, 100).unwrap_err().message,
            overflow
        );
        assert!(frame.scene_aabb().is_err());
        // The geometry-only query keeps its original validation surface.
        frame.instances[0].scale = Vec3::ONE;
        frame.camera.eye = frame.camera.target;
        assert!(PreparedFrame::prepare(&frame).is_err());
        assert!(frame.scene_aabb().is_ok());
    }

    #[test]
    fn srgb_to_linear_handles_boundaries_neg_zero_and_invalid_inputs() {
        assert_eq!(srgb_to_linear_channel(0.0).to_bits(), 0.0_f32.to_bits());
        assert_eq!(srgb_to_linear_channel(-0.0).to_bits(), 0.0_f32.to_bits());
        assert_eq!(srgb_to_linear_channel(1.0), 1.0);

        // IEC 61966-2-1 linear/power piecewise continuity around 0.04045.
        let lo = srgb_to_linear_channel(0.04045);
        let hi = srgb_to_linear_channel(0.04046);
        assert!((lo - (0.04045 / 12.92)).abs() < 1e-7);
        assert!(hi > lo && (hi - lo) < 1e-4, "lo={lo} hi={hi}");

        // Invalid values pass through unchanged so Material::validate rejects them.
        assert_eq!(srgb_to_linear_channel(-0.01), -0.01);
        assert_eq!(srgb_to_linear_channel(1.01), 1.01);
        assert!(srgb_to_linear_channel(f32::NAN).is_nan());
        assert!(srgb_to_linear_channel(f32::from_bits(0x7f80_0001)).is_nan());
        assert_eq!(srgb_to_linear_channel(f32::INFINITY), f32::INFINITY);
        assert_eq!(srgb_to_linear_channel(f32::NEG_INFINITY), f32::NEG_INFINITY);

        // Bit-exact repeatability.
        assert_eq!(
            Material::matte_srgb(0.92, 0.34, 0.14, 0.38),
            Material::matte_srgb(0.92, 0.34, 0.14, 0.38)
        );
        assert_eq!(
            Material::metal_srgb(0.80, 0.85, 0.92, 0.22),
            Material::metal_srgb(0.80, 0.85, 0.92, 0.22)
        );
    }

    #[test]
    fn transparent_background_ir_serde_hash_inspect_and_hdr_rejection() {
        let default_env = Environment::default();
        assert!(!default_env.transparent_background);
        let json_default = serde_json::to_value(&default_env).unwrap();
        assert!(json_default.get("transparent_background").is_none());

        let legacy: Environment = serde_json::from_str(
            r#"{"sky_top":[0.1,0.2,0.3],"sky_horizon":[0.4,0.5,0.6],"ground_color":[0.1,0.1,0.1],"ambient_intensity":0.3,"fog_color":[0.2,0.2,0.2],"fog_density":0.01}"#,
        )
        .unwrap();
        assert!(!legacy.transparent_background);

        let f_opaque = Frame::default();
        let mut f_trans = Frame::default();
        f_trans.environment = f_trans.environment.with_transparent_background(true);
        assert_ne!(f_opaque.ir_hash().unwrap(), f_trans.ir_hash().unwrap());
        assert_eq!(
            f_opaque.to_inspect_json(64, 64).unwrap()["environment"]["transparent_background"],
            false
        );
        assert_eq!(
            f_trans.to_inspect_json(64, 64).unwrap()["environment"]["transparent_background"],
            true
        );

        let mut f_invalid = f_trans;
        f_invalid.post_fx.hdr_pipeline = true;
        let err = f_invalid.validate().unwrap_err();
        assert_eq!(err.code, "E-RENDER");
        assert!(err.message.contains("transparent_background"));
        assert_eq!(f_invalid.ir_hash().unwrap_err().code, "E-RENDER");
    }
}

#[cfg(test)]
mod highlight_ir_tests {
    use super::*;

    fn cue() -> OccludedHighlightConfig {
        OccludedHighlightConfig {
            ids: vec![4, 5],
            color: [0.1, 0.4, 0.9],
            opacity: 0.6,
            depth_threshold: 0.01,
        }
    }

    #[test]
    fn highlight_is_opt_in_inspectable_and_hashed_only_when_present() {
        let mut frame = Frame::default();
        let original = frame.ir_hash().unwrap();
        assert!(
            frame
                .to_inspect_json(90, 75)
                .unwrap()
                .get("occluded_highlight")
                .is_none()
        );
        let json = serde_json::to_value(&frame).unwrap();
        assert!(json.get("occluded_highlight").is_none());
        let old: Frame = serde_json::from_value(json).unwrap();
        assert_eq!(old.occluded_highlight, None);
        assert_eq!(old.ir_hash().unwrap(), original);
        frame.occluded_highlight = Some(cue());
        let hash = frame.ir_hash().unwrap();
        assert_ne!(hash, original);
        let copy: Frame = serde_json::from_slice(&serde_json::to_vec(&frame).unwrap()).unwrap();
        assert_eq!(copy, frame);
        assert_eq!(
            copy.to_inspect_json(90, 75).unwrap()["occluded_highlight"],
            serde_json::to_value(cue()).unwrap()
        );
        for c in [
            OccludedHighlightConfig {
                ids: vec![5],
                ..cue()
            },
            OccludedHighlightConfig {
                color: [0.1, 0.5, 0.9],
                ..cue()
            },
            OccludedHighlightConfig {
                opacity: 0.7,
                ..cue()
            },
            OccludedHighlightConfig {
                depth_threshold: 0.0,
                ..cue()
            },
        ] {
            frame.occluded_highlight = Some(c);
            assert_ne!(frame.ir_hash().unwrap(), hash);
        }
        let zero = frame.ir_hash().unwrap();
        frame.occluded_highlight.as_mut().unwrap().depth_threshold = -0.;
        assert_eq!(frame.ir_hash().unwrap(), zero);
        frame.occluded_highlight = None;
        assert_eq!(frame.ir_hash().unwrap(), original);
    }

    #[test]
    fn highlight_rejects_invalid_values_even_on_an_empty_frame() {
        let mut f = Frame {
            occluded_highlight: Some(OccludedHighlightConfig {
                ids: (0..64).collect(),
                ..cue()
            }),
            ..Frame::default()
        };
        f.validate().unwrap();
        for ids in [vec![], vec![2, 1, 2], (0..65).collect()] {
            f.occluded_highlight = Some(OccludedHighlightConfig { ids, ..cue() });
            assert_eq!(PreparedFrame::prepare(&f).err().unwrap().code, "E-RENDER");
        }
        assert!(serde_json::from_slice::<Frame>(&serde_json::to_vec(&f).unwrap()).is_err());
        for n in [-0.01, f32::INFINITY, f32::NEG_INFINITY, f32::NAN, 1.01] {
            for c in [
                OccludedHighlightConfig {
                    color: [1., n, 0.],
                    ..cue()
                },
                OccludedHighlightConfig {
                    opacity: n,
                    ..cue()
                },
            ] {
                f.occluded_highlight = Some(c);
                assert_eq!(f.validate().unwrap_err().code, "E-RENDER");
            }
            f.occluded_highlight = Some(OccludedHighlightConfig {
                depth_threshold: n,
                ..cue()
            });
            assert_eq!(f.ir_hash().is_ok(), n.is_finite() && n >= 0.);
        }
    }

    #[test]
    fn prepared_mesh_and_prepared_frame_hash_caching_contract() {
        use crate::mesh::build_cube;

        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<PreparedFrame<'_>>();
        assert_send_sync::<PreparedMesh>();

        // 1. PreparedMesh::new rejects invalid meshes with E-RENDER.
        let empty = MeshData {
            vertices: vec![],
            indices: vec![],
        };
        assert_eq!(PreparedMesh::new(empty).unwrap_err().code, "E-RENDER");

        let mut bad_idx = build_cube(Vec3::splat(0.5));
        bad_idx.indices[0] = 9999;
        assert_eq!(PreparedMesh::new(bad_idx).unwrap_err().code, "E-RENDER");

        let mut zero_norm = build_cube(Vec3::splat(0.5));
        zero_norm.vertices[0].normal = [0.0, 0.0, 0.0];
        assert_eq!(PreparedMesh::new(zero_norm).unwrap_err().code, "E-RENDER");

        // 2. Accessors, PartialEq (-0.0 vs +0.0), content_hash vs ir_content_hash, and Arc sharing.
        let cube = build_cube(Vec3::splat(0.5));
        let pm1 = PreparedMesh::new(cube.clone()).unwrap();
        let pm2 = PreparedMesh::new(cube.clone()).unwrap();
        assert_eq!(pm1, pm1.clone());
        assert_eq!(pm1, pm2);
        assert_eq!(pm1.vertex_count(), cube.vertices.len());
        assert_eq!(pm1.index_count(), cube.indices.len());
        assert_eq!(pm1.byte_size(), cube.raw_byte_size());
        assert_eq!(pm1.local_aabb(), cube.local_aabb().unwrap());
        assert_eq!(pm1.content_hash(), cube.content_hash());

        let mut neg_zero_cube = cube.clone();
        neg_zero_cube.vertices[0].position[0] = -0.0;
        let mut pos_zero_cube = cube.clone();
        pos_zero_cube.vertices[0].position[0] = 0.0;
        let pm_neg = PreparedMesh::new(neg_zero_cube).unwrap();
        let pm_pos = PreparedMesh::new(pos_zero_cube).unwrap();
        // PartialEq and ir_content_hash follow canonical IEEE-754 equality (-0.0 == +0.0),
        // while raw GPU content_hash distinguishes exact vertex bytes.
        assert_eq!(pm_neg, pm_pos);
        assert_eq!(pm_neg.ir_content_hash(), pm_pos.ir_content_hash());
        assert_ne!(pm_neg.content_hash(), pm_pos.content_hash());

        // 3. Serde round-trip omits hashes/bounds, rejects forged fields and invalid meshes.
        let pm_json = serde_json::to_string(&pm1).unwrap();
        assert!(!pm_json.contains("content_hash"));
        assert!(!pm_json.contains("local_aabb"));
        let pm_rt: PreparedMesh = serde_json::from_str(&pm_json).unwrap();
        assert_eq!(pm_rt, pm1);
        assert_eq!(pm_rt.content_hash(), pm1.content_hash());

        let forged = format!(r#"{{"content_hash":[0,0],{}"#, &pm_json[1..]);
        assert!(serde_json::from_str::<PreparedMesh>(&forged).is_err());

        // Duplicate JSON keys in Frame::prepared_meshes are rejected at deserialize time.
        let dup_json = format!(r#"{{"a":{pm_json},"a":{pm_json}}}"#);
        let frame_json: Value = serde_json::to_value(Frame::default()).unwrap();
        assert!(frame_json.get("prepared_meshes").is_none());
        let dup_frame_str = format!(
            r#"{{"prepared_meshes":{dup_json},{}"#,
            &serde_json::to_string(&frame_json).unwrap()[1..]
        );
        assert!(serde_json::from_str::<Frame>(&dup_frame_str).is_err());

        // 4. Frame validation: duplicate key across custom_meshes & prepared_meshes, empty key,
        //    combined MAX_CUSTOM_MESHES cap, and O(1) UV magnitude check.
        let mut f = Frame::default();
        let baseline_hash = f.ir_hash().unwrap();
        f.custom_meshes.insert("dup".into(), cube.clone());
        f.prepared_meshes.insert("dup".into(), pm1.clone());
        assert_eq!(f.validate().unwrap_err().code, "E-RENDER");

        let mut f_empty_key = Frame::default();
        f_empty_key
            .prepared_meshes
            .insert("   ".into(), pm1.clone());
        assert_eq!(f_empty_key.validate().unwrap_err().code, "E-RENDER");

        let mut f_cap = Frame::default();
        for i in 0..MAX_CUSTOM_MESHES {
            f_cap.prepared_meshes.insert(format!("p{i}"), pm1.clone());
        }
        f_cap.custom_meshes.insert("overflow".into(), cube.clone());
        assert_eq!(f_cap.validate().unwrap_err().code, "E-RENDER");

        // O(1) UV bounds rejection on textured PreparedMesh.
        let mut bad_uv_mesh = cube.clone();
        bad_uv_mesh.vertices[0].uv[0] = MAX_UV_MAGNITUDE + 1.0;
        let bad_uv_pm = PreparedMesh::new(bad_uv_mesh).unwrap();
        let mut f_uv = Frame::default();
        f_uv.textures.insert(
            1,
            TextureData::from_rgba_srgb(1, 1, vec![255, 255, 255, 255]).unwrap(),
        );
        f_uv.prepared_meshes.insert("bad_uv".into(), bad_uv_pm);
        f_uv.instances.push(Instance::new(
            1,
            "bad_uv",
            Primitive::Custom("bad_uv".into()),
            Vec3::ZERO,
            Material {
                base_color_texture: Some(1),
                ..Material::default()
            },
        ));
        assert_eq!(f_uv.validate().unwrap_err().code, "E-RENDER");

        // 5. Gated ir_hash & combined inspect custom_mesh_count + canonical -0.0 == +0.0.
        assert_eq!(Frame::default().ir_hash().unwrap(), baseline_hash);
        let mut f_pm_neg = Frame::default();
        f_pm_neg.prepared_meshes.insert("room".into(), pm_neg);
        f_pm_neg.instances.push(Instance::new(
            1,
            "room",
            Primitive::Custom("room".into()),
            Vec3::ZERO,
            Material::default(),
        ));
        let mut f_pm_pos = f_pm_neg.clone();
        f_pm_pos.prepared_meshes.insert("room".into(), pm_pos);
        let h_neg = f_pm_neg.ir_hash().unwrap();
        let h_pos = f_pm_pos.ir_hash().unwrap();
        assert_eq!(h_neg, h_pos);
        assert_ne!(h_neg, baseline_hash);

        let inspect = f_pm_neg.to_inspect_json(64, 64).unwrap();
        assert_eq!(inspect["custom_mesh_count"], json!(1));
        assert_eq!(inspect["ir_hash"], json!(h_neg));

        // 6. PreparedFrame lazy hash caching: first raw lookup hashes exact bytes, repeat hashes 0;
        //    PreparedMesh lookup hashes 0 on the very first call; skinned raw mesh caches too.
        let mut f_mix = Frame::default();
        f_mix.custom_meshes.insert("raw".into(), cube.clone());
        f_mix.custom_meshes.insert("sk".into(), cube.clone());
        f_mix.prepared_meshes.insert("prep".into(), pm1.clone());
        f_mix.skin_influences.insert(
            "sk".into(),
            SkinInfluenceData::new(vec![SkinInfluence::rigid(0); cube.vertices.len()]).unwrap(),
        );
        f_mix.skin_palettes.insert(
            1,
            SkinPaletteData::new(vec![Mat4::IDENTITY.to_cols_array()]).unwrap(),
        );
        f_mix.instances.push(Instance::new(
            1,
            "raw",
            Primitive::Custom("raw".into()),
            Vec3::ZERO,
            Material::default(),
        ));
        f_mix.instances.push(
            Instance::new(
                2,
                "sk",
                Primitive::Custom("sk".into()),
                Vec3::X,
                Material::default(),
            )
            .with_skin_palette(1),
        );
        f_mix.instances.push(Instance::new(
            3,
            "prep",
            Primitive::Custom("prep".into()),
            Vec3::NEG_X,
            Material::default(),
        ));
        let pf = PreparedFrame::prepare(&f_mix).unwrap();
        assert_eq!(pf.custom_mesh_hash("prep"), Some((pm1.content_hash(), 0)));
        assert_eq!(
            pf.custom_mesh_hash("raw"),
            Some((cube.content_hash(), cube.raw_byte_size()))
        );
        assert_eq!(pf.custom_mesh_hash("raw"), Some((cube.content_hash(), 0)));
        assert_eq!(
            pf.custom_mesh_hash("sk"),
            Some((cube.content_hash(), cube.raw_byte_size()))
        );
        assert_eq!(pf.custom_mesh_hash("sk"), Some((cube.content_hash(), 0)));
    }
}
