//! Directional, point, and rectangular LTC area lights for the Render IR.

use super::helpers::{aabb_finite, is_false, quat_finite, validate_rgb, vec3_finite};
use super::{MAX_AREA_LIGHTS, render_err};
use crate::mesh::Aabb;
use scrim_core::Error;
use scrim_core::glam::{Quat, Vec3};
use scrim_math::spatial;
use serde::{Deserialize, Serialize};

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

const fn default_cascade_blend_fraction() -> f32 {
    0.15
}

/// Opt-in 2-split Cascaded Shadow Map (CSM) configuration for [`DirectionalLight`].
///
/// Packs a camera-fitted, texel-snapped near detail split (Split 0) alongside the
/// whole-room / scene split (Split 1) inside the existing `shadow_map` depth atlas
/// (`+0` fragment sampled textures, `+0` samplers, `+0` bind groups).
///
/// `None` on [`DirectionalLight::shadow_cascade`] preserves the single-map path,
/// shadow dimensions, and golden IR hashes bit-identically.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DirectionalShadowCascadeConfig {
    /// Camera view-space distance (meters) where Split 0 (near detail) ends and Split 1
    /// (whole-room / far) takes over (`0.05..=200.0`).
    pub near_split_distance_m: f32,
    /// Fraction of the active Split 0 view-depth span
    /// (`camera.near..=min(near_split_distance_m, camera.far)`) reserved at the far end of
    /// Split 0 for linear blending into Split 1 (`0.0..=0.5`, default `0.15`).
    #[serde(default = "default_cascade_blend_fraction")]
    pub blend_fraction: f32,
}

impl DirectionalShadowCascadeConfig {
    /// Minimum allowed `near_split_distance_m` (meters).
    pub const MIN_NEAR_SPLIT_DISTANCE_M: f32 = 0.05;
    /// Maximum allowed `near_split_distance_m` (meters).
    pub const MAX_NEAR_SPLIT_DISTANCE_M: f32 = 200.0;
    /// Maximum allowed `blend_fraction`.
    pub const MAX_BLEND_FRACTION: f32 = 0.5;

    /// Constructs a 2-split cascade config with the given near-split distance and default
    /// `0.15` blend band.
    #[must_use]
    pub const fn new(near_split_distance_m: f32) -> Self {
        Self {
            near_split_distance_m,
            blend_fraction: default_cascade_blend_fraction(),
        }
    }

    /// Sets the fraction (`0.0..=0.5`) of `near_split_distance_m` used to blend linearly
    /// from Split 0 into Split 1.
    #[must_use]
    pub const fn with_blend_fraction(mut self, blend_fraction: f32) -> Self {
        self.blend_fraction = blend_fraction;
        self
    }

    /// Validates that cascade parameters are finite and within safe bounds.
    pub fn validate(self) -> Result<(), Error> {
        if !self.near_split_distance_m.is_finite()
            || !(Self::MIN_NEAR_SPLIT_DISTANCE_M..=Self::MAX_NEAR_SPLIT_DISTANCE_M)
                .contains(&self.near_split_distance_m)
        {
            return Err(render_err(format!(
                "sun.shadow_cascade.near_split_distance_m = {} must be finite in [{}, {}]",
                self.near_split_distance_m,
                Self::MIN_NEAR_SPLIT_DISTANCE_M,
                Self::MAX_NEAR_SPLIT_DISTANCE_M,
            )));
        }
        if !self.blend_fraction.is_finite()
            || !(0.0..=Self::MAX_BLEND_FRACTION).contains(&self.blend_fraction)
        {
            return Err(render_err(format!(
                "sun.shadow_cascade.blend_fraction = {} must be finite in [0.0, {}]",
                self.blend_fraction,
                Self::MAX_BLEND_FRACTION,
            )));
        }
        Ok(())
    }
}

/// Minimum cross-product area (`|u_axis × v_axis|`, in square world units)
/// required for a non-degenerate [`DirectionalLightFilter`] aperture quad.
pub const MIN_LIGHT_FILTER_AREA: f64 = 1e-6;

/// Minimum absolute cosine (`|dot(unit_normal, sun_dir_toward)|`) below which
/// sunlight is treated as grazing/parallel to a [`DirectionalLightFilter`] plane
/// and evaluates cleanly to unfiltered white `(1, 1, 1)`.
pub const MIN_LIGHT_FILTER_COS: f64 = 1e-4;

const MIN_LIGHT_FILTER_SPAN: f64 = 1e-4;
const MIN_LIGHT_FILTER_SIN_ANGLE: f64 = 1e-3;

fn default_true() -> bool {
    true
}

/// Precomputed GPU-ready linear rows projecting any world position `P` along
/// `sun.direction` onto a [`DirectionalLightFilter`] aperture quad.
///
/// Computed in `f64` from the exact inverse of `[u_axis, v_axis, -L]` where
/// `L = -normalize(sun.direction)` so the GPU evaluates `u`, `v`, and signed
/// ray distance `t` in three `dot(vec4(P, 1.0), row)` instructions with zero
/// divisions.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DirectionalLightFilterProjection {
    /// `u = dot(u_row.xyz, P) + u_row.w` (`0` = left edge, `1` = right edge).
    pub u_row: [f32; 4],
    /// `v = dot(v_row.xyz, P) + v_row.w` (`0` = top edge, `1` = bottom edge).
    pub v_row: [f32; 4],
    /// `t = dot(t_row.xyz, P) + t_row.w` (signed distance from `P` toward sun to aperture plane).
    pub t_row: [f32; 4],
    /// When `true`, only receivers downstream of the aperture (`t >= 0.0`) are filtered.
    pub one_sided: bool,
}

impl DirectionalLightFilterProjection {
    /// Evaluates `(u, v, t)` for a world-space point `world_pos` using the exact
    /// same linear dot products executed by the fragment shader.
    #[inline]
    pub fn eval_uv_t(&self, world_pos: Vec3) -> ([f32; 2], f32) {
        let dot4 =
            |r: [f32; 4]| r[0] * world_pos.x + r[1] * world_pos.y + r[2] * world_pos.z + r[3];
        ([dot4(self.u_row), dot4(self.v_row)], dot4(self.t_row))
    }

    /// Returns `Some([u, v])` in `[0.0, 1.0]^2` if `world_pos` receives sunlight
    /// through the bounded aperture, or `None` if outside the aperture (or on
    /// the sunward side when [`Self::one_sided`] is `true`).
    #[inline]
    pub fn sample_uv(&self, world_pos: Vec3) -> Option<[f32; 2]> {
        let ([u, v], t) = self.eval_uv_t(world_pos);
        if (!self.one_sided || t >= 0.0) && (0.0..=1.0).contains(&u) && (0.0..=1.0).contains(&v) {
            Some([u, v])
        } else {
            None
        }
    }
}

/// Opt-in world-space projected RGB filter ("light cookie" / "gobo") modulating
/// direct [`DirectionalLight`] radiance through a bounded planar aperture.
///
/// Rays traced from each receiver's world position `P` toward the sun
/// (`L = -normalize(sun.direction)`) intersect the bounded quad:
/// `Q(u, v) = center + (u - 0.5) * u_axis + (0.5 - v) * v_axis`
/// where `+u_axis` spans left (`u = 0`) to right (`u = 1`) and `+v_axis` spans
/// bottom (`v = 1`) to top (`v = 0`) so top-down image row `0` maps to the top
/// edge of upright windows (`+Y`).
///
/// Receivers whose intersection lies inside `u ∈ [0, 1]` and `v ∈ [0, 1]` (and
/// downstream of the aperture `t >= 0` when [`Self::one_sided`] is `true`)
/// multiply direct sun radiance by the sampled linear RGB of [`Self::texture`]
/// (ignoring alpha); points outside the aperture or sunward of it receive
/// unfiltered white `(1, 1, 1)`. Opaque depth shadows, indirect IBL, local
/// lights, and emissive remain unchanged, and planar mirrors / reflection
/// probes evaluate the same world-space coordinates automatically.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DirectionalLightFilter {
    /// Stable key in [`crate::Frame::textures`] (`Srgb` or `Linear`; sampled as
    /// linear RGB transmittance in `[0, 1]^3`, ignoring alpha).
    pub texture: u64,
    /// World-space center of the bounded aperture quad.
    #[serde(with = "crate::mesh::serde_vec3")]
    pub center: Vec3,
    /// Full world-space width vector from left edge (`u = 0`) to right edge (`u = 1`).
    #[serde(with = "crate::mesh::serde_vec3")]
    pub u_axis: Vec3,
    /// Full world-space height vector from bottom edge (`v = 1`) to top edge (`v = 0`).
    #[serde(with = "crate::mesh::serde_vec3")]
    pub v_axis: Vec3,
    /// When `true` (default), only receivers downstream of the aperture along
    /// `sun.direction` (`t >= 0`) are filtered; sunward geometry behind the
    /// aperture stays unfiltered white. Set `false` for a bi-directional beam.
    #[serde(default = "default_true")]
    pub one_sided: bool,
}

impl DirectionalLightFilter {
    /// Constructs a one-sided bounded planar light filter referencing `texture`
    /// in `Frame::textures`.
    #[inline]
    pub const fn new(texture: u64, center: Vec3, u_axis: Vec3, v_axis: Vec3) -> Self {
        Self {
            texture,
            center,
            u_axis,
            v_axis,
            one_sided: true,
        }
    }

    /// Configures whether filtering applies only downstream of the aperture
    /// (`true`, default) or bi-directionally along the entire sun beam (`false`).
    #[inline]
    #[must_use]
    pub const fn with_one_sided(mut self, one_sided: bool) -> Self {
        self.one_sided = one_sided;
        self
    }

    /// Validates finiteness, non-zero spans, non-collinear area, and numerical conditioning.
    pub fn validate(&self) -> Result<(), Error> {
        if !vec3_finite(self.center) {
            return Err(render_err(
                "sun.light_filter.center contains non-finite component",
            ));
        }
        if !vec3_finite(self.u_axis) {
            return Err(render_err(
                "sun.light_filter.u_axis contains non-finite component",
            ));
        }
        if !vec3_finite(self.v_axis) {
            return Err(render_err(
                "sun.light_filter.v_axis contains non-finite component",
            ));
        }
        let u = self.u_axis.as_dvec3();
        let v = self.v_axis.as_dvec3();
        let u_len = u.length();
        let v_len = v.length();
        if !u_len.is_finite() || u_len < MIN_LIGHT_FILTER_SPAN {
            return Err(render_err(format!(
                "sun.light_filter.u_axis length = {u_len} must be finite and >= {MIN_LIGHT_FILTER_SPAN}"
            )));
        }
        if !v_len.is_finite() || v_len < MIN_LIGHT_FILTER_SPAN {
            return Err(render_err(format!(
                "sun.light_filter.v_axis length = {v_len} must be finite and >= {MIN_LIGHT_FILTER_SPAN}"
            )));
        }
        let area = u.cross(v).length();
        if !area.is_finite() || area < MIN_LIGHT_FILTER_AREA {
            return Err(render_err(format!(
                "sun.light_filter aperture area |u_axis x v_axis| = {area} must be finite and >= {MIN_LIGHT_FILTER_AREA}"
            )));
        }
        let sin_angle = area / (u_len * v_len);
        if !sin_angle.is_finite() || sin_angle < MIN_LIGHT_FILTER_SIN_ANGLE {
            return Err(render_err(format!(
                "sun.light_filter u_axis and v_axis are too collinear (sin(angle) = {sin_angle} < {MIN_LIGHT_FILTER_SIN_ANGLE})"
            )));
        }
        Ok(())
    }

    /// Computes exact `f64`-derived GPU projection rows for `sun_direction`
    /// (the direction rays travel, i.e., `DirectionalLight::direction`).
    ///
    /// Returns `Err(reason)` cleanly (so the renderer falls back to unfiltered
    /// white and records telemetry) when `sun_direction` is nearly parallel to
    /// the aperture plane (`|dot(unit_normal, L)| < MIN_LIGHT_FILTER_COS`) or
    /// when world-space coordinates overflow `f32` projection coefficients.
    pub fn projection_rows(
        &self,
        sun_direction: Vec3,
    ) -> Result<DirectionalLightFilterProjection, &'static str> {
        let s_dir = sun_direction.as_dvec3();
        let s_len = s_dir.length();
        if !s_len.is_finite() || s_len <= 1e-6 {
            return Err("sun direction is degenerate");
        }
        if !vec3_finite(self.center) || !vec3_finite(self.u_axis) || !vec3_finite(self.v_axis) {
            return Err("aperture geometry contains non-finite component");
        }
        // Unit vector pointing TOWARD the sun.
        let l_vec = -(s_dir / s_len);
        let u = self.u_axis.as_dvec3();
        let v = self.v_axis.as_dvec3();
        let c = self.center.as_dvec3();
        let u_len = u.length();
        let v_len = v.length();
        if !u_len.is_finite()
            || u_len < MIN_LIGHT_FILTER_SPAN
            || !v_len.is_finite()
            || v_len < MIN_LIGHT_FILTER_SPAN
        {
            return Err("aperture axis length is degenerate");
        }
        let n_area = u.cross(v);
        let area = n_area.length();
        if !area.is_finite() || area < MIN_LIGHT_FILTER_AREA {
            return Err("aperture area is degenerate");
        }
        let sin_angle = area / (u_len * v_len);
        if !sin_angle.is_finite() || sin_angle < MIN_LIGHT_FILTER_SIN_ANGLE {
            return Err("aperture axes are nearly collinear");
        }
        let unit_n = n_area / area;
        let cos_theta = unit_n.dot(l_vec);
        if !cos_theta.is_finite() || cos_theta.abs() < MIN_LIGHT_FILTER_COS {
            return Err("sun direction is nearly parallel to the aperture plane");
        }
        // Solve s * u + r * v - t * L = P - c (i.e. P + t * L = c + s * u + r * v).
        // det([u, v, -L]) = dot(u x v, -L) = -dot(n_area, L).
        let det = -n_area.dot(l_vec);
        if !det.is_finite() || det == 0.0 {
            return Err("sun direction is nearly parallel to the aperture plane");
        }
        let inv_det = 1.0 / det;
        let row_s = l_vec.cross(v) * inv_det;
        let row_r = u.cross(l_vec) * inv_det;
        let row_t = n_area * inv_det;

        // u = 0.5 + s, v = 0.5 - r, t = t
        let u_row = [
            row_s.x as f32,
            row_s.y as f32,
            row_s.z as f32,
            (0.5 - row_s.dot(c)) as f32,
        ];
        let v_row = [
            (-row_r.x) as f32,
            (-row_r.y) as f32,
            (-row_r.z) as f32,
            (0.5 + row_r.dot(c)) as f32,
        ];
        let t_row = [
            row_t.x as f32,
            row_t.y as f32,
            row_t.z as f32,
            (-row_t.dot(c)) as f32,
        ];
        if !u_row.iter().all(|x| x.is_finite())
            || !v_row.iter().all(|x| x.is_finite())
            || !t_row.iter().all(|x| x.is_finite())
        {
            return Err("aperture projection coefficients overflowed f32");
        }
        Ok(DirectionalLightFilterProjection {
            u_row,
            v_row,
            t_row,
            one_sided: self.one_sided,
        })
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
    /// Opt-in 2-split Cascaded Shadow Map packed into the existing `shadow_map` atlas
    /// (`+0` fragment sampled textures). `None` preserves the single-map path bit-identically.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shadow_cascade: Option<DirectionalShadowCascadeConfig>,
    /// Opt-in world-space projected RGB filter ("cookie" / "gobo") modulating
    /// direct sunlight through a bounded planar aperture. `None` preserves the
    /// default shader path and IR digests bit-identically.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub light_filter: Option<DirectionalLightFilter>,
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
            shadow_cascade: None,
            light_filter: None,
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

    /// Enables an opt-in 2-split Cascaded Shadow Map packed side-by-side in the existing
    /// directional shadow atlas (texel-snapped near split + whole-room far split).
    #[must_use]
    pub fn with_shadow_cascade(mut self, cascade: DirectionalShadowCascadeConfig) -> Self {
        self.shadow_cascade = Some(cascade);
        self
    }

    /// Attaches an opt-in world-space projected RGB filter ("cookie" / "gobo")
    /// modulating direct sunlight through a bounded planar aperture.
    #[must_use]
    pub fn with_light_filter(mut self, filter: DirectionalLightFilter) -> Self {
        self.light_filter = Some(filter);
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
        if let Some(cascade) = self.shadow_cascade {
            cascade.validate()?;
        }
        if let Some(filter) = self.light_filter {
            filter.validate()?;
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
    /// (at most [`MAX_SHADOWED_POINT_LIGHTS`](super::MAX_SHADOWED_POINT_LIGHTS) per frame). Defaults to `false`.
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
    /// Note: like [`Instance::rotation`](super::Instance::rotation), [`Frame::ir_hash`](super::Frame::ir_hash) hashes the raw quaternion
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

pub(super) fn bounded_area_lights<'de, D: serde::Deserializer<'de>>(
    d: D,
) -> Result<Vec<AreaLight>, D::Error> {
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
