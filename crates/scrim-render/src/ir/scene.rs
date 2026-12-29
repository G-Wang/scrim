//! Scene geometry primitives, per-instance SH diffuse irradiance probes, and draw instances.

use super::helpers::{aabb_finite, mat4_finite, quat_finite, vec3_finite};
use super::{MAX_PRIMITIVE_DETAIL, Material, render_err};
use crate::mesh::{Aabb, MeshData};
use scrim_core::Error;
use scrim_core::glam::{Mat4, Quat, Vec2, Vec3};
use scrim_math::dmath;
use scrim_math::spatial;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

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
    /// Key into [`Frame::custom_meshes`](super::Frame::custom_meshes).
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
/// micro-detail, contact shading, and any [`SurfaceShaderData`](crate::surface_shader::SurfaceShaderData) hook) as:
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

/// One renderable 3D instance in a [`Frame`](super::Frame).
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
    /// Optional key into [`Frame::skin_palettes`](super::Frame::skin_palettes) for GPU linear blend skinning of a custom mesh.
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

    /// Builder helper to bind a [`Frame::skin_palettes`](super::Frame::skin_palettes) key for GPU linear blend skinning.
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

    pub(super) fn validate_with_lookup(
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
