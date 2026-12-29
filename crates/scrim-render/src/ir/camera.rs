//! Perspective camera and sky/environment lighting configuration.

use super::helpers::{is_false, mat4_finite, validate_rgb, vec3_finite};
use super::render_err;
use scrim_core::Error;
use scrim_core::glam::{Mat4, Vec3, Vec4};
use scrim_math::dmath;
use serde::{Deserialize, Serialize};
use std::f32::consts::PI;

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
    /// Cannot be combined with `post_fx.hdr_pipeline` (rejected during [`Frame::validate`](super::Frame::validate)).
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
