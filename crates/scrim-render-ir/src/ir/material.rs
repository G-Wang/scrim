//! Metallic-roughness PBR surface materials, contact shading settings, and sRGB conversion.

use super::helpers::validate_rgb;
use super::{MAX_UV_MAGNITUDE, render_err};
use scrim_core::Error;
use scrim_math::dmath;
use serde::{Deserialize, Serialize};

pub(super) const fn default_uv_scale() -> [f32; 2] {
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

pub(super) const fn default_normal_scale() -> f32 {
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
    /// Key into [`Frame::textures`](super::Frame::textures) (`Srgb`). Samples multiply linear base color and alpha.
    #[serde(default)]
    pub base_color_texture: Option<u64>,
    /// Repeating, bilinearly (or isotropically trilinearly with [`TextureData::with_mips`](super::TextureData::with_mips)`(true)`) sampled UVs are scaled before translation (shared across all maps).
    #[serde(default = "default_uv_scale")]
    pub uv_scale: [f32; 2],
    #[serde(default)]
    pub uv_offset: [f32; 2],
    /// Key into [`Frame::textures`](super::Frame::textures) (`Linear`). glTF 2.0 tangent-space normal map (`+X` right, `+Y` up).
    #[serde(default)]
    pub normal_texture: Option<u64>,
    /// Multiplier on tangent-space X/Y normal map components (finite, `>= 0.0`, default `1.0`).
    #[serde(default = "default_normal_scale")]
    pub normal_scale: f32,
    /// Key into [`Frame::textures`](super::Frame::textures) (`Linear`). glTF 2.0 packing: `G` multiplies `roughness`, `B` multiplies `metallic`.
    #[serde(default)]
    pub metallic_roughness_texture: Option<u64>,
    /// Key into [`Frame::textures`](super::Frame::textures) (`Srgb`). Samples multiply linear `emissive`.
    #[serde(default)]
    pub emissive_texture: Option<u64>,
    /// Optional alpha-test cutoff in `[0.0, 1.0]`. When `Some(c)`, fragments with `alpha < c`
    /// are discarded in both the main opaque pass and the directional/point shadow passes, and
    /// surviving fragments render opaque (overriding alpha blending).
    ///
    /// Note: when combined with [`Material::surface_shader`], `eval_surface`'s returned `alpha`
    /// controls discards in the main color pass, planar-reflection pass,
    /// `Renderer::bake_reflection_probe`, and `Renderer::pick_visible_instance*` (`fs_pick`,
    /// opaque/alpha-cutout only), whereas directional/point shadow maps and occluded-highlight
    /// silhouettes evaluate cutout against base `albedo[3] * base_color_texture.a` (set
    /// `cast_shadow = false` for procedural dissolve effects or author shadow holes in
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
    /// Key into [`Frame::textures`](super::Frame::textures) (`Linear`). Triplanar micro-detail map (`R = dx`, `G = dy`, `B = cavity AO`).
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
    /// when [`Frame::planar_reflection`](super::Frame::planar_reflection) is enabled and are excluded as casters from the
    /// reflection pass to avoid self-reflection artifacts.
    #[serde(default, skip_serializing_if = "is_zero_f32")]
    pub reflection_strength: f32,
    /// Optional numeric key into [`Frame::surface_shaders`](super::Frame::surface_shaders) selecting a bounded WGSL
    /// `eval_surface(in: SurfaceInput) -> SurfaceOutput` material hook.
    ///
    /// Runs in the main color pass, planar-reflection pass, `Renderer::bake_reflection_probe`,
    /// and `Renderer::pick_visible_instance*` (`fs_pick`, opaque/alpha-cutout only);
    /// directional/point shadow maps and occluded-highlight depth cutouts follow base
    /// `albedo[3] * base_color_texture.a`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub surface_shader: Option<u64>,
    /// Sixteen bounded per-material scalar parameters (`array<vec4<f32>, 4>`) forwarded
    /// to `SurfaceInput.params` when `surface_shader` is set (default all zero).
    #[serde(default, skip_serializing_if = "is_zero_surface_params")]
    pub surface_params: [[f32; 4]; 4],
    /// Optional numeric key into [`Frame::textures`](super::Frame::textures) (`TextureColorSpace::Linear`) providing
    /// baked static diffuse lightmap irradiance (default `None`).
    ///
    /// Samples with `ClampToEdge` using [`Frame::lightmap_uvs`](super::Frame::lightmap_uvs) for custom meshes when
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
    /// Opt-in depth-aware screen-space refraction / transmission parameters for translucent
    /// water and glass (default disabled, omitted on wire).
    ///
    /// When [`TransmissionConfig::factor`] `> 0.0` and `post_fx.hdr_pipeline` is enabled, the
    /// renderer snapshots the resolved opaque linear HDR color and depth before rendering
    /// translucent geometry and evaluates Snell refraction + view-space depth foreground
    /// rejection from the final shaded normal (including `SurfaceShader::normal_offset`),
    /// optionally applying per-tap Beer–Lambert depth absorption when
    /// [`TransmissionConfig::attenuation_distance`] is `Some(distance)`.
    /// Only opaque scene geometry enters the refraction snapshot (single-pass approximation:
    /// at `factor == 1.0` and `alpha >= 0.05`, the refractive surface writes `eff_alpha = 1.0`
    /// and replaces other translucent surfaces behind it rather than double-refracting). In
    /// non-refractive passes (SDR mode, planar reflection Pass 0r, and reflection probe bakes),
    /// active transmission falls back to dielectric Fresnel straight-alpha transparency (matching
    /// Pass 1b's background transmittance while proportionally attenuating surface specular and
    /// emission by the reduced straight alpha) so `alpha = 1.0` glass remains see-through. Cannot
    /// be combined with [`Material::alpha_cutoff`].
    #[serde(default, skip_serializing_if = "TransmissionConfig::is_default")]
    pub transmission: TransmissionConfig,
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

/// Maximum allowed index of refraction on [`TransmissionConfig::ior`].
pub const MAX_TRANSMISSION_IOR: f32 = 3.0;
/// Maximum allowed effective optical thickness (world meters) on [`TransmissionConfig::thickness`].
pub const MAX_TRANSMISSION_THICKNESS: f32 = 16.0;
/// Minimum allowed positive attenuation distance (world meters) on
/// [`TransmissionConfig::attenuation_distance`] (`0.1 mm`, keeping `1.0 / distance` strictly finite).
pub const MIN_TRANSMISSION_ATTENUATION_DISTANCE: f32 = 1e-4;
/// Maximum allowed attenuation distance (world meters) on
/// [`TransmissionConfig::attenuation_distance`] (`10 km`).
pub const MAX_TRANSMISSION_ATTENUATION_DISTANCE: f32 = 10_000.0;

const fn default_transmission_ior() -> f32 {
    1.5
}

fn is_default_transmission_ior(v: &f32) -> bool {
    *v == default_transmission_ior()
}

const fn default_transmission_attenuation_color() -> [f32; 3] {
    [1.0; 3]
}

fn is_default_transmission_attenuation_color(v: &[f32; 3]) -> bool {
    *v == default_transmission_attenuation_color()
}

/// Opt-in glTF-style depth-aware screen-space refraction / transmission parameters on [`Material`].
///
/// At [`Self::DEFAULT`] (`factor = 0.0`, `ior = 1.5`, `thickness = 0.0`,
/// `attenuation_color = [1.0; 3]`, `attenuation_distance = None`), the renderer skips opaque scene
/// copies and split translucent passes entirely and `Frame::ir_hash` omits the transmission
/// extension blocks so existing scenes stay bit-identical.
///
/// # Open-Water Depth Absorption Limits (`attenuation_distance = Some(d)`)
///
/// When `attenuation_distance` is `Some(distance)` in the linear HDR refraction pass, each
/// accepted opaque sample attenuates transmitted background radiance by Beer–Lambert transmittance
/// `T(path) = attenuation_color ^ (path / distance)` (evaluating `exp(max(log(c) * exponent, -80.0))`
/// with `T = 1` when `exponent == 0` or `c >= 1`, `T = 0` when `c <= 0 && exponent > 0`), where
/// `path = min(max(z_bg - z_frag, 0), 1e15) / max(dot(-v, cam_fwd), 0.05)` is the bounded
/// view-ray path estimate (in meters) from the refracting surface to the accepted opaque hit
/// (exact along the camera ray at `base_coord`, and reusing the fragment's `cos_view` across
/// Snell-displaced taps when `thickness > 1e-6 && ior > 1.0001`; respecting the Pass 1b foreground
/// rejection mask and leaving specular/planar reflections untouched). Because this is a
/// single-opaque-snapshot screen-space open-water approximation:
/// - **Foreground occluders** strictly closer than the water fragment are rejected per tap (and
///   fall back to the unrefracted pixel `base_coord` behind the water when all 4 taps are blocked).
/// - **Off-screen refracted UVs** smoothly shorten per-axis displacement over a `C¹` border strip
///   (`headroom < 3 * |delta|`, keeping interior refraction exact for `headroom >= 3 * |delta|`
///   and `>= 0.5×` border sampling slope for fixed `delta`) with a final viewport half-texel
///   clamp before depth lookup.
/// - **No opaque hit / sky** (`opaque_depth == 1.0`) linearizes to `camera.far`, yielding a large
///   bounded path `min(max(far - z_frag, 0), 1e15) / max(dot(-v, cam_fwd), 0.05)` that absorbs
///   non-white channels (`< 1.0`) toward `0` while passing pure white (`1.0`) unattenuated.
/// - **Streaming seabed stability:** To prevent distant seabed chunk eviction from visibly popping
///   when cleared sky depth is exposed, either choose `attenuation_distance` / `attenuation_color`
///   so `T(stream_out_radius) < 0.01`, or place a cheap deep abyss plane beneath the water at fixed
///   depth beyond the stream radius.
/// - **Non-HDR passes (SDR, Pass 0r planar reflections, reflection probe bakes)** retain the
///   existing dielectric Fresnel alpha fallback without depth-based absorption.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct TransmissionConfig {
    /// Optical transmission weight in `[0.0, 1.0]` (`0.0` = disabled, `1.0` = fully transmissive).
    #[serde(default, skip_serializing_if = "is_zero_f32")]
    pub factor: f32,
    /// Dielectric index of refraction in `[1.0, MAX_TRANSMISSION_IOR]` (default `1.5`;
    /// water `1.333`, glass `1.5`, `1.0` = zero angular ray bend).
    #[serde(
        default = "default_transmission_ior",
        skip_serializing_if = "is_default_transmission_ior"
    )]
    pub ior: f32,
    /// Effective optical refraction thickness in world meters in `[0.0, MAX_TRANSMISSION_THICKNESS]`
    /// (default `0.0`; `0.0` = zero screen-space displacement).
    #[serde(default, skip_serializing_if = "is_zero_f32")]
    pub thickness: f32,
    /// Linear RGB tint multiplied into transmitted background radiance (`[0.0, 1.0]` per channel,
    /// default `[1.0, 1.0, 1.0]` clear). When [`Self::attenuation_distance`] is `Some(d)`, each
    /// channel is interpreted as optical transmittance at distance `d` meters.
    #[serde(
        default = "default_transmission_attenuation_color",
        skip_serializing_if = "is_default_transmission_attenuation_color"
    )]
    pub attenuation_color: [f32; 3],
    /// Optional Beer–Lambert attenuation distance in world meters in
    /// `[MIN_TRANSMISSION_ATTENUATION_DISTANCE, MAX_TRANSMISSION_ATTENUATION_DISTANCE]`
    /// (default `None` = constant `attenuation_color` tint).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub attenuation_distance: Option<f32>,
}

impl Default for TransmissionConfig {
    fn default() -> Self {
        Self::DEFAULT
    }
}

impl TransmissionConfig {
    /// Neutral disabled transmission configuration (zero GPU pass/copy overhead, omitted on wire/hash).
    pub const DEFAULT: Self = Self {
        factor: 0.0,
        ior: default_transmission_ior(),
        thickness: 0.0,
        attenuation_color: default_transmission_attenuation_color(),
        attenuation_distance: None,
    };

    /// Creates a clear transmissive configuration with `factor ∈ [0, 1]`, `ior ∈ [1, 3]`,
    /// and effective `thickness ∈ [0, 16]` meters.
    #[must_use]
    pub const fn new(factor: f32, ior: f32, thickness: f32) -> Self {
        Self {
            factor,
            ior,
            thickness,
            attenuation_color: default_transmission_attenuation_color(),
            attenuation_distance: None,
        }
    }

    /// Sets the linear RGB tint multiplied into transmitted background radiance (`[0.0, 1.0]` per channel).
    #[must_use]
    pub const fn with_attenuation_color(mut self, color: [f32; 3]) -> Self {
        self.attenuation_color = color;
        self
    }

    /// Enables opt-in Beer–Lambert depth-based absorption on transmitted HDR radiance where
    /// `attenuation_color` is the linear RGB transmittance at `distance` world meters
    /// (`T(d) = attenuation_color ^ (d / distance)`).
    #[must_use]
    pub const fn with_attenuation_distance(mut self, distance: f32) -> Self {
        self.attenuation_distance = Some(distance);
        self
    }

    /// Returns `true` when every field equals [`Self::DEFAULT`].
    #[must_use]
    pub const fn is_default(&self) -> bool {
        self.factor == 0.0
            && self.ior == default_transmission_ior()
            && self.thickness == 0.0
            && self.attenuation_color[0] == 1.0
            && self.attenuation_color[1] == 1.0
            && self.attenuation_color[2] == 1.0
            && self.attenuation_distance.is_none()
    }

    /// Returns `true` when transmission is enabled (`factor > 0.0`).
    #[must_use]
    pub const fn is_active(&self) -> bool {
        self.factor > 0.0
    }

    /// Validates all transmission fields, failing with `E-RENDER` on non-finite or out-of-range values.
    pub fn validate(&self, ctx: &str) -> Result<(), Error> {
        if !self.factor.is_finite() || !(0.0..=1.0).contains(&self.factor) {
            return Err(render_err(format!(
                "{ctx}.transmission.factor = {} must be finite in [0.0, 1.0]",
                self.factor
            )));
        }
        if !self.ior.is_finite() || !(1.0..=MAX_TRANSMISSION_IOR).contains(&self.ior) {
            return Err(render_err(format!(
                "{ctx}.transmission.ior = {} must be finite in [1.0, {MAX_TRANSMISSION_IOR}]",
                self.ior
            )));
        }
        if !self.thickness.is_finite()
            || !(0.0..=MAX_TRANSMISSION_THICKNESS).contains(&self.thickness)
        {
            return Err(render_err(format!(
                "{ctx}.transmission.thickness = {} must be finite in [0.0, {MAX_TRANSMISSION_THICKNESS}]",
                self.thickness
            )));
        }
        for (c, &v) in self.attenuation_color.iter().enumerate() {
            if !v.is_finite() || !(0.0..=1.0).contains(&v) {
                return Err(render_err(format!(
                    "{ctx}.transmission.attenuation_color[{c}] = {v} must be finite in [0.0, 1.0]"
                )));
            }
        }
        if let Some(dist) = self.attenuation_distance
            && (!dist.is_finite()
                || !(MIN_TRANSMISSION_ATTENUATION_DISTANCE..=MAX_TRANSMISSION_ATTENUATION_DISTANCE)
                    .contains(&dist))
        {
            return Err(render_err(format!(
                "{ctx}.transmission.attenuation_distance = {dist} must be finite in [{MIN_TRANSMISSION_ATTENUATION_DISTANCE}, {MAX_TRANSMISSION_ATTENUATION_DISTANCE}] meters"
            )));
        }
        Ok(())
    }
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
            transmission: TransmissionConfig::DEFAULT,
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

    /// Sets opt-in depth-aware screen-space refraction / transmission parameters.
    #[must_use]
    pub const fn with_transmission(mut self, config: TransmissionConfig) -> Self {
        self.transmission = config;
        self
    }

    /// Binds an opt-in [`Frame::surface_shaders`](super::Frame::surface_shaders) numeric key (`eval_surface` WGSL hook)
    /// and sets its 4×`vec4<f32>` `surface_params`.
    ///
    /// `eval_surface` executes in the main color pass, planar-reflection pass,
    /// `Renderer::bake_reflection_probe`, and `Renderer::pick_visible_instance*` (`fs_pick`,
    /// opaque/alpha-cutout only); directional/point shadow maps and occluded-highlight silhouettes
    /// evaluate `alpha_cutoff` from base `albedo[3] * base_color_texture.a`.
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

    /// Returns all six material texture slots in canonical order:
    /// `[base_color, normal, metallic_roughness, emissive, micro_detail, lightmap]`.
    #[inline]
    #[must_use]
    pub const fn texture_keys(&self) -> [Option<u64>; 6] {
        [
            self.base_color_texture,
            self.normal_texture,
            self.metallic_roughness_texture,
            self.emissive_texture,
            self.micro_detail_texture,
            self.lightmap_texture,
        ]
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

    /// Returns `true` if any transmission parameter differs from [`TransmissionConfig::DEFAULT`].
    #[must_use]
    pub const fn has_transmission(&self) -> bool {
        !self.transmission.is_default()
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
            transmission: TransmissionConfig::DEFAULT,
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
            transmission: TransmissionConfig::DEFAULT,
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
            transmission: TransmissionConfig::DEFAULT,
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
        self.transmission.validate(ctx)?;
        if self.alpha_cutoff.is_some() && self.transmission.is_active() {
            return Err(render_err(format!(
                "{ctx}.transmission.factor > 0.0 cannot be combined with alpha_cutoff"
            )));
        }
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
