//! Opt-in linear HDR post-FX, atmospheric scattering/fog, occluded highlight, and planar reflection configs.

use super::helpers::{is_false, validate_rgb, vec3_finite};
use super::{MAX_LOCAL_FOG_VOLUMES, MAX_SUN_SHAFT_STEPS, render_err};
use scrim_core::Error;
use scrim_core::glam::Vec3;
use serde::{Deserialize, Serialize};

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

pub(super) fn is_default_bloom_spread(v: &f32) -> bool {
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
///
/// Runs a half-resolution 12-tap IGN-rotated golden-angle Vogel disk gather (`eval_ssgi_at` in
/// `post_fx.wgsl`, reading full-res scene color and depth via discrete nearest-texel `textureLoad`
/// taps at `round(rot_dir * radius_px)` offsets to avoid bleeding color across depth
/// discontinuities), followed by a continuous `R = 2.0` depth-bilateral tent upsample in
/// `fs_composite_ssgi` (with an inline full-res `eval_ssgi_at` fallback for depth-rejected orphan
/// pixels). Because each rotated tap snaps to integer texel offsets via `round()` (even for integer
/// `radius_px`), slowly sweeping `radius_px` or thin high-contrast emitters across texel boundaries
/// can exhibit discrete 1-texel steps, and upper-20% scalar-peak trimming can transition when
/// distinct hues cross in peak radiance; keep `radius_px` fixed or use broader emitters when smooth
/// sub-pixel bounce sweeps are required.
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

pub(super) fn bounded_local_fog_volumes<'de, D: serde::Deserializer<'de>>(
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
    /// Opt-in stateless hardware multisampling sample count (`1` = disabled/default, `4` = 4× MSAA).
    ///
    /// Supported on both SDR (`hdr_pipeline = false`) and linear HDR (`hdr_pipeline = true`) paths
    /// across `render()`, `render_to_view*()`, and `MultiviewCapture`. Always keeps
    /// `alpha_to_coverage_enabled = false` (`alpha_cutoff` cutouts stay standard crisp alpha-tested).
    /// When depth-reading passes are active (HDR post-FX, HDR screen-space refraction, or
    /// `occluded_highlight`), multisampled `Depth32Float` resolves via nearest covering sample
    /// (`min(d0..d3)`), keeping silhouettes sharp and preventing false self-occlusion while slightly
    /// favoring foreground subpixel coverage for depth-based post effects (`contact_ao`, `ssgi`,
    /// `dof`, `depth_fog`, `sun_shafts`, `outline`). On SDR targets, hardware resolve averages in
    /// the target format's storage space (`*Srgb` targets resolve linearly; linear `*Unorm` targets
    /// resolve in tonemapped sRGB space). Auxiliary passes (shadow maps, Pass 0r planar
    /// reflections, baked reflection probes) always render at `1×`. Unsupported MSAA on an
    /// otherwise supported path falls back cleanly to `1×` at runtime (reported via
    /// `FrameRenderingTelemetry::msaa_fallback_reason`). When `hdr_pipeline = true` and HDR itself
    /// is unsupported, `render()` returns `Err`, while `Renderer::msaa_4x_supported(true)` returns
    /// `false` and `FrameRenderingTelemetry` reports `msaa_samples = 1` with `hdr_caps.reason`.
    #[serde(
        default = "default_msaa_samples",
        skip_serializing_if = "is_default_msaa_samples"
    )]
    pub msaa_samples: u32,
}

const fn default_msaa_samples() -> u32 {
    1
}

fn is_default_msaa_samples(v: &u32) -> bool {
    *v == default_msaa_samples()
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
            msaa_samples: default_msaa_samples(),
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
            && is_default_msaa_samples(&self.msaa_samples)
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
        if self.msaa_samples != 1 && self.msaa_samples != 4 {
            return Err(render_err(format!(
                "post_fx.msaa_samples = {} must be 1 or 4",
                self.msaa_samples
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
    pub(super) fn validate(&self) -> Result<(), Error> {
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
