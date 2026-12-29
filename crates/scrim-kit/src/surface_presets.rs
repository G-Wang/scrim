//! Pre-validated pure-WGSL [`SurfaceShaderData`] presets with explicit parameter
//! slot layouts and physical units (`#181`).
//!
//! Every preset:
//! - Compiles strictly within Scrim's pure `eval_surface(in: SurfaceInput) -> SurfaceOutput`
//!   contract (zero bindings, textures, globals, `discard`, or downlevel budget increase).
//! - Ships a typed `*Params` builder that validates finite ranges and encodes directly into
//!   `Material::surface_params: [[f32; 4]; 4]` (canonicalized via `canonical_f32`).
//! - Exposes a machine-readable `PARAM_LAYOUT: &[SurfaceParamSlot]` table documenting every
//!   slot, lane, name, physical unit, and valid range so coding agents can inspect and wire
//!   shaders without reading raw WGSL.

use scrim_core::Error;
use scrim_math::bits::canonical_f32;
use scrim_render_ir::{Material, SurfaceShaderData};

#[inline]
fn preset_err(msg: impl Into<String>) -> Error {
    Error::new("E-RENDER", msg)
}

#[inline]
fn c0(x: f32) -> f32 {
    canonical_f32(x)
}

fn check_range(val: f32, lo: f32, hi: f32, label: &str) -> Result<f32, Error> {
    if !val.is_finite() || !(lo..=hi).contains(&val) {
        return Err(preset_err(format!(
            "{label}={val} must be finite in [{lo}, {hi}]"
        )));
    }
    Ok(c0(val))
}

/// Machine-readable documentation for one scalar lane inside `Material::surface_params`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SurfaceParamSlot {
    /// `vec4` slot index (`0..=3` in `in.params[slot]`).
    pub slot: usize,
    /// Component lane (`0=x, 1=y, 2=z, 3=w`).
    pub lane: usize,
    /// Parameter field name.
    pub name: &'static str,
    /// Physical or normalized unit description.
    pub units: &'static str,
    /// Valid closed numeric range.
    pub range: &'static str,
}

// ---------------------------------------------------------------------------
// 1. Wet Stone / Puddles (`WetStoneParams` / `wet_stone_shader`)
// ---------------------------------------------------------------------------

/// Typed parameter layout for [`wet_stone_shader`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WetStoneParams {
    /// Target horizontal puddle coverage fraction (`[0.0, 1.0]`, unitless).
    pub puddle_coverage: f32,
    /// Spatial frequency of procedural puddle basins (`[0.05, 20.0]`, `cycles/m`).
    pub puddle_scale: f32,
    /// Specular roughness inside standing puddles (`[0.04, 0.5]`, unitless).
    pub wet_roughness: f32,
    /// Specular roughness on exposed dry stone (`[0.15, 1.0]`, unitless).
    pub dry_roughness: f32,
    /// Multiplicative albedo darkening on wet stone (`[0.2, 1.0]`, unitless).
    pub wet_darken: f32,
    /// Animated wind-ripple normal perturbation amplitude (`[0.0, 0.15]`, unitless).
    pub ripple_amp: f32,
    /// Wind-ripple angular speed (`[0.0, 20.0]`, `rad/s`).
    pub ripple_speed: f32,
    /// Minimum upward normal `world_normal.y` for pooling (`[0.0, 1.0]`, `cos(theta)`).
    pub slope_dry_threshold: f32,
}

impl Default for WetStoneParams {
    fn default() -> Self {
        Self {
            puddle_coverage: 0.45,
            puddle_scale: 1.2,
            wet_roughness: 0.05,
            dry_roughness: 0.78,
            wet_darken: 0.48,
            ripple_amp: 0.025,
            ripple_speed: 2.4,
            slope_dry_threshold: 0.72,
        }
    }
}

impl WetStoneParams {
    /// Machine-readable `Material::surface_params` slot map and physical units.
    pub const PARAM_LAYOUT: &'static [SurfaceParamSlot] = &[
        SurfaceParamSlot {
            slot: 0,
            lane: 0,
            name: "puddle_coverage",
            units: "fraction",
            range: "0.0..=1.0",
        },
        SurfaceParamSlot {
            slot: 0,
            lane: 1,
            name: "puddle_scale",
            units: "cycles/m",
            range: "0.05..=20.0",
        },
        SurfaceParamSlot {
            slot: 0,
            lane: 2,
            name: "wet_roughness",
            units: "GGX roughness",
            range: "0.04..=0.5",
        },
        SurfaceParamSlot {
            slot: 0,
            lane: 3,
            name: "dry_roughness",
            units: "GGX roughness",
            range: "0.15..=1.0",
        },
        SurfaceParamSlot {
            slot: 1,
            lane: 0,
            name: "wet_darken",
            units: "albedo factor",
            range: "0.2..=1.0",
        },
        SurfaceParamSlot {
            slot: 1,
            lane: 1,
            name: "ripple_amp",
            units: "normal offset",
            range: "0.0..=0.15",
        },
        SurfaceParamSlot {
            slot: 1,
            lane: 2,
            name: "ripple_speed",
            units: "rad/s",
            range: "0.0..=20.0",
        },
        SurfaceParamSlot {
            slot: 1,
            lane: 3,
            name: "slope_dry_threshold",
            units: "cos(theta)",
            range: "0.0..=1.0",
        },
    ];

    /// Validates all parameters and packs them into `Material::surface_params`.
    pub fn to_params(&self) -> Result<[[f32; 4]; 4], Error> {
        let cov = check_range(
            self.puddle_coverage,
            0.0,
            1.0,
            "WetStoneParams::puddle_coverage",
        )?;
        let scale = check_range(
            self.puddle_scale,
            0.05,
            20.0,
            "WetStoneParams::puddle_scale",
        )?;
        let wet_r = check_range(
            self.wet_roughness,
            0.04,
            0.5,
            "WetStoneParams::wet_roughness",
        )?;
        let dry_r = check_range(
            self.dry_roughness,
            0.15,
            1.0,
            "WetStoneParams::dry_roughness",
        )?;
        if wet_r > dry_r {
            return Err(preset_err(format!(
                "WetStoneParams::wet_roughness ({wet_r}) must be <= dry_roughness ({dry_r})"
            )));
        }
        let darken = check_range(self.wet_darken, 0.2, 1.0, "WetStoneParams::wet_darken")?;
        let amp = check_range(self.ripple_amp, 0.0, 0.15, "WetStoneParams::ripple_amp")?;
        let speed = check_range(self.ripple_speed, 0.0, 20.0, "WetStoneParams::ripple_speed")?;
        let slope = check_range(
            self.slope_dry_threshold,
            0.0,
            1.0,
            "WetStoneParams::slope_dry_threshold",
        )?;
        Ok([
            [cov, scale, wet_r, dry_r],
            [darken, amp, speed, slope],
            [0.0; 4],
            [0.0; 4],
        ])
    }

    /// Attaches `shader_key` and validated [`Self::to_params`] onto `material`.
    ///
    /// To receive planar reflections in wet puddles alongside `Frame::planar_reflection`,
    /// also set `material.reflection_strength > 0.0` (for example `1.0`).
    pub fn apply_to_material(
        &self,
        material: Material,
        shader_key: u64,
    ) -> Result<Material, Error> {
        Ok(material.with_surface_shader(shader_key, self.to_params()?))
    }
}

/// Pure-WGSL snippet for wet stone with procedural puddles, wet darkening, and wind ripples.
pub const WET_STONE_WGSL: &str = r#"
fn kit_wet_hash(cell: vec2<f32>) -> f32 {
    let wx = u32(cell.x - floor(cell.x * (1.0 / 4096.0)) * 4096.0);
    let wy = u32(cell.y - floor(cell.y * (1.0 / 4096.0)) * 4096.0);
    var h = wx * 374761393u + wy * 668265263u + 1442695041u;
    h = (h ^ (h >> 13u)) * 1274126177u;
    h = h ^ (h >> 16u);
    return f32(h & 0x00ffffffu) * (1.0 / 16777216.0);
}

fn kit_wet_noise(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    let a = kit_wet_hash(i);
    let b = kit_wet_hash(i + vec2<f32>(1.0, 0.0));
    let c = kit_wet_hash(i + vec2<f32>(0.0, 1.0));
    let d = kit_wet_hash(i + vec2<f32>(1.0, 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

fn eval_surface(in: SurfaceInput) -> SurfaceOutput {
    var out = surface_output_from_input(in);
    let coverage = clamp(in.params[0].x, 0.0, 1.0);
    let scale = max(in.params[0].y, 0.05);
    let wet_rough = clamp(in.params[0].z, 0.04, 0.5);
    let dry_rough = clamp(in.params[0].w, 0.15, 1.0);
    let wet_darken = clamp(in.params[1].x, 0.2, 1.0);
    let ripple_amp = clamp(in.params[1].y, 0.0, 0.15);
    let ripple_speed = in.params[1].z;
    let slope_thresh = clamp(in.params[1].w, 0.0, 1.0);

    let p = in.world_pos.xz * scale;
    let macro_n = kit_wet_noise(p) * 0.65 + kit_wet_noise(p * 2.3 + vec2<f32>(4.1, 1.7)) * 0.35;
    let micro_n = kit_wet_noise(p * 7.5 + vec2<f32>(9.2, 3.4));
    let up_mask = smoothstep(slope_thresh - 0.12, min(slope_thresh + 0.12, 1.0), in.world_normal.y);
    // Remap coverage across the smoothstep transition margin so coverage=0.0 is 100% dry
    // and coverage=1.0 is 100% flooded while maintaining strict edge0 < edge1.
    let threshold = mix(1.22, -0.22, coverage);
    let puddle = smoothstep(threshold - 0.08, threshold + 0.08, macro_n) * up_mask;
    let damp_ring = smoothstep(threshold - 0.20, threshold + 0.02, macro_n) * up_mask;

    let grain = 0.90 + 0.20 * micro_n;
    let dry_albedo = in.base_albedo * grain;
    out.albedo = mix(dry_albedo, dry_albedo * wet_darken, damp_ring);
    let stone_rough = clamp(dry_rough + (micro_n - 0.5) * 0.12, 0.04, 1.0);
    out.roughness = mix(stone_rough, wet_rough, puddle);

    let phase_a = dot(in.world_pos.xz, vec2<f32>(7.5, 4.2)) + in.elapsed_s * ripple_speed;
    let phase_b = dot(in.world_pos.xz, vec2<f32>(-5.1, 8.3)) - in.elapsed_s * ripple_speed * 0.8;
    let rx = (cos(phase_a) * 0.6 + sin(phase_b) * 0.4) * ripple_amp * puddle;
    let rz = (sin(phase_a) * 0.5 + cos(phase_b) * 0.5) * ripple_amp * puddle;
    out.normal_offset = vec3<f32>(rx, 0.0, rz);
    return out;
}
"#;

/// Returns the pre-validated [`SurfaceShaderData`] for [`WetStoneParams`].
#[must_use]
pub fn wet_stone_shader() -> SurfaceShaderData {
    SurfaceShaderData::new(WET_STONE_WGSL).expect("built-in wet_stone WGSL preset must validate")
}

// ---------------------------------------------------------------------------
// 2. Turbulent Water (`TurbulentWaterParams` / `turbulent_water_shader`)
// ---------------------------------------------------------------------------

/// Typed parameter layout for [`turbulent_water_shader`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TurbulentWaterParams {
    /// Primary spatial wave frequency (`[0.05, 25.0]`, `cycles/m`).
    pub wave_scale: f32,
    /// Wave phase speed (`[0.0, 20.0]`, `rad/s`).
    pub wave_speed: f32,
    /// Wave normal perturbation amplitude (`[0.0, 0.35]`, unitless).
    pub normal_strength: f32,
    /// Water surface GGX roughness (`[0.04, 0.5]`, unitless).
    pub roughness: f32,
    /// Deep-water linear RGB tint (`[0.0, 1.0]` per channel).
    pub deep_color: [f32; 3],
    /// Schlick Fresnel grazing exponent (`[1.0, 8.0]`, unitless).
    pub fresnel_power: f32,
    /// Shallow / grazing linear RGB tint (`[0.0, 1.0]` per channel).
    pub shallow_color: [f32; 3],
    /// Crest foam lift strength (`[0.0, 1.0]`, unitless).
    pub foam_strength: f32,
}

impl Default for TurbulentWaterParams {
    fn default() -> Self {
        Self {
            wave_scale: 2.2,
            wave_speed: 3.0,
            normal_strength: 0.14,
            roughness: 0.06,
            deep_color: [0.02, 0.09, 0.14],
            fresnel_power: 4.0,
            shallow_color: [0.08, 0.24, 0.28],
            foam_strength: 0.35,
        }
    }
}

impl TurbulentWaterParams {
    /// Machine-readable `Material::surface_params` slot map and physical units.
    pub const PARAM_LAYOUT: &'static [SurfaceParamSlot] = &[
        SurfaceParamSlot {
            slot: 0,
            lane: 0,
            name: "wave_scale",
            units: "cycles/m",
            range: "0.05..=25.0",
        },
        SurfaceParamSlot {
            slot: 0,
            lane: 1,
            name: "wave_speed",
            units: "rad/s",
            range: "0.0..=20.0",
        },
        SurfaceParamSlot {
            slot: 0,
            lane: 2,
            name: "normal_strength",
            units: "normal offset",
            range: "0.0..=0.35",
        },
        SurfaceParamSlot {
            slot: 0,
            lane: 3,
            name: "roughness",
            units: "GGX roughness",
            range: "0.04..=0.5",
        },
        SurfaceParamSlot {
            slot: 1,
            lane: 0,
            name: "deep_color.r",
            units: "linear RGB",
            range: "0.0..=1.0",
        },
        SurfaceParamSlot {
            slot: 1,
            lane: 1,
            name: "deep_color.g",
            units: "linear RGB",
            range: "0.0..=1.0",
        },
        SurfaceParamSlot {
            slot: 1,
            lane: 2,
            name: "deep_color.b",
            units: "linear RGB",
            range: "0.0..=1.0",
        },
        SurfaceParamSlot {
            slot: 1,
            lane: 3,
            name: "fresnel_power",
            units: "exponent",
            range: "1.0..=8.0",
        },
        SurfaceParamSlot {
            slot: 2,
            lane: 0,
            name: "shallow_color.r",
            units: "linear RGB",
            range: "0.0..=1.0",
        },
        SurfaceParamSlot {
            slot: 2,
            lane: 1,
            name: "shallow_color.g",
            units: "linear RGB",
            range: "0.0..=1.0",
        },
        SurfaceParamSlot {
            slot: 2,
            lane: 2,
            name: "shallow_color.b",
            units: "linear RGB",
            range: "0.0..=1.0",
        },
        SurfaceParamSlot {
            slot: 2,
            lane: 3,
            name: "foam_strength",
            units: "fraction",
            range: "0.0..=1.0",
        },
    ];

    /// Validates all parameters and packs them into `Material::surface_params`.
    pub fn to_params(&self) -> Result<[[f32; 4]; 4], Error> {
        Ok([
            [
                check_range(
                    self.wave_scale,
                    0.05,
                    25.0,
                    "TurbulentWaterParams::wave_scale",
                )?,
                check_range(
                    self.wave_speed,
                    0.0,
                    20.0,
                    "TurbulentWaterParams::wave_speed",
                )?,
                check_range(
                    self.normal_strength,
                    0.0,
                    0.35,
                    "TurbulentWaterParams::normal_strength",
                )?,
                check_range(self.roughness, 0.04, 0.5, "TurbulentWaterParams::roughness")?,
            ],
            [
                check_range(
                    self.deep_color[0],
                    0.0,
                    1.0,
                    "TurbulentWaterParams::deep_color[0]",
                )?,
                check_range(
                    self.deep_color[1],
                    0.0,
                    1.0,
                    "TurbulentWaterParams::deep_color[1]",
                )?,
                check_range(
                    self.deep_color[2],
                    0.0,
                    1.0,
                    "TurbulentWaterParams::deep_color[2]",
                )?,
                check_range(
                    self.fresnel_power,
                    1.0,
                    8.0,
                    "TurbulentWaterParams::fresnel_power",
                )?,
            ],
            [
                check_range(
                    self.shallow_color[0],
                    0.0,
                    1.0,
                    "TurbulentWaterParams::shallow_color[0]",
                )?,
                check_range(
                    self.shallow_color[1],
                    0.0,
                    1.0,
                    "TurbulentWaterParams::shallow_color[1]",
                )?,
                check_range(
                    self.shallow_color[2],
                    0.0,
                    1.0,
                    "TurbulentWaterParams::shallow_color[2]",
                )?,
                check_range(
                    self.foam_strength,
                    0.0,
                    1.0,
                    "TurbulentWaterParams::foam_strength",
                )?,
            ],
            [0.0; 4],
        ])
    }

    /// Attaches `shader_key` and validated [`Self::to_params`] onto `material`.
    ///
    /// To receive planar reflections across the water surface alongside `Frame::planar_reflection`,
    /// also set `material.reflection_strength > 0.0` (for example `1.0`).
    pub fn apply_to_material(
        &self,
        material: Material,
        shader_key: u64,
    ) -> Result<Material, Error> {
        Ok(material.with_surface_shader(shader_key, self.to_params()?))
    }
}

/// Pure-WGSL snippet for animated turbulent water with multi-directional wave normals and crest foam.
pub const TURBULENT_WATER_WGSL: &str = r#"
fn eval_surface(in: SurfaceInput) -> SurfaceOutput {
    var out = surface_output_from_input(in);
    let scale = max(in.params[0].x, 0.05);
    let speed = in.params[0].y;
    let norm_amp = clamp(in.params[0].z, 0.0, 0.35);
    let rough = clamp(in.params[0].w, 0.04, 0.5);
    let deep = in.params[1].xyz;
    let fres_pow = clamp(in.params[1].w, 1.0, 8.0);
    let shallow = in.params[2].xyz;
    let foam_str = clamp(in.params[2].w, 0.0, 1.0);

    let p = in.world_pos.xz * scale;
    let t = in.elapsed_s * speed;
    let w1 = dot(p, vec2<f32>(1.0, 0.45)) + t;
    let w2 = dot(p, vec2<f32>(-0.72, 1.15)) - t * 1.18;
    let w3 = dot(p, vec2<f32>(1.85, -1.40)) + t * 1.55;

    let dx = (cos(w1) * 0.50 - cos(w2) * 0.32 + cos(w3) * 0.18) * norm_amp;
    let dz = (cos(w1) * 0.22 + cos(w2) * 0.48 - cos(w3) * 0.20) * norm_amp;
    out.normal_offset = vec3<f32>(dx, 0.0, dz);

    let crest = clamp((sin(w1) * 0.5 + sin(w2) * 0.35 + sin(w3) * 0.25), 0.0, 1.0);
    let foam = smoothstep(0.62, 0.94, crest) * foam_str;
    let n_dot_v = clamp(dot(normalize(in.world_normal + out.normal_offset), normalize(in.view_dir)), 0.0, 1.0);
    let fresnel = select(0.0, pow(max(1.0 - n_dot_v, 1e-6), fres_pow), n_dot_v < 1.0);
    let water_col = mix(deep, shallow, clamp(fresnel * 0.75 + crest * 0.25, 0.0, 1.0));
    out.albedo = mix(water_col, vec3<f32>(0.85, 0.90, 0.92), foam);
    out.roughness = mix(rough, 0.48, foam);
    out.metallic = 0.0;
    return out;
}
"#;

/// Returns the pre-validated [`SurfaceShaderData`] for [`TurbulentWaterParams`].
#[must_use]
pub fn turbulent_water_shader() -> SurfaceShaderData {
    SurfaceShaderData::new(TURBULENT_WATER_WGSL)
        .expect("built-in turbulent_water WGSL preset must validate")
}

// ---------------------------------------------------------------------------
// 3. Brushed Metal (`BrushedMetalParams` / `brushed_metal_shader`)
// ---------------------------------------------------------------------------

/// Typed parameter layout for [`brushed_metal_shader`].
///
/// **Coordinate-space contract:** Streaks sample object-space `local_pos.xz` (planar
/// top/bottom faces) and emit `normal_offset` in world space because `SurfaceInput`
/// intentionally omits per-instance tangent bases; best suited for horizontal or
/// yaw-aligned metal panels and plates.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BrushedMetalParams {
    /// Fine linear brush-grain frequency (`[2.0, 200.0]`, `cycles/m`).
    pub grain_freq: f32,
    /// Roughness modulation amplitude across brush streaks (`[0.0, 0.3]`, unitless).
    pub grain_contrast: f32,
    /// Mean GGX surface roughness (`[0.04, 0.9]`, unitless).
    pub base_roughness: f32,
    /// Metallic factor (`[0.0, 1.0]`, unitless).
    pub metallic: f32,
    /// Micro-streak normal perturbation amplitude (`[0.0, 0.15]`, unitless).
    pub streak_normal_amp: f32,
    /// Brush orientation angle in local XZ / UV plane (`[-pi, pi]`, `rad`).
    pub axis_angle_rad: f32,
    /// Edge/micro-wear brightening & roughness lift (`[0.0, 1.0]`, unitless).
    pub wear_amount: f32,
}

impl Default for BrushedMetalParams {
    fn default() -> Self {
        Self {
            grain_freq: 48.0,
            grain_contrast: 0.11,
            base_roughness: 0.26,
            metallic: 0.95,
            streak_normal_amp: 0.04,
            axis_angle_rad: 0.0,
            wear_amount: 0.15,
        }
    }
}

impl BrushedMetalParams {
    /// Machine-readable `Material::surface_params` slot map and physical units.
    pub const PARAM_LAYOUT: &'static [SurfaceParamSlot] = &[
        SurfaceParamSlot {
            slot: 0,
            lane: 0,
            name: "grain_freq",
            units: "cycles/m",
            range: "2.0..=200.0",
        },
        SurfaceParamSlot {
            slot: 0,
            lane: 1,
            name: "grain_contrast",
            units: "roughness delta",
            range: "0.0..=0.3",
        },
        SurfaceParamSlot {
            slot: 0,
            lane: 2,
            name: "base_roughness",
            units: "GGX roughness",
            range: "0.04..=0.9",
        },
        SurfaceParamSlot {
            slot: 0,
            lane: 3,
            name: "metallic",
            units: "fraction",
            range: "0.0..=1.0",
        },
        SurfaceParamSlot {
            slot: 1,
            lane: 0,
            name: "streak_normal_amp",
            units: "normal offset",
            range: "0.0..=0.15",
        },
        SurfaceParamSlot {
            slot: 1,
            lane: 1,
            name: "axis_angle_rad",
            units: "rad",
            range: "-pi..=pi",
        },
        SurfaceParamSlot {
            slot: 1,
            lane: 2,
            name: "wear_amount",
            units: "fraction",
            range: "0.0..=1.0",
        },
    ];

    /// Validates all parameters and packs them into `Material::surface_params`.
    pub fn to_params(&self) -> Result<[[f32; 4]; 4], Error> {
        Ok([
            [
                check_range(
                    self.grain_freq,
                    2.0,
                    200.0,
                    "BrushedMetalParams::grain_freq",
                )?,
                check_range(
                    self.grain_contrast,
                    0.0,
                    0.3,
                    "BrushedMetalParams::grain_contrast",
                )?,
                check_range(
                    self.base_roughness,
                    0.04,
                    0.9,
                    "BrushedMetalParams::base_roughness",
                )?,
                check_range(self.metallic, 0.0, 1.0, "BrushedMetalParams::metallic")?,
            ],
            [
                check_range(
                    self.streak_normal_amp,
                    0.0,
                    0.15,
                    "BrushedMetalParams::streak_normal_amp",
                )?,
                check_range(
                    self.axis_angle_rad,
                    -std::f32::consts::PI,
                    std::f32::consts::PI,
                    "BrushedMetalParams::axis_angle_rad",
                )?,
                check_range(
                    self.wear_amount,
                    0.0,
                    1.0,
                    "BrushedMetalParams::wear_amount",
                )?,
                0.0,
            ],
            [0.0; 4],
            [0.0; 4],
        ])
    }

    /// Attaches `shader_key` and validated [`Self::to_params`] onto `material`.
    pub fn apply_to_material(
        &self,
        material: Material,
        shader_key: u64,
    ) -> Result<Material, Error> {
        Ok(material.with_surface_shader(shader_key, self.to_params()?))
    }
}

/// Pure-WGSL snippet for directional brushed metal with fine anisotropic-style grain streaks.
pub const BRUSHED_METAL_WGSL: &str = r#"
fn eval_surface(in: SurfaceInput) -> SurfaceOutput {
    var out = surface_output_from_input(in);
    let freq = max(in.params[0].x, 2.0);
    let contrast = clamp(in.params[0].y, 0.0, 0.3);
    let base_r = clamp(in.params[0].z, 0.04, 0.9);
    let metal = clamp(in.params[0].w, 0.0, 1.0);
    let norm_amp = clamp(in.params[1].x, 0.0, 0.15);
    let angle = in.params[1].y;
    let wear = clamp(in.params[1].z, 0.0, 1.0);

    let ca = cos(angle);
    let sa = sin(angle);
    let p = vec2<f32>(
        in.local_pos.x * ca - in.local_pos.z * sa,
        in.local_pos.x * sa + in.local_pos.z * ca,
    );
    // Elongate along brush axis `p.x`, sample fine streaks across `p.y`.
    let band_a = sin(p.y * freq + sin(p.x * freq * 0.08) * 1.3);
    let band_b = sin(p.y * freq * 2.13 + p.x * 1.7 + 1.1);
    let streak = band_a * 0.65 + band_b * 0.35;

    let wear_wave = 0.5 + 0.5 * sin(in.local_pos.x * 5.3 + in.local_pos.y * 7.1 + in.local_pos.z * 4.7);
    let wear_mask = smoothstep(0.65, 0.95, wear_wave) * wear;

    out.albedo = clamp(in.base_albedo * (0.94 + 0.06 * streak + 0.08 * wear_mask), vec3<f32>(0.0), vec3<f32>(1.0));
    out.roughness = clamp(base_r + streak * contrast + wear_mask * 0.18, 0.04, 1.0);
    out.metallic = metal;
    out.normal_offset = vec3<f32>(-sa * streak * norm_amp, 0.0, ca * streak * norm_amp);
    return out;
}
"#;

/// Returns the pre-validated [`SurfaceShaderData`] for [`BrushedMetalParams`].
#[must_use]
pub fn brushed_metal_shader() -> SurfaceShaderData {
    SurfaceShaderData::new(BRUSHED_METAL_WGSL)
        .expect("built-in brushed_metal WGSL preset must validate")
}

// ---------------------------------------------------------------------------
// 4. Forge Glow / Ember Core (`ForgeGlowParams` / `forge_glow_shader`)
// ---------------------------------------------------------------------------

/// Typed parameter layout for [`forge_glow_shader`], tuned so the incandescent core,
/// warm mid-body, and dark char crust stay distinctly legible under AgX tone mapping,
/// HDR bloom, and planar reflections.
///
/// The radial heat profile is evaluated in object-local `XY` around `(0, 0)` with
/// outer radius `core_radius_m` (default `0.87 m`), modulated by 3D thermal veins.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ForgeGlowParams {
    /// Peak HDR linear radiance of the hot core (`[0.0, 50.0]`, HDR linear radiance).
    pub core_intensity: f32,
    /// Spatial frequency of slag/char crust veins (`[0.2, 20.0]`, `cycles/m`).
    pub crust_scale: f32,
    /// Subtle thermal breathing frequency (`[0.0, 10.0]`, `Hz`).
    pub pulse_hz: f32,
    /// Normalized heat threshold separating crust from hot core (`[0.1, 0.9]`, unitless).
    pub core_threshold: f32,
    /// Hot-core chromaticity tint (`[0.0, 1.0]` linear RGB, default warm yellow-white).
    pub core_color: [f32; 3],
    /// Char/slag crust GGX roughness (`[0.04, 1.0]`, unitless).
    pub crust_roughness: f32,
    /// Mid-ember chromaticity tint (`[0.0, 1.0]` linear RGB, default deep orange-red).
    pub mid_color: [f32; 3],
    /// Fractional pulse modulation depth (`[0.0, 0.5]`, unitless).
    pub pulse_depth: f32,
    /// Object-local `XY` outer radius where radial core heat falls to zero (`[0.05, 50.0]`, `m`).
    pub core_radius_m: f32,
}

impl Default for ForgeGlowParams {
    fn default() -> Self {
        Self {
            core_intensity: 7.5,
            crust_scale: 2.5,
            pulse_hz: 0.65,
            core_threshold: 0.52,
            core_color: [1.0, 0.88, 0.55],
            crust_roughness: 0.88,
            mid_color: [1.0, 0.24, 0.03],
            pulse_depth: 0.14,
            core_radius_m: 0.87,
        }
    }
}

impl ForgeGlowParams {
    /// Machine-readable `Material::surface_params` slot map and physical units.
    pub const PARAM_LAYOUT: &'static [SurfaceParamSlot] = &[
        SurfaceParamSlot {
            slot: 0,
            lane: 0,
            name: "core_intensity",
            units: "HDR radiance",
            range: "0.0..=50.0",
        },
        SurfaceParamSlot {
            slot: 0,
            lane: 1,
            name: "crust_scale",
            units: "cycles/m",
            range: "0.2..=20.0",
        },
        SurfaceParamSlot {
            slot: 0,
            lane: 2,
            name: "pulse_hz",
            units: "Hz",
            range: "0.0..=10.0",
        },
        SurfaceParamSlot {
            slot: 0,
            lane: 3,
            name: "core_threshold",
            units: "heat fraction",
            range: "0.1..=0.9",
        },
        SurfaceParamSlot {
            slot: 1,
            lane: 0,
            name: "core_color.r",
            units: "linear RGB",
            range: "0.0..=1.0",
        },
        SurfaceParamSlot {
            slot: 1,
            lane: 1,
            name: "core_color.g",
            units: "linear RGB",
            range: "0.0..=1.0",
        },
        SurfaceParamSlot {
            slot: 1,
            lane: 2,
            name: "core_color.b",
            units: "linear RGB",
            range: "0.0..=1.0",
        },
        SurfaceParamSlot {
            slot: 1,
            lane: 3,
            name: "crust_roughness",
            units: "GGX roughness",
            range: "0.04..=1.0",
        },
        SurfaceParamSlot {
            slot: 2,
            lane: 0,
            name: "mid_color.r",
            units: "linear RGB",
            range: "0.0..=1.0",
        },
        SurfaceParamSlot {
            slot: 2,
            lane: 1,
            name: "mid_color.g",
            units: "linear RGB",
            range: "0.0..=1.0",
        },
        SurfaceParamSlot {
            slot: 2,
            lane: 2,
            name: "mid_color.b",
            units: "linear RGB",
            range: "0.0..=1.0",
        },
        SurfaceParamSlot {
            slot: 2,
            lane: 3,
            name: "pulse_depth",
            units: "fraction",
            range: "0.0..=0.5",
        },
        SurfaceParamSlot {
            slot: 3,
            lane: 0,
            name: "core_radius_m",
            units: "m",
            range: "0.05..=50.0",
        },
    ];

    /// Validates all parameters and packs them into `Material::surface_params`.
    pub fn to_params(&self) -> Result<[[f32; 4]; 4], Error> {
        Ok([
            [
                check_range(
                    self.core_intensity,
                    0.0,
                    50.0,
                    "ForgeGlowParams::core_intensity",
                )?,
                check_range(self.crust_scale, 0.2, 20.0, "ForgeGlowParams::crust_scale")?,
                check_range(self.pulse_hz, 0.0, 10.0, "ForgeGlowParams::pulse_hz")?,
                check_range(
                    self.core_threshold,
                    0.1,
                    0.9,
                    "ForgeGlowParams::core_threshold",
                )?,
            ],
            [
                check_range(
                    self.core_color[0],
                    0.0,
                    1.0,
                    "ForgeGlowParams::core_color[0]",
                )?,
                check_range(
                    self.core_color[1],
                    0.0,
                    1.0,
                    "ForgeGlowParams::core_color[1]",
                )?,
                check_range(
                    self.core_color[2],
                    0.0,
                    1.0,
                    "ForgeGlowParams::core_color[2]",
                )?,
                check_range(
                    self.crust_roughness,
                    0.04,
                    1.0,
                    "ForgeGlowParams::crust_roughness",
                )?,
            ],
            [
                check_range(self.mid_color[0], 0.0, 1.0, "ForgeGlowParams::mid_color[0]")?,
                check_range(self.mid_color[1], 0.0, 1.0, "ForgeGlowParams::mid_color[1]")?,
                check_range(self.mid_color[2], 0.0, 1.0, "ForgeGlowParams::mid_color[2]")?,
                check_range(self.pulse_depth, 0.0, 0.5, "ForgeGlowParams::pulse_depth")?,
            ],
            [
                check_range(
                    self.core_radius_m,
                    0.05,
                    50.0,
                    "ForgeGlowParams::core_radius_m",
                )?,
                0.0,
                0.0,
                0.0,
            ],
        ])
    }

    /// Attaches `shader_key` and validated [`Self::to_params`] onto `material`.
    pub fn apply_to_material(
        &self,
        material: Material,
        shader_key: u64,
    ) -> Result<Material, Error> {
        Ok(material.with_surface_shader(shader_key, self.to_params()?))
    }
}

/// Pure-WGSL snippet for an incandescent forge core with mid-ember falloff and dark slag crust.
///
/// Uses object-local `XY` radial falloff scaled by `ForgeGlowParams::core_radius_m` combined
/// with low-frequency thermal veins so the hot core remains clearly distinct from mid-ember
/// and char crust under AgX tone mapping and bloom.
pub const FORGE_GLOW_WGSL: &str = r#"
fn eval_surface(in: SurfaceInput) -> SurfaceOutput {
    var out = surface_output_from_input(in);
    let intensity = max(in.params[0].x, 0.0);
    let scale = max(in.params[0].y, 0.2);
    let pulse_hz = max(in.params[0].z, 0.0);
    let core_thresh = clamp(in.params[0].w, 0.1, 0.9);
    let core_col = in.params[1].xyz;
    let crust_rough = clamp(in.params[1].w, 0.04, 1.0);
    let mid_col = in.params[2].xyz;
    let pulse_depth = clamp(in.params[2].w, 0.0, 0.5);
    let inv_radius = 1.0 / max(in.params[3].x, 0.05);

    // Radial heat profile in object-local XY (`0` at center, falls off by `core_radius_m`) modulated by veins.
    let radial = clamp(1.0 - length(in.local_pos.xy) * inv_radius, 0.0, 1.0);
    let vein = 0.5 + 0.5 * (
        sin(in.local_pos.x * scale * 2.1 + in.local_pos.y * scale * 1.3 + in.elapsed_s * 1.2) * 0.55
        + cos(in.local_pos.y * scale * 2.7 - in.local_pos.z * scale * 1.9 - in.elapsed_s * 0.9) * 0.45
    );
    let heat = clamp(radial * 0.78 + vein * 0.22, 0.0, 1.0);

    let mid_mask = smoothstep(max(core_thresh - 0.30, 0.0), core_thresh + 0.08, heat);
    let core_mask = smoothstep(core_thresh, min(core_thresh + 0.30, 1.0), heat);
    let pulse = 1.0 + sin(in.elapsed_s * pulse_hz * 6.2831853) * pulse_depth;

    let emit_col = mix(mid_col * 0.35, core_col, core_mask);
    out.emissive = emit_col * (mid_mask * intensity * pulse * (0.22 + 0.78 * core_mask));
    out.albedo = mix(in.base_albedo * 0.18, in.base_albedo * 0.45, mid_mask);
    out.roughness = mix(crust_rough, 0.35, core_mask);
    out.metallic = 0.0;
    return out;
}
"#;

/// Returns the pre-validated [`SurfaceShaderData`] for [`ForgeGlowParams`].
#[must_use]
pub fn forge_glow_shader() -> SurfaceShaderData {
    SurfaceShaderData::new(FORGE_GLOW_WGSL).expect("built-in forge_glow WGSL preset must validate")
}
