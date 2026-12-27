//! Viscoelastic soft-pad contact mechanics (Hertz + Hunt–Crossley + Ciocarlie
//! elliptic limit surface + volume-preserving lateral pulp bulge), 1D Hill-type
//! musculotendon unit (MTU) equilibrium solver, and Layer 4 contact-driven
//! shading channels (`scrim-anim::retarget::soft_pad`).
//!
//! Designed strictly as a pure, stateless Layer 3a mechanics module:
//! - Consumes [`PadContactDiagnostic`] directly from [`crate::retarget::contact`]
//!   and emits plain value structs ([`SoftPadEvalOutput`], [`HillMuscleEval`],
//!   [`ContactShadingChannels`]) for Layer 3b skinning and Layer 4 shading with
//!   zero Cargo coupling to `scrim-render` or `scrim-physics`.
//! - `#![forbid(unsafe_code)]`, zero `HashMap`/`HashSet`, zero mutable globals,
//!   100% deterministic `scrim-math::dmath` + scalar IEEE-754 `f64` arithmetic
//!   (`x86_64 == arm64 == macos-arm64 == windows-x86_64`, `dev == release`).
//! - Stateless across timeline seeking and `Sim::snapshot`/`restore`: velocity-
//!   dependent terms (`delta_dot`, `fiber_velocity_norm`) are either quasi-static
//!   (`0.0`) or pure functional backward differences evaluated via
//!   [`evaluate_soft_pad_clip_step`].

use std::f64::consts::{LN_2, PI, SQRT_2};

use scrim_core::Error;
use scrim_math::bits::canonical_f64;
use scrim_math::dmath::{self, clamp_f64, max_f64, min_f64};
use scrim_math::glam::Vec3;

use crate::anim_err;
use crate::retarget::contact::PadContactDiagnostic;
use crate::skeleton::ModelPose;
use crate::types::{MAX_ANIM_COORD, canon_f32, canon_vec3, vec3_in_range};

/// Maximum soft pads evaluated in one batch call.
pub const MAX_SOFT_PADS: usize = 64;

/// Maximum 1D Hill musculotendon units evaluated in one batch call.
pub const MAX_MUSCLES: usize = 64;

/// Maximum via points defining one 1D Hill muscle polyline path.
pub const MAX_VIA_POINTS: usize = 16;

/// Maximum Newton–bisection iterations allowed for [`solve_hill_mtu_equilibrium`].
pub const MAX_HILL_ITERS: u32 = 32;

/// Bisection iterations solving the implicit Hunt–Crossley restitution equation
/// `ln((1 + β) / (1 - e β)) - (1 + e) β = 0` in `u = 1 - e β` coordinates at material
/// construction (machine-precision `β`, `|h(β)| <= 1e-7` even at the `e = 0.05` floor).
pub const HC_BISECTION_ITERS: u32 = 56;

/// Minimum restitution floor (`e_eff >= 0.05`) used when solving the exact implicit
/// Hunt–Crossley damping relation, because exact `e = 0.0` requires infinite damping.
pub const HC_MIN_RESTITUTION_FLOOR: f64 = 0.05;

/// Maximum allowed sine of fiber pennation angle (`sin(84°) ≈ 0.99452`), preventing
/// singular `cos(α) -> 0` collapse when a pennated fiber shortens sharply.
pub const HILL_MAX_PENNATION_SIN: f64 = 0.994_521_895_368_273_3;

/// Maximum allowed rest pennation angle (`80°` in radians).
pub const HILL_MAX_REST_PENNATION_RAD: f32 = 1.396_263_4;

/// Maximum force (`N`) / torque (`N·m`) magnitude accepted on soft-pad inputs.
const MAX_PAD_LOAD: f32 = 1e9;

/// Maximum closing / separation speed (`m/s`) accepted on soft-pad inputs.
const MAX_PAD_SPEED: f32 = 1e4;

/// Maximum normalized fiber velocity (`|v / v_max|`) accepted by Hill MTU solver.
const MAX_HILL_VEL_NORM: f32 = 10.0;

#[inline]
fn v3_f64(v: Vec3) -> [f64; 3] {
    [f64::from(v.x), f64::from(v.y), f64::from(v.z)]
}

#[inline]
fn f64_to_v3(v: [f64; 3]) -> Vec3 {
    canon_vec3(Vec3::new(v[0] as f32, v[1] as f32, v[2] as f32))
}

#[inline]
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    (a[0] * b[0] + a[1] * b[1]) + a[2] * b[2]
}

#[inline]
fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn scale3(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

#[inline]
fn len3(a: [f64; 3]) -> f64 {
    dot3(a, a).sqrt()
}

#[inline]
fn normalize3_or(a: [f64; 3], fallback: [f64; 3]) -> [f64; 3] {
    let l = len3(a);
    if l > 1e-12 && l.is_finite() {
        [a[0] / l, a[1] / l, a[2] / l]
    } else {
        fallback
    }
}

/// Bit-exact scalar IEEE-754 `f64` natural logarithm for strictly positive finite `x`.
///
/// Uses exponent/mantissa range reduction onto `[√0.5, √2]` followed by the odd-power
/// hyperbolic-arctangent series `2 z Σ_{k=0}^{9} z^{2k} / (2k + 1)` with `|z| <= 0.1716`,
/// achieving `< 5e-16` relative accuracy across all 4 OS/arch targets with zero `libm` calls.
fn ln_f64_pos(x: f64) -> f64 {
    debug_assert!(x.is_finite() && x > 0.0);
    let mut scaled = x;
    let mut k: i32 = 0;
    // Normalize subnormals up by 2^54 so exponent bits are in normal range.
    if scaled < f64::MIN_POSITIVE {
        scaled *= (1u64 << 54) as f64;
        k -= 54;
    }
    let bits = scaled.to_bits();
    let exp_bits = ((bits >> 52) & 0x7ff) as i32;
    k += exp_bits - 1023;
    let mut m = f64::from_bits((bits & 0x000f_ffff_ffff_ffff) | (1023u64 << 52));
    if m >= SQRT_2 {
        m *= 0.5;
        k += 1;
    }
    let z = (m - 1.0) / (m + 1.0);
    let z2 = z * z;
    // Fixed-order Horner evaluation of 1 + z^2/3 + z^4/5 + ... + z^18/19 (no FMA).
    let mut poly = 1.0 / 19.0;
    poly = poly * z2 + 1.0 / 17.0;
    poly = poly * z2 + 1.0 / 15.0;
    poly = poly * z2 + 1.0 / 13.0;
    poly = poly * z2 + 1.0 / 11.0;
    poly = poly * z2 + 1.0 / 9.0;
    poly = poly * z2 + 1.0 / 7.0;
    poly = poly * z2 + 1.0 / 5.0;
    poly = poly * z2 + 1.0 / 3.0;
    poly = poly * z2 + 1.0;
    (f64::from(k) * LN_2) + (2.0 * z * poly)
}

/// Solves the exact implicit Hunt–Crossley restitution relation
/// `h(β) = ln((1 + β) / (1 - e β)) - (1 + e) β = 0` for `β = α_HC * v_0 > 0`.
///
/// Parametrizes in `u = 1 - e β ∈ (0, e]` (`β = (1 - u) / e`), where `h(u)` increases
/// monotonically from a negative value at `u = e` (`β_min = (1 - e) / e`) to `+∞` as
/// `u -> 0+`, avoiding catastrophic cancellation near `1 - e β -> 0` for small `e`.
fn solve_hunt_crossley_beta(restitution: f64) -> f64 {
    if restitution >= 1.0 {
        return 0.0;
    }
    let e = max_f64(restitution, HC_MIN_RESTITUTION_FLOOR);
    let eval_h_u = |u: f64| -> f64 {
        let beta = (1.0 - u) / e;
        ln_f64_pos((1.0 + beta) / u) - (1.0 + e) * beta
    };
    let mut u_hi = e;
    let mut u_lo = 0.1 * e;
    for _ in 0..48 {
        if eval_h_u(u_lo) > 0.0 {
            break;
        }
        u_hi = u_lo;
        u_lo *= 0.25;
    }
    for _ in 0..HC_BISECTION_ITERS {
        let mid = 0.5 * (u_lo + u_hi);
        if eval_h_u(mid) > 0.0 {
            u_lo = mid;
        } else {
            u_hi = mid;
        }
    }
    let u = 0.5 * (u_lo + u_hi);
    (1.0 - u) / e
}

/// Validated viscoelastic soft-pad constitutive material parameters (Hertz + Hunt–Crossley
/// + rigid dorsal backing + volume-preserving lateral pulp bulge).
///
/// Construct via [`SoftPadMaterial::new`], [`SoftPadMaterial::fingertip_default`], or
/// [`SoftPadMaterial::palm_default`]; all parameters and precomputed Hunt–Crossley damping
/// (`alpha_hc`) are validated at construction time.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SoftPadMaterial {
    e1_pa: f32,
    nu1: f32,
    e2_pa: f32,
    nu2: f32,
    pad_radius: f32,
    pad_thickness: f32,
    restitution: f32,
    ref_impact_speed: f32,
    dorsal_backing_stiffness: f32,
    bulge_poisson_ratio: f32,
    min_prop_radius: f32,
    max_effective_radius_scale: f32,
    blanch_pressure_ref_pa: f32,
    effective_modulus_pa: f64,
    alpha_hc_s_per_m: f64,
}

/// Parameter descriptor for constructing a validated [`SoftPadMaterial`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SoftPadMaterialSpec {
    /// Pad elastic Young's modulus `E_1` (`Pa`, `> 0.0`, e.g., `60_000.0` Pa human fingertip).
    pub e1_pa: f32,
    /// Pad Poisson's ratio `ν_1 ∈ [0.0, 0.5]` (e.g., `0.48` nearly incompressible pulp).
    pub nu1: f32,
    /// Contacting prop Young's modulus `E_2` (`Pa`, `> 0.0`, e.g., `1e9` rigid wood/metal).
    pub e2_pa: f32,
    /// Contacting prop Poisson's ratio `ν_2 ∈ [0.0, 0.5]` (e.g., `0.3`).
    pub nu2: f32,
    /// Unloaded pad surface curvature radius `R_1` (`m`, `> 1e-6`, e.g., `0.008` fingertip).
    pub pad_radius: f32,
    /// Soft tissue thickness above rigid bone/nail backing `h_pad` (`m`, `> 1e-6`, e.g., `0.004`).
    pub pad_thickness: f32,
    /// Coefficient of restitution `e ∈ [0.0, 1.0]` (`1.0` = lossless Hertz; `< 0.05` floored to `0.05`).
    pub restitution: f32,
    /// Characteristic closing speed `v_0` (`m/s`, `> 1e-6`, default `0.5`) calibrating `α_HC`.
    pub ref_impact_speed: f32,
    /// Dimensionless smooth dorsal-backing stiffening factor (`>= 0.0`, default `8.0`) as `δ -> h_pad`.
    pub dorsal_backing_stiffness: f32,
    /// Lateral bulge Poisson ratio `ν_b ∈ [0.0, 0.5]` (`V_bulge = 2 ν_b V_indent`, default `0.48`).
    pub bulge_poisson_ratio: f32,
    /// Minimum prop curvature radius floor (`m`, `> 1e-6`, default `1e-3`) guarding sharp box edges/rims.
    pub min_prop_radius: f32,
    /// Maximum concave effective-radius multiplier `R_eff <= scale * R_1` (`>= 1.0`, default `10.0`).
    pub max_effective_radius_scale: f32,
    /// Reference peak contact pressure (`Pa`, `> 0.0`, default `120_000.0`) mapping to full blanching `1.0`.
    pub blanch_pressure_ref_pa: f32,
}

impl Default for SoftPadMaterialSpec {
    fn default() -> Self {
        Self {
            e1_pa: 60_000.0,
            nu1: 0.48,
            e2_pa: 1.0e9,
            nu2: 0.30,
            pad_radius: 0.008,
            pad_thickness: 0.004,
            restitution: 0.70,
            ref_impact_speed: 0.50,
            dorsal_backing_stiffness: 8.0,
            bulge_poisson_ratio: 0.48,
            min_prop_radius: 1.0e-3,
            max_effective_radius_scale: 10.0,
            blanch_pressure_ref_pa: 120_000.0,
        }
    }
}

impl SoftPadMaterial {
    /// Validates all constitutive parameters and precomputes the effective Hertz modulus `E*`
    /// and exact implicit Hunt–Crossley damping factor `α_HC`.
    pub fn new(spec: SoftPadMaterialSpec) -> Result<Self, Error> {
        if !spec.e1_pa.is_finite() || spec.e1_pa <= 0.0 || spec.e1_pa > 1.0e14 {
            return Err(anim_err(format!(
                "SoftPadMaterial: e1_pa={} must be finite and in (0, 1e14]",
                spec.e1_pa
            )));
        }
        if !spec.e2_pa.is_finite() || spec.e2_pa <= 0.0 || spec.e2_pa > 1.0e14 {
            return Err(anim_err(format!(
                "SoftPadMaterial: e2_pa={} must be finite and in (0, 1e14]",
                spec.e2_pa
            )));
        }
        if !spec.nu1.is_finite() || !(0.0..=0.5).contains(&spec.nu1) {
            return Err(anim_err(format!(
                "SoftPadMaterial: nu1={} must be finite and in [0.0, 0.5]",
                spec.nu1
            )));
        }
        if !spec.nu2.is_finite() || !(0.0..=0.5).contains(&spec.nu2) {
            return Err(anim_err(format!(
                "SoftPadMaterial: nu2={} must be finite and in [0.0, 0.5]",
                spec.nu2
            )));
        }
        if !spec.pad_radius.is_finite()
            || spec.pad_radius <= 1.0e-6
            || spec.pad_radius > MAX_ANIM_COORD
        {
            return Err(anim_err(format!(
                "SoftPadMaterial: pad_radius={} must be finite and in (1e-6, {MAX_ANIM_COORD}]",
                spec.pad_radius
            )));
        }
        if !spec.pad_thickness.is_finite()
            || spec.pad_thickness <= 1.0e-6
            || spec.pad_thickness > MAX_ANIM_COORD
        {
            return Err(anim_err(format!(
                "SoftPadMaterial: pad_thickness={} must be finite and in (1e-6, {MAX_ANIM_COORD}]",
                spec.pad_thickness
            )));
        }
        if !spec.restitution.is_finite() || !(0.0..=1.0).contains(&spec.restitution) {
            return Err(anim_err(format!(
                "SoftPadMaterial: restitution={} must be finite and in [0.0, 1.0]",
                spec.restitution
            )));
        }
        if !spec.ref_impact_speed.is_finite()
            || spec.ref_impact_speed <= 1.0e-6
            || spec.ref_impact_speed > MAX_PAD_SPEED
        {
            return Err(anim_err(format!(
                "SoftPadMaterial: ref_impact_speed={} must be finite and in (1e-6, {MAX_PAD_SPEED}]",
                spec.ref_impact_speed
            )));
        }
        if !spec.dorsal_backing_stiffness.is_finite()
            || spec.dorsal_backing_stiffness < 0.0
            || spec.dorsal_backing_stiffness > 1.0e4
        {
            return Err(anim_err(format!(
                "SoftPadMaterial: dorsal_backing_stiffness={} must be finite and in [0.0, 1e4]",
                spec.dorsal_backing_stiffness
            )));
        }
        if !spec.bulge_poisson_ratio.is_finite() || !(0.0..=0.5).contains(&spec.bulge_poisson_ratio)
        {
            return Err(anim_err(format!(
                "SoftPadMaterial: bulge_poisson_ratio={} must be finite and in [0.0, 0.5]",
                spec.bulge_poisson_ratio
            )));
        }
        if !spec.min_prop_radius.is_finite()
            || spec.min_prop_radius <= 1.0e-6
            || spec.min_prop_radius > MAX_ANIM_COORD
        {
            return Err(anim_err(format!(
                "SoftPadMaterial: min_prop_radius={} must be finite and in (1e-6, {MAX_ANIM_COORD}]",
                spec.min_prop_radius
            )));
        }
        if !spec.max_effective_radius_scale.is_finite()
            || spec.max_effective_radius_scale < 1.0
            || spec.max_effective_radius_scale > 1.0e4
        {
            return Err(anim_err(format!(
                "SoftPadMaterial: max_effective_radius_scale={} must be finite and in [1.0, 1e4]",
                spec.max_effective_radius_scale
            )));
        }
        if !spec.blanch_pressure_ref_pa.is_finite()
            || spec.blanch_pressure_ref_pa <= 0.0
            || spec.blanch_pressure_ref_pa > 1.0e14
        {
            return Err(anim_err(format!(
                "SoftPadMaterial: blanch_pressure_ref_pa={} must be finite and in (0, 1e14]",
                spec.blanch_pressure_ref_pa
            )));
        }

        let e1 = f64::from(spec.e1_pa);
        let n1 = f64::from(spec.nu1);
        let e2 = f64::from(spec.e2_pa);
        let n2 = f64::from(spec.nu2);
        let inv_e_star = (1.0 - n1 * n1) / e1 + (1.0 - n2 * n2) / e2;
        if !inv_e_star.is_finite() || inv_e_star <= 0.0 {
            return Err(anim_err(
                "SoftPadMaterial: effective compliance 1/E* is non-positive or non-finite",
            ));
        }
        let effective_modulus_pa = canonical_f64(1.0 / inv_e_star);
        let beta = solve_hunt_crossley_beta(f64::from(spec.restitution));
        let alpha_hc_s_per_m = canonical_f64(beta / f64::from(spec.ref_impact_speed));
        if !effective_modulus_pa.is_finite() || !alpha_hc_s_per_m.is_finite() {
            return Err(anim_err(
                "SoftPadMaterial: derived E* or alpha_hc overflowed f64",
            ));
        }

        Ok(Self {
            e1_pa: canon_f32(spec.e1_pa),
            nu1: canon_f32(spec.nu1),
            e2_pa: canon_f32(spec.e2_pa),
            nu2: canon_f32(spec.nu2),
            pad_radius: canon_f32(spec.pad_radius),
            pad_thickness: canon_f32(spec.pad_thickness),
            restitution: canon_f32(spec.restitution),
            ref_impact_speed: canon_f32(spec.ref_impact_speed),
            dorsal_backing_stiffness: canon_f32(spec.dorsal_backing_stiffness),
            bulge_poisson_ratio: canon_f32(spec.bulge_poisson_ratio),
            min_prop_radius: canon_f32(spec.min_prop_radius),
            max_effective_radius_scale: canon_f32(spec.max_effective_radius_scale),
            blanch_pressure_ref_pa: canon_f32(spec.blanch_pressure_ref_pa),
            effective_modulus_pa,
            alpha_hc_s_per_m,
        })
    }

    /// Biomechanically calibrated default fingertip pulp material
    /// (`E_1 = 60 kPa`, `ν_1 = 0.48`, `R_1 = 8 mm`, `h_pad = 4 mm`, `e = 0.7`).
    pub fn fingertip_default() -> Self {
        Self::new(SoftPadMaterialSpec::default()).expect("valid fingertip default")
    }

    /// Biomechanically calibrated default palm/thenar pad material
    /// (`E_1 = 45 kPa`, `ν_1 = 0.48`, `R_1 = 25 mm`, `h_pad = 8 mm`, `e = 0.65`).
    pub fn palm_default() -> Self {
        Self::new(SoftPadMaterialSpec {
            e1_pa: 45_000.0,
            pad_radius: 0.025,
            pad_thickness: 0.008,
            restitution: 0.65,
            blanch_pressure_ref_pa: 90_000.0,
            ..SoftPadMaterialSpec::default()
        })
        .expect("valid palm default")
    }

    /// Effective Hertzian contact modulus `E*` (`Pa`).
    #[inline]
    pub fn effective_modulus_pa(&self) -> f64 {
        self.effective_modulus_pa
    }

    /// Exact implicit Hunt–Crossley damping coefficient `α_HC` (`s/m`).
    #[inline]
    pub fn alpha_hc(&self) -> f64 {
        self.alpha_hc_s_per_m
    }

    /// Unloaded pad curvature radius `R_1` (`m`).
    #[inline]
    pub fn pad_radius(&self) -> f32 {
        self.pad_radius
    }

    /// Soft pad thickness `h_pad` (`m`).
    #[inline]
    pub fn pad_thickness(&self) -> f32 {
        self.pad_thickness
    }

    /// Reference peak blanching pressure (`Pa`).
    #[inline]
    pub fn blanch_pressure_ref_pa(&self) -> f32 {
        self.blanch_pressure_ref_pa
    }

    /// Reconstructs the validated [`SoftPadMaterialSpec`].
    pub fn spec(&self) -> SoftPadMaterialSpec {
        SoftPadMaterialSpec {
            e1_pa: self.e1_pa,
            nu1: self.nu1,
            e2_pa: self.e2_pa,
            nu2: self.nu2,
            pad_radius: self.pad_radius,
            pad_thickness: self.pad_thickness,
            restitution: self.restitution,
            ref_impact_speed: self.ref_impact_speed,
            dorsal_backing_stiffness: self.dorsal_backing_stiffness,
            bulge_poisson_ratio: self.bulge_poisson_ratio,
            min_prop_radius: self.min_prop_radius,
            max_effective_radius_scale: self.max_effective_radius_scale,
            blanch_pressure_ref_pa: self.blanch_pressure_ref_pa,
        }
    }
}

/// Stateless input to [`evaluate_soft_pad`] consuming M8.2c [`PadContactDiagnostic`] directly.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SoftPadEvalInput {
    /// Post-solve pad contact diagnostic emitted by [`crate::retarget::contact::solve_multi_contact_lm`].
    pub contact: PadContactDiagnostic,
    /// Coulomb friction coefficient `μ >= 0.0`.
    pub friction_mu: f32,
    /// Indentation rate `δ̇` (`m/s`, positive closing, negative separating; `0.0` for static poses).
    pub delta_dot: f32,
    /// Applied contact-normal torsional spin moment `τ_n` (`N·m`, `0.0` when unavailable).
    pub spin_torque_nm: f32,
    /// Optional explicit world tangential shear force override (`N`). When `None`, scales
    /// `contact.tangent_force` proportionally to `f_n / contact.normal_force` (if `> 1e-9`).
    pub tangent_force_override: Option<Vec3>,
    /// Optional unit dorsal normal (pointing toward rigid nail/bone backing) for masking.
    pub dorsal_normal_world: Option<Vec3>,
}

/// Complete closed-form viscoelastic soft-pad mechanics output ready for Layer 3b
/// skin displacement and Layer 4 shading.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SoftPadEvalOutput {
    /// Source pad index (matches `PadContactDiagnostic::pad_idx`).
    pub pad_idx: u16,
    /// Source bone index (matches `PadContactDiagnostic::bone_idx`).
    pub bone_idx: u16,
    /// Effective contact curvature radius `R_eff` (`m`).
    pub effective_radius: f32,
    /// Raw non-negative indentation depth `δ = max(0, penetration)` (`m`).
    pub indentation: f32,
    /// Geometry-clamped indentation `min(δ, 0.45 * h_pad, 0.9 * R_1)` used for spherical-cap bulge (`m`).
    pub clamped_geom_indentation: f32,
    /// Hertzian stiffness `k_H = (4/3) E* sqrt(R_eff)` (`N / m^{3/2}`).
    pub hertz_stiffness: f32,
    /// Non-adhesive Hunt–Crossley normal force `f_n >= 0.0` (`N`).
    pub normal_force: f32,
    /// Smooth dorsal-backing stiffening multiplier `m_back >= 1.0`.
    pub backing_multiplier: f32,
    /// Hertzian contact patch radius `a = sqrt(R_eff * δ)` (`m`).
    pub patch_radius: f32,
    /// Geometric spherical-cap chord radius `a_geo = sqrt(2 R_1 δ_geom - δ_geom^2)` (`m`).
    pub geo_chord_radius: f32,
    /// Mean Hertzian contact pressure `f_n / (π a^2)` (`Pa`).
    pub mean_pressure_pa: f32,
    /// Peak center Hertzian contact pressure `1.5 * mean_pressure_pa` (`Pa`).
    pub peak_pressure_pa: f32,
    /// Normalized capillary blanching intensity `clamp(peak_pressure_pa / blanch_ref, 0, 1)`.
    pub blanch_intensity: f32,
    /// Ciocarlie-projected world tangential shear force (`N`, orthogonal to contact normal).
    pub tangent_force: Vec3,
    /// Ciocarlie-projected torsional spin torque `τ_n` (`N·m`).
    pub spin_torque_nm: f32,
    /// Maximum soft-finger torsional moment capacity `τ_max = (3π/16) μ a f_n` (`N·m`).
    pub max_spin_torque_nm: f32,
    /// Pre-projection Ciocarlie elliptic limit-surface ratio `sqrt((||f_t||/(μ f_n))^2 + (τ_n/τ_max)^2)`.
    pub limit_surface_ratio: f32,
    /// Post-projection tangential slip ratio `clamp(||f_t|| / (μ f_n), 0, 1)`.
    pub slip_ratio: f32,
    /// `true` when raw `(f_t, τ_n)` exceeded the Ciocarlie elliptic limit surface (`ratio > 1.0`).
    pub is_slipping: bool,
    /// Inner radius of the lateral pulp bulge annulus (`m`).
    pub bulge_inner_radius: f32,
    /// Outer radius of the lateral pulp bulge annulus (`m`).
    pub bulge_outer_radius: f32,
    /// Peak radial annular bulge displacement (`m`) conserving `2 ν_b V_indent` exactly.
    pub peak_radial_bulge: f32,
    /// Spherical-cap indented tissue volume `V_indent` (`m^3`).
    pub displaced_volume: f32,
    /// Volume conserved in the lateral bulge ring `V_bulge = 2 ν_b V_indent * palmar_mask` (`m^3`).
    pub bulge_volume: f32,
    /// Palmar-vs-dorsal soft-tissue exposure factor `[0.0, 1.0]` (`1.0` when `dorsal_normal_world`
    /// is `None`, `0.0` for pure dorsal/nail contact).
    pub palmar_mask: f32,
}

/// Evaluates closed-form Hertz + Hunt–Crossley + Ciocarlie elliptic limit-surface +
/// volume-preserving spherical-cap lateral bulge mechanics for a single contact pad.
pub fn evaluate_soft_pad(
    mat: &SoftPadMaterial,
    input: &SoftPadEvalInput,
) -> Result<SoftPadEvalOutput, Error> {
    let c = &input.contact;
    if !c.signed_distance.is_finite()
        || c.signed_distance.abs() > MAX_ANIM_COORD
        || !c.penetration.is_finite()
        || c.penetration < 0.0
        || c.penetration > MAX_ANIM_COORD
    {
        return Err(anim_err(format!(
            "evaluate_soft_pad: contact signed_distance/penetration invalid (sd={}, pen={})",
            c.signed_distance, c.penetration
        )));
    }
    if !vec3_in_range(c.world_point, -MAX_ANIM_COORD, MAX_ANIM_COORD)
        || !c.world_normal.is_finite()
        || !c.sdf_normal.is_finite()
        || !vec3_in_range(c.tangent_force, -MAX_PAD_LOAD, MAX_PAD_LOAD)
        || !c.normal_force.is_finite()
        || c.normal_force < 0.0
        || c.normal_force > MAX_PAD_LOAD
    {
        return Err(anim_err(
            "evaluate_soft_pad: contact vectors/forces must be finite and within range with normal_force >= 0",
        ));
    }
    if c.enabled {
        let sn64 = v3_f64(c.sdf_normal);
        let sn_l2 = dot3(sn64, sn64);
        if !sn_l2.is_finite() || (sn_l2 - 1.0).abs() > 1e-4 {
            return Err(anim_err(format!(
                "evaluate_soft_pad: enabled contact.sdf_normal={:?} must be a finite unit vector",
                c.sdf_normal
            )));
        }
    }
    if c.min_curvature_radius.is_nan()
        || (c.min_curvature_radius.is_infinite() && c.min_curvature_radius.is_sign_negative())
    {
        return Err(anim_err(format!(
            "evaluate_soft_pad: min_curvature_radius={} must be finite or +INFINITY",
            c.min_curvature_radius
        )));
    }
    if !input.friction_mu.is_finite() || input.friction_mu < 0.0 || input.friction_mu > 1.0e4 {
        return Err(anim_err(format!(
            "evaluate_soft_pad: friction_mu={} must be finite and in [0.0, 1e4]",
            input.friction_mu
        )));
    }
    if !input.delta_dot.is_finite() || input.delta_dot.abs() > MAX_PAD_SPEED {
        return Err(anim_err(format!(
            "evaluate_soft_pad: delta_dot={} must be finite and in [-{MAX_PAD_SPEED}, {MAX_PAD_SPEED}]",
            input.delta_dot
        )));
    }
    if !input.spin_torque_nm.is_finite() || input.spin_torque_nm.abs() > MAX_PAD_LOAD {
        return Err(anim_err(format!(
            "evaluate_soft_pad: spin_torque_nm={} must be finite and in [-{MAX_PAD_LOAD}, {MAX_PAD_LOAD}]",
            input.spin_torque_nm
        )));
    }
    if let Some(ft) = input.tangent_force_override
        && !vec3_in_range(ft, -MAX_PAD_LOAD, MAX_PAD_LOAD)
    {
        return Err(anim_err(format!(
            "evaluate_soft_pad: tangent_force_override={ft:?} must be finite and in [-{MAX_PAD_LOAD}, {MAX_PAD_LOAD}]"
        )));
    }
    if let Some(dn) = input.dorsal_normal_world {
        let d64 = v3_f64(dn);
        let l2 = dot3(d64, d64);
        if !dn.is_finite() || !l2.is_finite() || (l2 - 1.0).abs() > 1e-4 {
            return Err(anim_err(format!(
                "evaluate_soft_pad: dorsal_normal_world={dn:?} must be a finite unit vector"
            )));
        }
    }

    // Effective curvature radius `1/R_eff = 1/R_1 + 1/R_2` with sharp-edge floor and concave cap.
    let r1 = f64::from(mat.pad_radius);
    let h_pad = f64::from(mat.pad_thickness);
    let min_r2 = f64::from(mat.min_prop_radius);
    let max_scale = f64::from(mat.max_effective_radius_scale);
    let inv_r1 = 1.0 / r1;
    let r2 = f64::from(c.min_curvature_radius);
    let inv_r2 = if r2.is_infinite() {
        0.0
    } else if r2 >= 0.0 {
        1.0 / max_f64(r2, min_r2)
    } else {
        -1.0 / max_f64(-r2, min_r2)
    };
    let lo_inv = 1.0 / (max_scale * r1);
    let hi_inv = max_f64(lo_inv, inv_r1 + 1.0 / min_f64(min_r2, r1));
    let inv_eff = clamp_f64(inv_r1 + inv_r2, lo_inv, hi_inv);
    let r_eff = 1.0 / inv_eff;
    let k_h = (4.0 / 3.0) * mat.effective_modulus_pa * r_eff.sqrt();

    let n_out = normalize3_or(v3_f64(c.sdf_normal), [0.0, 1.0, 0.0]);
    let palmar_mask_f64 = match input.dorsal_normal_world {
        Some(dn) => {
            // Contact direction from pad toward prop is `-n_out`; palmar direction is `-dn`.
            // `dot(-n_out, -dn) == dot(n_out, dn)`, yielding 1.0 on palmar contact and 0.0 on dorsal/nail contact.
            f64::from(pad_palmar_mask(f64_to_v3(n_out), dn))
        }
        None => 1.0,
    };

    let delta = if c.enabled {
        max_f64(0.0, f64::from(c.penetration))
    } else {
        0.0
    };

    if !c.enabled || delta <= 0.0 {
        return Ok(SoftPadEvalOutput {
            pad_idx: c.pad_idx,
            bone_idx: c.bone_idx,
            effective_radius: canon_f32(r_eff as f32),
            indentation: 0.0,
            clamped_geom_indentation: 0.0,
            hertz_stiffness: canon_f32(k_h as f32),
            normal_force: 0.0,
            backing_multiplier: 1.0,
            patch_radius: 0.0,
            geo_chord_radius: 0.0,
            mean_pressure_pa: 0.0,
            peak_pressure_pa: 0.0,
            blanch_intensity: 0.0,
            tangent_force: Vec3::ZERO,
            spin_torque_nm: 0.0,
            max_spin_torque_nm: 0.0,
            limit_surface_ratio: 0.0,
            slip_ratio: 0.0,
            is_slipping: false,
            bulge_inner_radius: 0.0,
            bulge_outer_radius: 0.0,
            peak_radial_bulge: 0.0,
            displaced_volume: 0.0,
            bulge_volume: 0.0,
            palmar_mask: canon_f32(palmar_mask_f64 as f32),
        });
    }

    // Smooth dorsal-backing stiffening barrier as indentation approaches bone/nail thickness `h_pad`.
    let u_b = clamp_f64((delta / h_pad - 0.45) / 0.55, 0.0, 1.0);
    let m_back =
        1.0 + f64::from(mat.dorsal_backing_stiffness) * (u_b * u_b * u_b) / (1.0 - 0.9 * u_b);

    // Non-adhesive Hunt–Crossley normal force: f_n = max(0, m_back * k_H * δ^(3/2) * (1 + α_HC δ̇)).
    let d_dot = f64::from(input.delta_dot);
    let f_n = max_f64(
        0.0,
        m_back * k_h * (delta * delta.sqrt()) * (1.0 + mat.alpha_hc_s_per_m * d_dot),
    );

    // Hertzian patch radius and peak/mean contact pressures.
    let a_hertz = (r_eff * delta).sqrt();
    let area = PI * a_hertz * a_hertz;
    let mean_p = if area > 1.0e-18 { f_n / area } else { 0.0 };
    let peak_p = 1.5 * mean_p;
    let blanch = clamp_f64(peak_p / f64::from(mat.blanch_pressure_ref_pa), 0.0, 1.0);

    // Ciocarlie elliptic soft-finger limit surface projection.
    let raw_ft_unproj = match input.tangent_force_override {
        Some(ft) => v3_f64(ft),
        None => {
            if c.normal_force > 1.0e-9 {
                let scale = f_n / f64::from(c.normal_force);
                scale3(v3_f64(c.tangent_force), scale)
            } else {
                [0.0; 3]
            }
        }
    };
    // Project tangential force strictly into the contact tangent plane orthogonal to `n_out`.
    let raw_ft = sub3(raw_ft_unproj, scale3(n_out, dot3(raw_ft_unproj, n_out)));
    let raw_tau = f64::from(input.spin_torque_nm);
    let mu = f64::from(input.friction_mu);
    let ft_max = mu * f_n;
    let tau_max = (3.0 * PI / 16.0) * mu * a_hertz * f_n;

    let (proj_ft, proj_tau, ls_ratio, slip_ratio, is_slipping) = if ft_max <= 1.0e-18 {
        ([0.0; 3], 0.0, 0.0, 0.0, false)
    } else {
        let rt = len3(raw_ft) / ft_max;
        if tau_max <= 1.0e-18 {
            let ratio = rt;
            let (ft_out, slip) = if ratio > 1.0 {
                (scale3(raw_ft, 1.0 / ratio), true)
            } else {
                (raw_ft, false)
            };
            let sr = clamp_f64(len3(ft_out) / ft_max, 0.0, 1.0);
            (ft_out, 0.0, ratio, sr, slip)
        } else {
            let rtau = raw_tau.abs() / tau_max;
            let ratio = (rt * rt + rtau * rtau).sqrt();
            let (ft_out, tau_out, slip) = if ratio > 1.0 {
                (scale3(raw_ft, 1.0 / ratio), raw_tau / ratio, true)
            } else {
                (raw_ft, raw_tau, false)
            };
            let sr = clamp_f64(len3(ft_out) / ft_max, 0.0, 1.0);
            (ft_out, tau_out, ratio, sr, slip)
        }
    };

    // Volume-preserving spherical-cap indentation and annular lateral pulp bulge
    // (attenuated by `palmar_mask` so rigid dorsal/nail contacts do not bulge pulp).
    let delta_geom = min_f64(delta, min_f64(0.45 * h_pad, 0.9 * r1));
    let a_geo = max_f64(0.0, 2.0 * r1 * delta_geom - delta_geom * delta_geom).sqrt();
    let v_indent = (PI * delta_geom * delta_geom / 3.0) * (3.0 * r1 - delta_geom);
    let v_bulge = 2.0 * f64::from(mat.bulge_poisson_ratio) * v_indent * palmar_mask_f64;
    let r_inner = max_f64(a_hertz, a_geo);
    let min_width = max_f64(0.25 * r_inner, 1.0e-4 * r1);
    let r_outer = max_f64(r_inner + min_width, min_f64(2.2 * r_inner, 2.0 * r1));
    let width = r_outer - r_inner;
    let r_bar = 0.5 * (r_inner + r_outer);
    // Exact integral: ∫_{r_in}^{r_out} 2π r * 16 u^2 (1-u)^2 dr = 2π * width * r_bar * (8/15).
    // Intentionally omits a hard `peak_bulge <= 0.6 * delta` cap because `min_width` already
    // prevents concave-socket blowup while preserving exact annular volume conservation.
    let denom = 2.0 * PI * width * r_bar * (8.0 / 15.0);
    let peak_bulge = if denom > 1.0e-24 && v_bulge > 0.0 {
        v_bulge / denom
    } else {
        0.0
    };

    let out = SoftPadEvalOutput {
        pad_idx: c.pad_idx,
        bone_idx: c.bone_idx,
        effective_radius: canon_f32(r_eff as f32),
        indentation: canon_f32(delta as f32),
        clamped_geom_indentation: canon_f32(delta_geom as f32),
        hertz_stiffness: canon_f32(k_h as f32),
        normal_force: canon_f32(f_n as f32),
        backing_multiplier: canon_f32(m_back as f32),
        patch_radius: canon_f32(a_hertz as f32),
        geo_chord_radius: canon_f32(a_geo as f32),
        mean_pressure_pa: canon_f32(mean_p as f32),
        peak_pressure_pa: canon_f32(peak_p as f32),
        blanch_intensity: canon_f32(blanch as f32),
        tangent_force: f64_to_v3(proj_ft),
        spin_torque_nm: canon_f32(proj_tau as f32),
        max_spin_torque_nm: canon_f32(tau_max as f32),
        limit_surface_ratio: canon_f32(ls_ratio as f32),
        slip_ratio: canon_f32(slip_ratio as f32),
        is_slipping,
        bulge_inner_radius: canon_f32(r_inner as f32),
        bulge_outer_radius: canon_f32(r_outer as f32),
        peak_radial_bulge: canon_f32(peak_bulge as f32),
        displaced_volume: canon_f32(v_indent as f32),
        bulge_volume: canon_f32(v_bulge as f32),
        palmar_mask: canon_f32(palmar_mask_f64 as f32),
    };
    let all_finite = out.effective_radius.is_finite()
        && out.hertz_stiffness.is_finite()
        && out.normal_force.is_finite()
        && out.backing_multiplier.is_finite()
        && out.patch_radius.is_finite()
        && out.geo_chord_radius.is_finite()
        && out.mean_pressure_pa.is_finite()
        && out.peak_pressure_pa.is_finite()
        && out.tangent_force.is_finite()
        && out.spin_torque_nm.is_finite()
        && out.max_spin_torque_nm.is_finite()
        && out.limit_surface_ratio.is_finite()
        && out.bulge_inner_radius.is_finite()
        && out.bulge_outer_radius.is_finite()
        && out.peak_radial_bulge.is_finite()
        && out.displaced_volume.is_finite()
        && out.bulge_volume.is_finite();
    if !all_finite {
        return Err(anim_err(
            "evaluate_soft_pad: derived contact force/pressure/bulge overflowed f32",
        ));
    }
    Ok(out)
}

/// Evaluates a batch of soft pads (`mats.len() == inputs.len() <= MAX_SOFT_PADS`) atomically.
pub fn evaluate_soft_pads(
    mats: &[SoftPadMaterial],
    inputs: &[SoftPadEvalInput],
) -> Result<Vec<SoftPadEvalOutput>, Error> {
    if mats.len() != inputs.len() {
        return Err(anim_err(format!(
            "evaluate_soft_pads: mats.len()={} != inputs.len()={}",
            mats.len(),
            inputs.len()
        )));
    }
    if mats.len() > MAX_SOFT_PADS {
        return Err(anim_err(format!(
            "evaluate_soft_pads: {} pads exceeds MAX_SOFT_PADS ({MAX_SOFT_PADS})",
            mats.len()
        )));
    }
    let mut out = Vec::with_capacity(mats.len());
    for (mat, inp) in mats.iter().zip(inputs.iter()) {
        out.push(evaluate_soft_pad(mat, inp)?);
    }
    Ok(out)
}

/// Stateless functional clip-step soft-pad evaluator computing backward-difference
/// indentation velocity `δ̇ = (δ(t) - δ(t - dt)) / dt` without any cross-frame mutable state.
///
/// On arbitrary timeline seeks or `Sim::snapshot`/`restore`, callers evaluate `t - dt` and `t`
/// independently and pass `prev_penetration`, ensuring 100% seek-order invariance.
pub fn evaluate_soft_pad_clip_step(
    mat: &SoftPadMaterial,
    current: &SoftPadEvalInput,
    prev_penetration: f32,
    dt: f32,
) -> Result<SoftPadEvalOutput, Error> {
    if !dt.is_finite() || dt <= 1.0e-6 || dt > 10.0 {
        return Err(anim_err(format!(
            "evaluate_soft_pad_clip_step: dt={dt} must be finite and in (1e-6, 10.0]"
        )));
    }
    if !prev_penetration.is_finite() || prev_penetration < 0.0 || prev_penetration > MAX_ANIM_COORD
    {
        return Err(anim_err(format!(
            "evaluate_soft_pad_clip_step: prev_penetration={prev_penetration} must be finite and in [0.0, {MAX_ANIM_COORD}]"
        )));
    }
    if !current.contact.penetration.is_finite()
        || current.contact.penetration < 0.0
        || current.contact.penetration > MAX_ANIM_COORD
    {
        return Err(anim_err(format!(
            "evaluate_soft_pad_clip_step: current.contact.penetration={} must be finite and in [0.0, {MAX_ANIM_COORD}]",
            current.contact.penetration
        )));
    }
    let cur_pen = if current.contact.enabled {
        f64::from(current.contact.penetration)
    } else {
        0.0
    };
    let delta_dot = clamp_f64(
        (cur_pen - f64::from(prev_penetration)) / f64::from(dt),
        -f64::from(MAX_PAD_SPEED),
        f64::from(MAX_PAD_SPEED),
    );
    let mut step_input = *current;
    step_input.delta_dot = canon_f32(delta_dot as f32);
    evaluate_soft_pad(mat, &step_input)
}

/// Smooth palmar-vs-dorsal tissue mask (`[0.0, 1.0]`) keeping nail/knuckle dorsal vertices
/// rigidly anchored (`0.0`) while palmar pad vertices bulge freely (`1.0`).
///
/// Evaluates `smoothstep(-0.15, 0.35, dot(normalize(sample_offset), normalize(palmar_dir_world)))`.
/// Returns `0.0` for degenerate zero or non-finite inputs.
pub fn pad_palmar_mask(sample_offset: Vec3, palmar_dir_world: Vec3) -> f32 {
    if !sample_offset.is_finite() || !palmar_dir_world.is_finite() {
        return 0.0;
    }
    let o = v3_f64(sample_offset);
    let p = v3_f64(palmar_dir_world);
    let lo = len3(o);
    let lp = len3(p);
    if lo <= 1.0e-12 || lp <= 1.0e-12 {
        return 0.0;
    }
    let c = dot3(o, p) / (lo * lp);
    let u = clamp_f64((c + 0.15) / 0.50, 0.0, 1.0);
    canon_f32((u * u * (3.0 - 2.0 * u)) as f32)
}

/// Evaluates the exact volume-preserving `C^1` annular lateral bulge displacement at radial
/// distance `r` (`m`) from the contact center: `peak_bulge * 16 u^2 (1 - u)^2` for
/// `u = (r - r_inner) / (r_outer - r_inner) ∈ [0, 1]`, and `0.0` outside.
pub fn pad_annular_bulge_profile(r: f32, r_inner: f32, r_outer: f32, peak_bulge: f32) -> f32 {
    if !r.is_finite()
        || !r_inner.is_finite()
        || !r_outer.is_finite()
        || !peak_bulge.is_finite()
        || peak_bulge <= 0.0
        || r_outer <= r_inner
        || r <= r_inner
        || r >= r_outer
    {
        return 0.0;
    }
    let u = (f64::from(r) - f64::from(r_inner)) / (f64::from(r_outer) - f64::from(r_inner));
    let om = 1.0 - u;
    let b = 16.0 * (u * u) * (om * om);
    canon_f32((f64::from(peak_bulge) * b) as f32)
}

// ============================================================================
// 1D Hill-Type Musculotendon Unit (MTU) Equilibrium Solver
// ============================================================================

/// Bone-attached via point along a 1D Hill musculotendon polyline path.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HillMusclePathPoint {
    /// Owning bone index in `Skeleton::bones()` / `ModelPose::bones`.
    pub bone_idx: u16,
    /// Attachment / pulley point in bone-local coordinates (`m`).
    pub local_point: Vec3,
}

/// Rig-agnostic 1D Hill-type musculotendon unit (MTU) specification.
#[derive(Clone, Debug, PartialEq)]
pub struct HillMuscleSpec {
    /// Caller-assigned muscle identifier (plain integer; zero hardcoded muscle names).
    pub muscle_id: u16,
    /// Ordered bone-attached polyline via points (`2..=MAX_VIA_POINTS`).
    pub path: Vec<HillMusclePathPoint>,
    /// Peak isometric muscle fiber force `F_0` (`N`, `> 0.0`).
    pub max_isometric_force: f32,
    /// Optimal fiber length `L_m0` (`m`, `> 0.0`).
    pub optimal_fiber_length: f32,
    /// Tendon slack length `L_t0` (`m`, `> 0.0`).
    pub tendon_slack_length: f32,
    /// Rest pennation angle at `L_m0` (`rad`, `[0.0, HILL_MAX_REST_PENNATION_RAD]`).
    pub rest_pennation_rad: f32,
    /// Maximum unloaded fiber shortening speed `v_max` (`L_m0 / s`, `> 0.0`, default `10.0`).
    pub max_shortening_speed: f32,
    /// Parallel fiber damping factor `β ∈ [0.0, 1.0]` (Millard 2013, default `0.1`).
    pub parallel_damping: f32,
    /// Dimensionless linear tendon stiffness `k_T` (`> 0.0`, default `37.5` -> `f_T(1.04) ≈ 1.0`).
    pub tendon_linear_stiffness: f32,
    /// Dimensionless cubic toe-region tendon strain `ε_toe ∈ (0.0, 0.05]` (default `0.02`).
    pub tendon_toe_strain: f32,
    /// Maximum safeguarded Newton–bisection iterations (`1..=MAX_HILL_ITERS`, default `24`).
    pub max_iters: u32,
}

impl HillMuscleSpec {
    /// Validates all physical parameters and DoS bounds on this MTU specification.
    pub fn validate(&self) -> Result<(), Error> {
        if self.path.len() < 2 || self.path.len() > MAX_VIA_POINTS {
            return Err(anim_err(format!(
                "HillMuscleSpec({}): path.len()={} must be in 2..={MAX_VIA_POINTS}",
                self.muscle_id,
                self.path.len()
            )));
        }
        for (i, pt) in self.path.iter().enumerate() {
            if !vec3_in_range(pt.local_point, -MAX_ANIM_COORD, MAX_ANIM_COORD) {
                return Err(anim_err(format!(
                    "HillMuscleSpec({}): path[{i}].local_point={:?} must be finite and in [-{MAX_ANIM_COORD}, {MAX_ANIM_COORD}]",
                    self.muscle_id, pt.local_point
                )));
            }
        }
        if !self.max_isometric_force.is_finite()
            || self.max_isometric_force <= 0.0
            || self.max_isometric_force > MAX_PAD_LOAD
        {
            return Err(anim_err(format!(
                "HillMuscleSpec({}): max_isometric_force={} must be finite and in (0, {MAX_PAD_LOAD}]",
                self.muscle_id, self.max_isometric_force
            )));
        }
        if !self.optimal_fiber_length.is_finite()
            || self.optimal_fiber_length <= 1.0e-5
            || self.optimal_fiber_length > MAX_ANIM_COORD
        {
            return Err(anim_err(format!(
                "HillMuscleSpec({}): optimal_fiber_length={} must be finite and in (1e-5, {MAX_ANIM_COORD}]",
                self.muscle_id, self.optimal_fiber_length
            )));
        }
        if !self.tendon_slack_length.is_finite()
            || self.tendon_slack_length <= 1.0e-5
            || self.tendon_slack_length > MAX_ANIM_COORD
        {
            return Err(anim_err(format!(
                "HillMuscleSpec({}): tendon_slack_length={} must be finite and in (1e-5, {MAX_ANIM_COORD}]",
                self.muscle_id, self.tendon_slack_length
            )));
        }
        if !self.rest_pennation_rad.is_finite()
            || !(0.0..=HILL_MAX_REST_PENNATION_RAD).contains(&self.rest_pennation_rad)
        {
            return Err(anim_err(format!(
                "HillMuscleSpec({}): rest_pennation_rad={} must be finite and in [0.0, {HILL_MAX_REST_PENNATION_RAD}]",
                self.muscle_id, self.rest_pennation_rad
            )));
        }
        if !self.max_shortening_speed.is_finite()
            || self.max_shortening_speed <= 0.0
            || self.max_shortening_speed > 1.0e3
        {
            return Err(anim_err(format!(
                "HillMuscleSpec({}): max_shortening_speed={} must be finite and in (0, 1000]",
                self.muscle_id, self.max_shortening_speed
            )));
        }
        if !self.parallel_damping.is_finite() || !(0.0..=1.0).contains(&self.parallel_damping) {
            return Err(anim_err(format!(
                "HillMuscleSpec({}): parallel_damping={} must be finite and in [0.0, 1.0]",
                self.muscle_id, self.parallel_damping
            )));
        }
        if !self.tendon_linear_stiffness.is_finite()
            || self.tendon_linear_stiffness <= 0.0
            || self.tendon_linear_stiffness > 1.0e4
        {
            return Err(anim_err(format!(
                "HillMuscleSpec({}): tendon_linear_stiffness={} must be finite and in (0, 1e4]",
                self.muscle_id, self.tendon_linear_stiffness
            )));
        }
        if !self.tendon_toe_strain.is_finite()
            || self.tendon_toe_strain <= 1.0e-5
            || self.tendon_toe_strain > 0.05
        {
            return Err(anim_err(format!(
                "HillMuscleSpec({}): tendon_toe_strain={} must be finite and in (1e-5, 0.05]",
                self.muscle_id, self.tendon_toe_strain
            )));
        }
        if self.max_iters == 0 || self.max_iters > MAX_HILL_ITERS {
            return Err(anim_err(format!(
                "HillMuscleSpec({}): max_iters={} must be in 1..={MAX_HILL_ITERS}",
                self.muscle_id, self.max_iters
            )));
        }
        Ok(())
    }
}

/// Evaluated 1D Hill musculotendon equilibrium state.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HillMuscleEval {
    /// Muscle identifier matching `HillMuscleSpec::muscle_id`.
    pub muscle_id: u16,
    /// Total polyline musculotendon path length `L_mt` (`m`).
    pub mtu_length: f32,
    /// Normalized equilibrium fiber length `l̃_M = L_m / L_m0`.
    pub fiber_length_norm: f32,
    /// Normalized equilibrium tendon length `l̃_T = L_t / L_t0`.
    pub tendon_length_norm: f32,
    /// Equilibrium fiber pennation angle `α` (`rad`).
    pub pennation_rad: f32,
    /// Normalized active force–length factor `f_L(l̃_M) ∈ [0, 1]`.
    pub active_force_norm: f32,
    /// Normalized passive fiber force `f_PE(l̃_M) >= 0`.
    pub passive_force_norm: f32,
    /// Normalized force–velocity multiplier `f_V(ṽ) ∈ [0, 1.5]`.
    pub velocity_factor: f32,
    /// Normalized equilibrium tendon force `f_T(l̃_T) >= 0`.
    pub tendon_force_norm: f32,
    /// Physical equilibrium tendon tension `F_T = F_0 * f_T` (`N`).
    pub tendon_force_n: f32,
    /// Constant-volume radial muscle-belly bulge ratio `clamp(1 / sqrt(l̃_M) - 1, -0.20, 0.35)`.
    pub bulge_ratio: f32,
    /// `true` when tendon is slack (`l̃_T <= 1.0`, zero tension).
    pub is_slack: bool,
    /// `true` when fiber hit its minimum pennation/length clamp `l_lo` with nonzero residual fiber
    /// force (may co-occur with `is_slack` for strongly pennated active muscles whose `l_lo > 0.45`).
    pub is_clamped_min: bool,
    /// Final equilibrium force residual `|f_m cos(α) - f_T|` (dimensionless, in `f64`; `<= 1e-11`
    /// whenever `!is_clamped_min` and iterations converged).
    pub residual: f64,
    /// Safeguarded Newton–bisection iterations executed.
    pub iterations: u32,
}

/// Smooth `C^2` active force–length curve `f_L(l)` and its analytical derivative `f_L'(l)`.
///
/// Maps `[0.45, 1.0]` rising and `[1.0, 1.55]` falling via quintic smootherstep
/// `u^3 (10 - 15u + 6u^2)`: `f_L(1.0) = 1.0`, `f_L(0.45) = f_L(1.55) = 0.0`, zero outside.
pub fn hill_active_force_length(l_norm: f64) -> (f64, f64) {
    const L_MIN: f64 = 0.45;
    const L_MAX: f64 = 1.55;
    const HALF_SPAN: f64 = 0.55;
    if l_norm <= L_MIN || l_norm >= L_MAX {
        return (0.0, 0.0);
    }
    if l_norm <= 1.0 {
        let u = (l_norm - L_MIN) / HALF_SPAN;
        let u2 = u * u;
        let val = u2 * u * (10.0 - 15.0 * u + 6.0 * u2);
        let du = 30.0 * u2 * (1.0 - u) * (1.0 - u) / HALF_SPAN;
        (val, du)
    } else {
        let u = (L_MAX - l_norm) / HALF_SPAN;
        let u2 = u * u;
        let val = u2 * u * (10.0 - 15.0 * u + 6.0 * u2);
        let du = -30.0 * u2 * (1.0 - u) * (1.0 - u) / HALF_SPAN;
        (val, du)
    }
}

/// Smooth `C^2`-at-1.0 passive fiber elasticity `f_PE(l)` and derivative `f_PE'(l)`.
///
/// Zero for `l <= 1.0`, cubic `((l - 1.0) / 0.6)^3` on `(1.0, 1.6]`, and overflow-proof
/// linear extension `1.0 + 5.0 * (l - 1.6)` for `l > 1.6`.
pub fn hill_passive_force_length(l_norm: f64) -> (f64, f64) {
    if l_norm <= 1.0 {
        (0.0, 0.0)
    } else if l_norm <= 1.6 {
        let u = (l_norm - 1.0) / 0.6;
        (u * u * u, (3.0 / 0.6) * u * u)
    } else {
        (1.0 + 5.0 * (l_norm - 1.6), 5.0)
    }
}

/// Smooth `C^1` tendon force–strain curve `f_T(l_t)` and derivative `f_T'(l_t)`.
///
/// Zero for `l_t <= 1.0`, cubic toe on `(0, eps_toe]`, and linear `k_T * (eps - (2/3) eps_toe)`
/// above `eps_toe` (`k_T = 37.5, eps_toe = 0.02 => f_T(1.04) = 1.0`).
pub fn hill_tendon_force_strain(l_t_norm: f64, k_t: f64, eps_toe: f64) -> (f64, f64) {
    if l_t_norm <= 1.0 {
        return (0.0, 0.0);
    }
    let eps = l_t_norm - 1.0;
    if eps <= eps_toe {
        let inv_e2 = 1.0 / (eps_toe * eps_toe);
        let val = k_t * (eps * eps * eps) * (inv_e2 / 3.0);
        let deriv = k_t * (eps * eps) * inv_e2;
        (val, deriv)
    } else {
        let val = k_t * (eps - (2.0 / 3.0) * eps_toe);
        (val, k_t)
    }
}

/// Smooth `C^1` Hill force–velocity multiplier `f_V(v_norm)` (`v_norm ∈ [-1, 1]`).
///
/// `f_V(-1) = 0.0` (max shortening), `f_V(0) = 1.0` (isometric, slope `5.0`),
/// approaching `1.5` eccentrically (`v_norm > 0`).
pub fn hill_force_velocity(v_norm: f64) -> f64 {
    let v = clamp_f64(v_norm, -1.0, 1.0);
    if v < 0.0 {
        max_f64(0.0, (1.0 + v) / (1.0 - 4.0 * v))
    } else {
        (1.5 * v + 0.1) / (v + 0.1)
    }
}

/// Computes the exact `f64` polyline path length `L_mt` (`m`) of a muscle across `model_pose`.
pub fn eval_hill_mtu_length(
    model_pose: &ModelPose,
    path: &[HillMusclePathPoint],
) -> Result<f32, Error> {
    if path.len() < 2 || path.len() > MAX_VIA_POINTS {
        return Err(anim_err(format!(
            "eval_hill_mtu_length: path.len()={} must be in 2..={MAX_VIA_POINTS}",
            path.len()
        )));
    }
    let bone_count = model_pose.bones.len();
    let mut prev = [0.0_f64; 3];
    let mut total = 0.0_f64;
    for (idx, pt) in path.iter().enumerate() {
        let bi = pt.bone_idx as usize;
        if bi >= bone_count {
            return Err(anim_err(format!(
                "eval_hill_mtu_length: path[{idx}].bone_idx={bi} out of bounds ({bone_count})"
            )));
        }
        if !vec3_in_range(pt.local_point, -MAX_ANIM_COORD, MAX_ANIM_COORD) {
            return Err(anim_err(format!(
                "eval_hill_mtu_length: path[{idx}].local_point={:?} must be finite and in [-{MAX_ANIM_COORD}, {MAX_ANIM_COORD}]",
                pt.local_point
            )));
        }
        let world_pt = v3_f64(model_pose.bones[bi].transform_point(pt.local_point));
        if !world_pt[0].is_finite() || !world_pt[1].is_finite() || !world_pt[2].is_finite() {
            return Err(anim_err(format!(
                "eval_hill_mtu_length: path[{idx}] transformed point is non-finite"
            )));
        }
        if idx > 0 {
            total += len3(sub3(world_pt, prev));
        }
        prev = world_pt;
    }
    if !total.is_finite() || total > f64::from(MAX_ANIM_COORD) {
        return Err(anim_err(format!(
            "eval_hill_mtu_length: path length {total} overflowed range [0, {MAX_ANIM_COORD}]"
        )));
    }
    Ok(canon_f32(total as f32))
}

/// Solves exact 1D Hill musculotendon equilibrium
/// `f_m(l̃_M, a, ṽ) * cos(α(l̃_M)) = f_T(l̃_T(l̃_M))` via deterministic bracketed
/// safeguarded Newton–bisection (`<= spec.max_iters`).
///
/// Purely stateless: pass `fiber_velocity_norm = 0.0` for quasi-static poses/seeks, or a
/// functional backward-difference normalized fiber velocity `(l̃_M(t) - l̃_M(t - dt)) / (dt * v_max)`.
pub fn solve_hill_mtu_equilibrium(
    spec: &HillMuscleSpec,
    mtu_length: f32,
    activation: f32,
    fiber_velocity_norm: f32,
) -> Result<HillMuscleEval, Error> {
    spec.validate()?;
    if !mtu_length.is_finite() || mtu_length < 0.0 || mtu_length > MAX_ANIM_COORD {
        return Err(anim_err(format!(
            "solve_hill_mtu_equilibrium: mtu_length={mtu_length} must be finite and in [0, {MAX_ANIM_COORD}]"
        )));
    }
    if !activation.is_finite() || !(0.0..=1.0).contains(&activation) {
        return Err(anim_err(format!(
            "solve_hill_mtu_equilibrium: activation={activation} must be finite and in [0.0, 1.0]"
        )));
    }
    if !fiber_velocity_norm.is_finite() || fiber_velocity_norm.abs() > MAX_HILL_VEL_NORM {
        return Err(anim_err(format!(
            "solve_hill_mtu_equilibrium: fiber_velocity_norm={fiber_velocity_norm} must be finite and in [-{MAX_HILL_VEL_NORM}, {MAX_HILL_VEL_NORM}]"
        )));
    }

    let l_mt = f64::from(mtu_length);
    let l_m0 = f64::from(spec.optimal_fiber_length);
    let l_t0 = f64::from(spec.tendon_slack_length);
    let f0 = f64::from(spec.max_isometric_force);
    let act = f64::from(activation);
    let v_norm = clamp_f64(f64::from(fiber_velocity_norm), -1.0, 1.0);
    let f_v = hill_force_velocity(v_norm);
    let beta_damp = f64::from(spec.parallel_damping);
    let k_t = f64::from(spec.tendon_linear_stiffness);
    let eps_toe = f64::from(spec.tendon_toe_strain);

    // Constant-volume pennation height `h_norm = sin(α_0)`.
    // Cap at `sin(82°) ≈ 0.990268` (> `sin(80°) ≈ 0.984808`, < `HILL_MAX_PENNATION_SIN = sin(84°)`)
    // so every valid `rest_pennation_rad <= 80°` passes through unclipped.
    const MAX_REST_PENNATION_SIN: f64 = 0.990_268_068_741_570_4;
    let h_norm = clamp_f64(
        f64::from(dmath::sin(spec.rest_pennation_rad)),
        0.0,
        MAX_REST_PENNATION_SIN,
    );
    let h_phys = l_m0 * h_norm;
    let l_lo = max_f64(0.45, h_norm / HILL_MAX_PENNATION_SIN);

    let eval_state = |l_m: f64| -> (f64, f64, f64, f64, f64, f64, f64, f64) {
        let sin_a = clamp_f64(h_norm / l_m, 0.0, HILL_MAX_PENNATION_SIN);
        let cos_a = max_f64(0.0, 1.0 - sin_a * sin_a).sqrt();
        let l_t = (l_mt - l_m0 * l_m * cos_a) / l_t0;
        let (f_l, df_l) = hill_active_force_length(l_m);
        let (f_pe, df_pe) = hill_passive_force_length(l_m);
        let raw_fm = act * f_l * f_v + f_pe + beta_damp * v_norm;
        let (f_m, df_m) = if raw_fm > 0.0 {
            (raw_fm, act * df_l * f_v + df_pe)
        } else {
            (0.0, 0.0)
        };
        let (f_t, df_t) = hill_tendon_force_strain(l_t, k_t, eps_toe);
        let g = f_m * cos_a - f_t;
        // d(cos_a)/dl_m = h_norm^2 / (l_m^3 * cos_a)
        // d(l_m * cos_a)/dl_m = l_m / sqrt(l_m^2 - h_norm^2) = 1 / cos_a
        let dcos_a = if h_norm > 0.0 {
            (h_norm * h_norm) / (l_m * l_m * l_m * cos_a)
        } else {
            0.0
        };
        let dl_t = -(l_m0 / l_t0) / cos_a;
        let dg = df_m * cos_a + f_m * dcos_a - df_t * dl_t;
        (g, dg, l_t, sin_a, f_l, f_pe, f_t, cos_a)
    };

    let build_eval = |l_m: f64,
                      is_slack: bool,
                      is_clamped_min: bool,
                      iterations: u32|
     -> Result<HillMuscleEval, Error> {
        let (g, _, l_t, sin_a, f_l, f_pe, f_t, _) = eval_state(l_m);
        // Pennation angle via `dmath::acos_clamped` on cos_a (strictly non-negative in [0, π/2]).
        let cos_a = max_f64(0.0, 1.0 - sin_a * sin_a).sqrt();
        let alpha = dmath::acos_clamped(cos_a as f32);
        let bulge = clamp_f64(1.0 / l_m.sqrt() - 1.0, -0.20, 0.35);
        let f_n = f0 * f_t;
        let out = HillMuscleEval {
            muscle_id: spec.muscle_id,
            mtu_length: canon_f32(mtu_length),
            fiber_length_norm: canon_f32(l_m as f32),
            tendon_length_norm: canon_f32(l_t as f32),
            pennation_rad: canon_f32(alpha),
            active_force_norm: canon_f32(f_l as f32),
            passive_force_norm: canon_f32(f_pe as f32),
            velocity_factor: canon_f32(f_v as f32),
            tendon_force_norm: canon_f32(f_t as f32),
            tendon_force_n: canon_f32(f_n as f32),
            bulge_ratio: canon_f32(bulge as f32),
            is_slack,
            is_clamped_min,
            residual: canonical_f64(g.abs()),
            iterations,
        };
        if !out.tendon_force_n.is_finite()
            || !out.fiber_length_norm.is_finite()
            || !out.tendon_length_norm.is_finite()
            || !out.residual.is_finite()
        {
            return Err(anim_err(format!(
                "solve_hill_mtu_equilibrium({}): equilibrium output overflowed f32/f64",
                spec.muscle_id
            )));
        }
        Ok(out)
    };

    // Slack case 1: total MTU shorter than tendon slack length, or even at `l_lo` tendon is slack.
    // For active pennated muscles where `l_lo > 0.45`, the fiber hits its minimum pennation clamp
    // with nonzero residual fiber force (`g_at_lo > 1e-12`), flagged via `is_clamped_min = true`.
    let (g_at_lo, _, l_t_at_lo, _, _, _, _, _) = eval_state(l_lo);
    if l_mt <= l_t0 || l_t_at_lo <= 1.0 {
        return build_eval(l_lo, true, g_at_lo > 1.0e-12, 0);
    }

    // Upper bracket `l_hi` where tendon hits exact slack `l_t(l_hi) == 1.0` (`f_T == 0 => g(l_hi) >= 0`).
    let dx = l_mt - l_t0;
    let l_hi_raw = (dx * dx + h_phys * h_phys).sqrt() / l_m0;
    let mut hi = max_f64(l_lo, l_hi_raw);
    let (g_hi, _, _, _, _, _, _, _) = eval_state(hi);
    if g_hi <= 1.0e-12 {
        // Fiber force is zero at slack tendon length (e.g., relaxed passive muscle below `l = 1.0`).
        return build_eval(hi, true, false, 0);
    }

    let mut lo = l_lo;
    let (g_lo, _, _, _, _, _, _, _) = eval_state(lo);
    if g_lo >= 0.0 {
        return build_eval(lo, false, true, 0);
    }

    // Guaranteed strict sign change: `g(lo) < 0 < g(hi)`.
    // Classic RTSAFE safeguarded Newton–bisection: accepts any strictly interior Newton step
    // (`lo < cand < hi`) that contracts faster than bisection, falling back to bisection on
    // non-monotone or out-of-bracket steps (converges to `< 1e-12` in ~4–7 iterations).
    let mut x = 0.5 * (lo + hi);
    let mut prev_step = hi - lo;
    let mut cur_step = prev_step;
    let mut iters = 0u32;
    for _ in 0..spec.max_iters {
        iters += 1;
        let (gx, dgx, _, _, _, _, _, _) = eval_state(x);
        if gx.abs() <= 1.0e-11 {
            return build_eval(x, false, false, iters);
        }
        if gx < 0.0 {
            lo = x;
        } else {
            hi = x;
        }
        let span = hi - lo;
        if span <= 1.0e-13 * max_f64(1.0, hi) {
            return build_eval(0.5 * (lo + hi), false, false, iters);
        }
        // RTSAFE bracket test: `(x - hi) * dgx - gx` and `(x - lo) * dgx - gx` have opposite signs
        // iff `x - gx / dgx` falls strictly inside `(lo, hi)`.
        let newton_in_bracket =
            dgx > 1.0e-12 && dgx.is_finite() && ((x - hi) * dgx - gx) * ((x - lo) * dgx - gx) < 0.0;
        let newton_fast = newton_in_bracket && (2.0 * gx).abs() < (prev_step * dgx).abs();
        let next_x = if newton_fast {
            let cand = x - gx / dgx;
            if cand > lo && cand < hi {
                cand
            } else {
                0.5 * (lo + hi)
            }
        } else {
            0.5 * (lo + hi)
        };
        prev_step = cur_step;
        cur_step = (next_x - x).abs();
        x = next_x;
    }

    build_eval(x, false, false, iters)
}

/// Evaluates a batch of 1D Hill musculotendon units across `model_pose` (`<= MAX_MUSCLES`).
pub fn evaluate_hill_muscles(
    specs: &[HillMuscleSpec],
    model_pose: &ModelPose,
    activations: &[f32],
    fiber_velocities_norm: &[f32],
) -> Result<Vec<HillMuscleEval>, Error> {
    if specs.len() > MAX_MUSCLES {
        return Err(anim_err(format!(
            "evaluate_hill_muscles: {} muscles exceeds MAX_MUSCLES ({MAX_MUSCLES})",
            specs.len()
        )));
    }
    if specs.len() != activations.len() || specs.len() != fiber_velocities_norm.len() {
        return Err(anim_err(format!(
            "evaluate_hill_muscles: slice length mismatch (specs={}, activations={}, velocities={})",
            specs.len(),
            activations.len(),
            fiber_velocities_norm.len()
        )));
    }
    let mut out = Vec::with_capacity(specs.len());
    for ((spec, &act), &vel) in specs
        .iter()
        .zip(activations.iter())
        .zip(fiber_velocities_norm.iter())
    {
        let mtu_len = eval_hill_mtu_length(model_pose, &spec.path)?;
        out.push(solve_hill_mtu_equilibrium(spec, mtu_len, act, vel)?);
    }
    Ok(out)
}

// ============================================================================
// Layer 4 Plain Value-Struct Handoff (`ContactShadingChannels`)
// ============================================================================

/// Per-pad Layer 4 shading parameters computed from Layer 3a mechanics (zero `scrim-render` coupling).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PadShadingChannel {
    /// Source pad index.
    pub pad_idx: u16,
    /// Owning bone index.
    pub bone_idx: u16,
    /// Capillary blood-blanching intensity `[0.0, 1.0]` driven by peak Hertz pressure.
    pub blanch_intensity: f32,
    /// Tangential shear loading ratio `[0.0, 1.0]` (`slip_ratio`).
    pub shear_norm: f32,
    /// Annular skin-crease darkening weight `[0.0, 1.0]` combining shear and joint flexion crease.
    pub crease_darkening: f32,
    /// Contact ambient-occlusion footprint radius (`m`, clamped to `max_ao_radius_m`).
    pub contact_ao_radius: f32,
    /// Contact ambient-occlusion opacity weight `[0.0, 1.0]`.
    pub contact_ao_weight: f32,
    /// Relief fold slope modulation `[0.0, 1.0]` feeding WGSL `motion_fold_slope`.
    pub motion_fold_slope: f32,
}

/// Per-muscle Layer 4 subcutaneous tension & belly-bulge shading parameters.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MuscleShadingChannel {
    /// Source muscle identifier.
    pub muscle_id: u16,
    /// Normalized muscle tension `clamp(tendon_force_norm, 0.0, 1.0)`.
    pub tension_norm: f32,
    /// Constant-volume radial muscle-belly bulge ratio `[-0.20, 0.35]`.
    pub bulge_ratio: f32,
    /// Subcutaneous specular/normal relief contrast `[0.0, 1.0]`.
    pub subcutaneous_contrast: f32,
}

/// Plain value-struct Layer 4 shading bundle bridging `scrim-anim` Layer 3a into `scrim-render`
/// via host ECS glue with zero Cargo coupling.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ContactShadingChannels {
    /// Per-pad blanching, crease darkening, contact AO, and fold-slope channels.
    pub pads: Vec<PadShadingChannel>,
    /// Per-muscle tension and subcutaneous belly-bulge channels.
    pub muscles: Vec<MuscleShadingChannel>,
}

/// Builds normalized Layer 4 [`ContactShadingChannels`] from Layer 3a soft-pad and Hill MTU outputs.
///
/// `crease_norm` supplies one normalized joint-flexion crease factor in `[0.0, 1.0]` per pad
/// (pass `&vec![0.0; pads.len()]` when joint crease weighting is not used).
pub fn build_contact_shading_channels(
    pads: &[SoftPadEvalOutput],
    muscles: &[HillMuscleEval],
    crease_norm: &[f32],
    max_ao_radius_m: f32,
) -> Result<ContactShadingChannels, Error> {
    if pads.len() > MAX_SOFT_PADS {
        return Err(anim_err(format!(
            "build_contact_shading_channels: {} pads exceeds MAX_SOFT_PADS ({MAX_SOFT_PADS})",
            pads.len()
        )));
    }
    if muscles.len() > MAX_MUSCLES {
        return Err(anim_err(format!(
            "build_contact_shading_channels: {} muscles exceeds MAX_MUSCLES ({MAX_MUSCLES})",
            muscles.len()
        )));
    }
    if crease_norm.len() != pads.len() {
        return Err(anim_err(format!(
            "build_contact_shading_channels: crease_norm.len()={} != pads.len()={}",
            crease_norm.len(),
            pads.len()
        )));
    }
    if !max_ao_radius_m.is_finite() || max_ao_radius_m < 0.0 || max_ao_radius_m > MAX_ANIM_COORD {
        return Err(anim_err(format!(
            "build_contact_shading_channels: max_ao_radius_m={max_ao_radius_m} must be finite and in [0.0, {MAX_ANIM_COORD}]"
        )));
    }

    let mut pad_channels = Vec::with_capacity(pads.len());
    let max_ao = f64::from(max_ao_radius_m);
    for (idx, (pad, &crease)) in pads.iter().zip(crease_norm.iter()).enumerate() {
        if !crease.is_finite() || !(0.0..=1.0).contains(&crease) {
            return Err(anim_err(format!(
                "build_contact_shading_channels: crease_norm[{idx}]={crease} must be finite and in [0.0, 1.0]"
            )));
        }
        if !pad.blanch_intensity.is_finite()
            || !pad.slip_ratio.is_finite()
            || !pad.patch_radius.is_finite()
            || pad.patch_radius < 0.0
        {
            return Err(anim_err(format!(
                "build_contact_shading_channels: pads[{idx}] has non-finite or negative fields"
            )));
        }
        let blanch = clamp_f64(f64::from(pad.blanch_intensity), 0.0, 1.0);
        let shear = clamp_f64(f64::from(pad.slip_ratio), 0.0, 1.0);
        let cr = f64::from(crease);
        let crease_dark = clamp_f64(0.5 * shear + 0.5 * cr, 0.0, 1.0);
        let ao_rad = min_f64(1.5 * f64::from(pad.patch_radius), max_ao);
        let fold_slope = clamp_f64(0.45 * blanch + 0.35 * shear + 0.20 * cr, 0.0, 1.0);
        pad_channels.push(PadShadingChannel {
            pad_idx: pad.pad_idx,
            bone_idx: pad.bone_idx,
            blanch_intensity: canon_f32(blanch as f32),
            shear_norm: canon_f32(shear as f32),
            crease_darkening: canon_f32(crease_dark as f32),
            contact_ao_radius: canon_f32(ao_rad as f32),
            contact_ao_weight: canon_f32(blanch as f32),
            motion_fold_slope: canon_f32(fold_slope as f32),
        });
    }

    let mut muscle_channels = Vec::with_capacity(muscles.len());
    for (idx, m) in muscles.iter().enumerate() {
        if !m.tendon_force_norm.is_finite() || !m.bulge_ratio.is_finite() {
            return Err(anim_err(format!(
                "build_contact_shading_channels: muscles[{idx}] has non-finite fields"
            )));
        }
        let tension = clamp_f64(f64::from(m.tendon_force_norm), 0.0, 1.0);
        let bulge = clamp_f64(f64::from(m.bulge_ratio), -0.20, 0.35);
        let pos_bulge_norm = clamp_f64(bulge / 0.35, 0.0, 1.0);
        let contrast = clamp_f64(0.65 * tension + 0.35 * pos_bulge_norm, 0.0, 1.0);
        muscle_channels.push(MuscleShadingChannel {
            muscle_id: m.muscle_id,
            tension_norm: canon_f32(tension as f32),
            bulge_ratio: canon_f32(bulge as f32),
            subcutaneous_contrast: canon_f32(contrast as f32),
        });
    }

    Ok(ContactShadingChannels {
        pads: pad_channels,
        muscles: muscle_channels,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::{E, LN_2, LN_10};

    #[test]
    fn ln_f64_pos_matches_exact_identities_including_subnormals() {
        assert!((ln_f64_pos(1.0)).abs() <= 1e-15);
        assert!((ln_f64_pos(2.0) - LN_2).abs() <= 1e-15);
        assert!((ln_f64_pos(0.5) + LN_2).abs() <= 1e-15);
        assert!((ln_f64_pos(10.0) - LN_10).abs() <= 1e-15);
        assert!((ln_f64_pos(E) - 1.0).abs() <= 1e-15);
        assert!((ln_f64_pos(1.0e100) - 100.0 * LN_10).abs() / (100.0 * LN_10) <= 1e-15);
        assert!((ln_f64_pos(1.0e-100) + 100.0 * LN_10).abs() / (100.0 * LN_10) <= 1e-15);
        // Subnormals: smallest positive f64 (`2^-1074`) and `2^-1044`.
        let min_sub = f64::from_bits(1);
        let expected_min = -1074.0 * LN_2;
        assert!((ln_f64_pos(min_sub) - expected_min).abs() / expected_min.abs() <= 1e-15);
        let mid_sub = f64::from_bits(1u64 << 30);
        let expected_mid = -1044.0 * LN_2;
        assert!((ln_f64_pos(mid_sub) - expected_mid).abs() / expected_mid.abs() <= 1e-15);
        // Multiplicativity check across arbitrary primes/ratios.
        for &(a, b) in &[(1.37, 2.71), (0.19, 17.3), (1e-200, 1e-110)] {
            let lhs = ln_f64_pos(a * b);
            let rhs = ln_f64_pos(a) + ln_f64_pos(b);
            assert!((lhs - rhs).abs() <= 1e-12 * max_f64(1.0, rhs.abs()));
        }
    }

    #[test]
    fn hunt_crossley_beta_satisfies_exact_implicit_equation_across_restitution_range() {
        assert_eq!(solve_hunt_crossley_beta(1.0), 0.0);
        for e in [0.05_f64, 0.25, 0.5, 0.7, 0.99, 0.99999] {
            let beta = solve_hunt_crossley_beta(e);
            assert!(beta.is_finite() && beta > 0.0 && e * beta < 1.0);
            let residual = ln_f64_pos((1.0 + beta) / (1.0 - e * beta)) - (1.0 + e) * beta;
            assert!(
                residual.abs() <= 1e-8,
                "HC implicit residual too large for e={e}: beta={beta}, residual={residual}"
            );
        }
        // e = 0.0 uses HC_MIN_RESTITUTION_FLOOR = 0.05 identically.
        assert_eq!(
            solve_hunt_crossley_beta(0.0),
            solve_hunt_crossley_beta(HC_MIN_RESTITUTION_FLOOR)
        );
    }

    #[test]
    fn hill_mtu_analytical_derivative_matches_central_finite_difference() {
        let l_m0 = 0.12_f64;
        let l_t0 = 0.16_f64;
        let k_t = 37.5_f64;
        let eps_toe = 0.02_f64;
        let beta_damp = 0.1_f64;
        let h_fd = 1.0e-7_f64;

        // Probe rising limb, descending limb, passive stretch, pennated fiber (45 deg), and tendon toe.
        let cases = [
            // (l_mt, l_m, act, v_norm, pen_rad)
            (0.28_f64, 0.75_f64, 0.9_f64, 0.0_f64, 0.20_f32),
            (0.32_f64, 1.25_f64, 0.85_f64, -0.3_f64, 0.20_f32),
            (0.34_f64, 1.45_f64, 0.0_f64, 0.0_f64, 0.0_f32),
            (
                0.265_f64,
                1.05_f64,
                0.95_f64,
                0.2_f64,
                45.0_f32.to_radians(),
            ),
            (0.262_f64, 0.85_f64, 0.6_f64, 0.0_f64, 0.15_f32), // tendon toe l_t ~ 1.01
        ];
        for (l_mt, l_m, act, v_norm, pen_rad) in cases {
            let h_norm = f64::from(dmath::sin(pen_rad));
            let f_v = hill_force_velocity(v_norm);
            let eval_g_dg = |lm: f64| -> (f64, f64) {
                let sin_a = clamp_f64(h_norm / lm, 0.0, HILL_MAX_PENNATION_SIN);
                let cos_a = max_f64(0.0, 1.0 - sin_a * sin_a).sqrt();
                let l_t = (l_mt - l_m0 * lm * cos_a) / l_t0;
                let (f_l, df_l) = hill_active_force_length(lm);
                let (f_pe, df_pe) = hill_passive_force_length(lm);
                let raw_fm = act * f_l * f_v + f_pe + beta_damp * v_norm;
                let (f_m, df_m) = if raw_fm > 0.0 {
                    (raw_fm, act * df_l * f_v + df_pe)
                } else {
                    (0.0, 0.0)
                };
                let (f_t, df_t) = hill_tendon_force_strain(l_t, k_t, eps_toe);
                let g = f_m * cos_a - f_t;
                let dcos_a = if h_norm > 0.0 {
                    (h_norm * h_norm) / (lm * lm * lm * cos_a)
                } else {
                    0.0
                };
                let dl_t = -(l_m0 / l_t0) / cos_a;
                let dg = df_m * cos_a + f_m * dcos_a - df_t * dl_t;
                (g, dg)
            };
            let (_, dg_analytic) = eval_g_dg(l_m);
            let (gp, _) = eval_g_dg(l_m + h_fd);
            let (gm, _) = eval_g_dg(l_m - h_fd);
            let dg_fd = (gp - gm) / (2.0 * h_fd);
            let tol = 1.0e-6 * max_f64(1.0, dg_fd.abs());
            assert!(
                (dg_analytic - dg_fd).abs() <= tol,
                "Hill dg/dl_m mismatch at l_m={l_m}: analytic={dg_analytic} fd={dg_fd}"
            );
        }
    }
}
