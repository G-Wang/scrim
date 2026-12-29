//! Rig-agnostic landmark-to-pad consistency & stale-pad witness helpers (`#134`, `#181`).
//!
//! Prevents the "stale contact pad" authoring failure where a visible mesh's surface
//! thickness or landmark offset changes while bone lengths remain fixed and contact-solver
//! [`ContactPadSpec`] coordinates silently lag behind the rendered surface.
//!
//! By driving both [`ContactPadSpec`] and independent [`AttachmentSampleSphere`] witness
//! probes from the same [`LandmarkSurfaceSpec`] — and auditing existing pads via
//! [`audit_contact_pads_against_landmarks`] — agents catch pad/mesh drift immediately
//! without baking single-game anatomy into engine crates.

use scrim_anim::{AttachmentSampleSphere, ContactPadSpec};
use scrim_core::Error;
use scrim_math::bits::{canonical_f32, canonical_f64};
use scrim_math::glam::{DVec3, Vec3};

/// Maximum finite coordinate/thickness magnitude accepted by rig helpers (`m`).
pub const MAX_RIG_COORD: f32 = 10_000.0;

#[inline]
fn rig_err(msg: impl Into<String>) -> Error {
    Error::new("E-ANIM", msg)
}

#[inline]
fn c0(x: f32) -> f32 {
    canonical_f32(x)
}

fn validate_unit_dir(v: Vec3, label: &str) -> Result<DVec3, Error> {
    if !v.is_finite() {
        return Err(rig_err(format!("{label} must be finite")));
    }
    let dv = v.as_dvec3();
    let len_sq = dv.length_squared();
    if !len_sq.is_finite() || len_sq <= 1e-12 {
        return Err(rig_err(format!(
            "{label} must be non-zero (|n|^2={len_sq})"
        )));
    }
    let len = len_sq.sqrt();
    Ok(dv / len)
}

/// Single-source-of-truth bone-local surface landmark specification from which both a
/// solver [`ContactPadSpec`] and an independent [`AttachmentSampleSphere`] witness probe
/// can be derived deterministically.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LandmarkSurfaceSpec {
    /// Index into `Skeleton::bones()`.
    pub bone_idx: u16,
    /// Bone-local anchor point on the bone spine or joint reference (`m`).
    pub local_anchor: Vec3,
    /// Outward surface normal direction in bone-local coordinates (normalized automatically).
    pub local_outward_normal: Vec3,
    /// Non-negative surface thickness (`m`) from `local_anchor` along `local_outward_normal`
    /// to the rendered exterior contact surface.
    pub surface_thickness_m: f32,
    /// Desired signed SDF depth (`m`) passed through to [`ContactPadSpec::target_depth`].
    pub target_depth_m: f32,
    /// Seating pull stiffness (`>= 0.0`).
    pub seat_weight: f32,
    /// Over-penetration stiffness (`>= 0.0`).
    pub pen_weight: f32,
    /// Normal alignment stiffness (`>= 0.0`).
    pub align_weight: f32,
    /// Coulomb friction coefficient (`>= 0.0`).
    pub friction_mu: f32,
    /// Relative nominal inward push strength (`>= 0.0`).
    pub opposition_strength: f32,
    /// Whether this pad participates in contact solving.
    pub contact_enabled: bool,
}

impl LandmarkSurfaceSpec {
    /// Computes the exact bone-local exterior surface point `local_anchor + unit(n) * thickness`
    /// and unit outward normal in `f64`.
    pub fn surface_point_and_normal_f64(&self) -> Result<(DVec3, DVec3), Error> {
        if !self.local_anchor.is_finite()
            || self.local_anchor.x.abs() > MAX_RIG_COORD
            || self.local_anchor.y.abs() > MAX_RIG_COORD
            || self.local_anchor.z.abs() > MAX_RIG_COORD
        {
            return Err(rig_err(format!(
                "LandmarkSurfaceSpec local_anchor {:?} must be finite within ±{MAX_RIG_COORD}",
                self.local_anchor
            )));
        }
        if !self.surface_thickness_m.is_finite()
            || !(0.0..=MAX_RIG_COORD).contains(&self.surface_thickness_m)
        {
            return Err(rig_err(format!(
                "LandmarkSurfaceSpec surface_thickness_m={} must be finite in 0.0..={MAX_RIG_COORD}",
                self.surface_thickness_m
            )));
        }
        let n = validate_unit_dir(self.local_outward_normal, "local_outward_normal")?;
        let p = self.local_anchor.as_dvec3() + n * f64::from(self.surface_thickness_m);
        Ok((p, n))
    }

    /// Derives a solver [`ContactPadSpec`] positioned directly on the exterior surface
    /// defined by `local_anchor + unit(local_outward_normal) * surface_thickness_m`.
    pub fn to_contact_pad(&self) -> Result<ContactPadSpec, Error> {
        let (p, n) = self.surface_point_and_normal_f64()?;
        for (name, val) in [
            ("seat_weight", self.seat_weight),
            ("pen_weight", self.pen_weight),
            ("align_weight", self.align_weight),
            ("friction_mu", self.friction_mu),
            ("opposition_strength", self.opposition_strength),
        ] {
            if !val.is_finite() || val < 0.0 {
                return Err(rig_err(format!(
                    "LandmarkSurfaceSpec {name}={val} must be finite and >= 0.0"
                )));
            }
        }
        if !self.target_depth_m.is_finite() || self.target_depth_m.abs() > MAX_RIG_COORD {
            return Err(rig_err(format!(
                "LandmarkSurfaceSpec target_depth_m={} must be finite within ±{MAX_RIG_COORD}",
                self.target_depth_m
            )));
        }
        Ok(ContactPadSpec {
            bone_idx: self.bone_idx,
            local_point: Vec3::new(c0(p.x as f32), c0(p.y as f32), c0(p.z as f32)),
            local_normal: Vec3::new(c0(n.x as f32), c0(n.y as f32), c0(n.z as f32)),
            target_depth: c0(self.target_depth_m),
            seat_weight: c0(self.seat_weight),
            pen_weight: c0(self.pen_weight),
            align_weight: c0(self.align_weight),
            friction_mu: c0(self.friction_mu),
            opposition_strength: c0(self.opposition_strength),
            contact_enabled: self.contact_enabled,
        })
    }

    /// Derives an independent [`AttachmentSampleSphere`] witness probe centered at the
    /// exact same landmark surface point (set `probe_radius_m = 0.0` for a point probe).
    pub fn to_witness_probe(&self, probe_radius_m: f32) -> Result<AttachmentSampleSphere, Error> {
        if !probe_radius_m.is_finite() || !(0.0..=MAX_RIG_COORD).contains(&probe_radius_m) {
            return Err(rig_err(format!(
                "probe_radius_m={probe_radius_m} must be finite in 0.0..={MAX_RIG_COORD}"
            )));
        }
        let (p, _) = self.surface_point_and_normal_f64()?;
        Ok(AttachmentSampleSphere {
            bone_index: usize::from(self.bone_idx),
            local_point: Vec3::new(c0(p.x as f32), c0(p.y as f32), c0(p.z as f32)),
            radius: c0(probe_radius_m),
        })
    }
}

/// Deterministic IEEE-754 `atan2(y, x)` for `y >= 0.0` and any finite `x` (`(y, x) != (0, 0)`),
/// returning an angle in `[0.0, pi]` using only `+`, `-`, `*`, `/`, and `sqrt`.
fn atan2_nonneg_y_f64(y: f64, x: f64) -> f64 {
    if y <= 0.0 {
        return if x < 0.0 { std::f64::consts::PI } else { 0.0 };
    }
    if x == 0.0 {
        return std::f64::consts::FRAC_PI_2;
    }
    let ax = x.abs();
    let (mut t, flip) = if y > ax {
        (ax / y, true)
    } else {
        (y / ax, false)
    };
    for _ in 0..2 {
        t /= 1.0 + (1.0 + t * t).sqrt();
    }
    let t2 = t * t;
    let (mut sum, mut term) = (0.0_f64, t);
    for n in 0..14_u32 {
        sum += term / f64::from(2 * n + 1);
        term *= -t2;
    }
    let first_quad = if flip {
        std::f64::consts::FRAC_PI_2 - sum * 4.0
    } else {
        sum * 4.0
    };
    if x < 0.0 {
        std::f64::consts::PI - first_quad
    } else {
        first_quad
    }
}

/// Per-pad drift diagnostic produced by [`audit_contact_pads_against_landmarks`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PadDriftDiagnostic {
    /// Index of the audited pad/landmark pair.
    pub pad_index: usize,
    /// Expected bone index from the landmark specification.
    pub bone_index: u16,
    /// Signed offset along the landmark outward normal (`pad - expected`, in `m`;
    /// negative means the pad sits buried inside the current surface thickness).
    pub normal_drift_m: f64,
    /// Non-negative tangential offset perpendicular to the landmark outward normal (`m`).
    pub tangential_drift_m: f64,
    /// Euclidean distance `|pad.local_point - expected_surface_point|` (`m`).
    pub total_drift_m: f64,
    /// Angular deviation between `pad.local_normal` and the landmark outward normal (`deg`,
    /// in `[0.0, 180.0]`; `180.0` if `pad.local_normal` is degenerate/zero).
    pub normal_angle_drift_deg: f64,
    /// `true` when `(|pad.local_normal|^2 - 1.0).abs() > 1e-4` (violating `scrim-anim`'s
    /// solver unit-normal requirement).
    pub normal_non_unit: bool,
    /// `true` when `pad.contact_enabled != landmark.contact_enabled`.
    pub contact_enabled_mismatch: bool,
    /// `true` when `pad.bone_idx != landmark.bone_idx`, `total_drift_m > max_drift_m`,
    /// `normal_non_unit`, `normal_angle_drift_deg > max_normal_drift_deg`, or
    /// `contact_enabled_mismatch`.
    pub stale: bool,
}

/// Summary report emitted by [`audit_contact_pads_against_landmarks`].
#[derive(Clone, Debug, PartialEq)]
pub struct RigPadAuditReport {
    /// Total number of pad/landmark pairs audited.
    pub checked_pads: usize,
    /// Number of pairs flagged as stale (`stale == true`).
    pub stale_count: usize,
    /// Maximum Euclidean position drift observed across all audited pairs (`m`).
    pub max_drift_m: f64,
    /// Maximum normal angle drift observed across all audited pairs (`deg`).
    pub max_normal_drift_deg: f64,
    /// Per-pad diagnostics in input index order.
    pub diagnostics: Vec<PadDriftDiagnostic>,
}

/// Audits solver [`ContactPadSpec`] entries against their corresponding [`LandmarkSurfaceSpec`]
/// ground truth, flagging any pad whose bone index changed, whose `local_point` drifted by
/// more than `max_drift_m`, whose `local_normal` is non-unit or drifted by more than
/// `max_normal_drift_deg`, or whose `contact_enabled` flag diverges from its landmark.
pub fn audit_contact_pads_against_landmarks(
    pads: &[ContactPadSpec],
    landmarks: &[LandmarkSurfaceSpec],
    max_drift_m: f64,
    max_normal_drift_deg: f64,
) -> Result<RigPadAuditReport, Error> {
    if pads.len() != landmarks.len() {
        return Err(rig_err(format!(
            "audit_contact_pads_against_landmarks: {} pads vs {} landmarks (lengths must match)",
            pads.len(),
            landmarks.len()
        )));
    }
    if !max_drift_m.is_finite() || !(0.0..=f64::from(MAX_RIG_COORD)).contains(&max_drift_m) {
        return Err(rig_err(format!(
            "max_drift_m={max_drift_m} must be finite in 0.0..={MAX_RIG_COORD}"
        )));
    }
    if !max_normal_drift_deg.is_finite() || !(0.0..=180.0).contains(&max_normal_drift_deg) {
        return Err(rig_err(format!(
            "max_normal_drift_deg={max_normal_drift_deg} must be finite in 0.0..=180.0"
        )));
    }

    let mut diagnostics = Vec::with_capacity(pads.len());
    let mut stale_count = 0usize;
    let mut max_observed = 0.0_f64;
    let mut max_normal_deg = 0.0_f64;

    for (idx, (pad, lm)) in pads.iter().zip(landmarks.iter()).enumerate() {
        if !pad.local_point.is_finite()
            || pad.local_point.x.abs() > MAX_RIG_COORD
            || pad.local_point.y.abs() > MAX_RIG_COORD
            || pad.local_point.z.abs() > MAX_RIG_COORD
        {
            return Err(rig_err(format!(
                "pad[{idx}].local_point ({:?}) must be finite within ±{MAX_RIG_COORD}",
                pad.local_point
            )));
        }
        if !pad.local_normal.is_finite() {
            return Err(rig_err(format!(
                "pad[{idx}].local_normal ({:?}) must be finite",
                pad.local_normal
            )));
        }
        let (expected_p, expected_n) = lm.surface_point_and_normal_f64()?;
        let delta = pad.local_point.as_dvec3() - expected_p;
        let normal_drift = delta.dot(expected_n);
        let tang_vec = delta - expected_n * normal_drift;
        let tangential_drift = tang_vec.length_squared().sqrt();
        let total_drift = delta.length_squared().sqrt();

        let pad_n_raw = pad.local_normal.as_dvec3();
        let pad_n_len_sq = pad_n_raw.length_squared();
        let normal_non_unit = !pad_n_len_sq.is_finite() || (pad_n_len_sq - 1.0).abs() > 1e-4;
        let normal_angle_drift_deg = if !pad_n_len_sq.is_finite() || pad_n_len_sq <= 1e-12 {
            180.0
        } else {
            let pad_n = pad_n_raw / pad_n_len_sq.sqrt();
            let sin_a = pad_n.cross(expected_n).length_squared().sqrt();
            let cos_a = pad_n.dot(expected_n);
            atan2_nonneg_y_f64(sin_a, cos_a) * (180.0 / std::f64::consts::PI)
        };
        let contact_enabled_mismatch = pad.contact_enabled != lm.contact_enabled;

        let stale = pad.bone_idx != lm.bone_idx
            || total_drift > max_drift_m
            || normal_non_unit
            || normal_angle_drift_deg > max_normal_drift_deg
            || contact_enabled_mismatch;
        if stale {
            stale_count += 1;
        }
        if total_drift > max_observed {
            max_observed = total_drift;
        }
        if normal_angle_drift_deg > max_normal_deg {
            max_normal_deg = normal_angle_drift_deg;
        }
        diagnostics.push(PadDriftDiagnostic {
            pad_index: idx,
            bone_index: lm.bone_idx,
            normal_drift_m: canonical_f64(normal_drift),
            tangential_drift_m: canonical_f64(tangential_drift),
            total_drift_m: canonical_f64(total_drift),
            normal_angle_drift_deg: canonical_f64(normal_angle_drift_deg),
            normal_non_unit,
            contact_enabled_mismatch,
            stale,
        });
    }

    Ok(RigPadAuditReport {
        checked_pads: pads.len(),
        stale_count,
        max_drift_m: canonical_f64(max_observed),
        max_normal_drift_deg: canonical_f64(max_normal_deg),
        diagnostics,
    })
}
