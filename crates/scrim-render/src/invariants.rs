//! Machine-checkable visual and spatial invariants over rendered frames and clips.
//!
//! Designed so coding agents can detect broken renders (blank frames, frozen
//! scenes, off-screen/clipped subjects, floating/sinking entities, interpenetrating
//! solid geometry) programmatically with exact tick and coordinate diagnostics.
//! Zero-sample and zero-match checks always fail loudly — never vacuously pass.

use crate::image::{ImageMetrics, RenderedImage};
use crate::ir::{Frame, ProjectedInstance, render_err};
use scrim_core::Error;
use serde::{Deserialize, Serialize};

/// One rendered frame paired with its validated [`Frame`] Render IR.
#[derive(Clone, Copy, Debug)]
pub struct FrameSample<'a> {
    pub frame: &'a Frame,
    pub image: &'a RenderedImage,
}

/// Machine-checkable visual invariant specification.
///
/// Label selectors (`label`, `label_a`, `label_b`) support either exact label
/// equality (e.g. `"beacon"`) or a trailing `*` prefix wildcard (e.g. `"rover*"`
/// matches `"rover_0"`, `"rover_1"`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum VisualCheck {
    /// Rejects flat/uniform or blacked-out frames.
    NotBlank {
        min_luma_std: f64,
        min_mean_luma: f64,
    },
    /// Asserts that at least one consecutive pair of frames in a clip exhibits
    /// visible pixel change above both thresholds. Requires `>= 2` frames.
    MotionDetected {
        min_diff_fraction: f64,
        min_mean_abs_error: f64,
    },
    /// Asserts that every instance matching `label` is visible inside the viewport
    /// with at least `min_coverage_pct` screen area (and optionally unclipped).
    ///
    /// Note: measures frustum projection bounds (not pixel-level occlusion by foreground meshes).
    SubjectVisible {
        label: String,
        min_coverage_pct: f32,
        require_unclipped: bool,
    },
    /// Asserts that every instance matching `label` rests on `ground_y` within
    /// `[-max_penetration, +max_gap]` meters (catches floating and floor-clipping bugs).
    ///
    /// Note: uses the world-space AABB transformed from local bounds; rotating a sphere,
    /// cylinder, or capsule off-axis conservatively inflates its AABB by up to `sqrt(2)`.
    Grounded {
        label: String,
        ground_y: f32,
        max_gap: f32,
        max_penetration: f32,
    },
    /// Asserts that no pair of distinct instances matching `label_a` and `label_b`
    /// have world-space AABBs overlapping strictly beyond `margin` on all 3 axes.
    NoAabbOverlap {
        label_a: String,
        label_b: String,
        margin: f32,
    },
}

impl VisualCheck {
    /// Default non-blank check (`min_luma_std = 0.015`, `min_mean_luma = 0.02`).
    pub fn not_blank() -> Self {
        Self::NotBlank {
            min_luma_std: 0.015,
            min_mean_luma: 0.02,
        }
    }

    /// Default motion detection check across a clip (`min_diff_fraction = 0.002`, `min_mean_abs_error = 0.001`).
    pub fn motion_detected() -> Self {
        Self::MotionDetected {
            min_diff_fraction: 0.002,
            min_mean_abs_error: 0.001,
        }
    }

    /// Validates all numeric thresholds and label patterns before evaluation.
    pub fn validate(&self) -> Result<(), Error> {
        match self {
            Self::NotBlank {
                min_luma_std,
                min_mean_luma,
            } => {
                if !min_luma_std.is_finite() || *min_luma_std < 0.0 || *min_luma_std > 1.0 {
                    return Err(render_err(format!(
                        "NotBlank.min_luma_std = {min_luma_std} must be finite in [0.0, 1.0]"
                    )));
                }
                if !min_mean_luma.is_finite() || *min_mean_luma < 0.0 || *min_mean_luma > 1.0 {
                    return Err(render_err(format!(
                        "NotBlank.min_mean_luma = {min_mean_luma} must be finite in [0.0, 1.0]"
                    )));
                }
                if *min_luma_std == 0.0 && *min_mean_luma == 0.0 {
                    return Err(render_err(
                        "NotBlank requires at least one of min_luma_std or min_mean_luma to be > 0.0",
                    ));
                }
            }
            Self::MotionDetected {
                min_diff_fraction,
                min_mean_abs_error,
            } => {
                if !min_diff_fraction.is_finite()
                    || *min_diff_fraction <= 0.0
                    || *min_diff_fraction > 1.0
                {
                    return Err(render_err(format!(
                        "MotionDetected.min_diff_fraction = {min_diff_fraction} must be finite in (0.0, 1.0]"
                    )));
                }
                if !min_mean_abs_error.is_finite()
                    || *min_mean_abs_error <= 0.0
                    || *min_mean_abs_error > 1.0
                {
                    return Err(render_err(format!(
                        "MotionDetected.min_mean_abs_error = {min_mean_abs_error} must be finite in (0.0, 1.0]"
                    )));
                }
            }
            Self::SubjectVisible {
                label,
                min_coverage_pct,
                ..
            } => {
                validate_selector("SubjectVisible.label", label)?;
                if !min_coverage_pct.is_finite()
                    || *min_coverage_pct <= 0.0
                    || *min_coverage_pct > 100.0
                {
                    return Err(render_err(format!(
                        "SubjectVisible.min_coverage_pct = {min_coverage_pct} must be finite in (0.0, 100.0]"
                    )));
                }
            }
            Self::Grounded {
                label,
                ground_y,
                max_gap,
                max_penetration,
            } => {
                validate_selector("Grounded.label", label)?;
                if !ground_y.is_finite() {
                    return Err(render_err("Grounded.ground_y must be finite"));
                }
                if !max_gap.is_finite() || *max_gap < 0.0 {
                    return Err(render_err(format!(
                        "Grounded.max_gap = {max_gap} must be finite and >= 0.0"
                    )));
                }
                if !max_penetration.is_finite() || *max_penetration < 0.0 {
                    return Err(render_err(format!(
                        "Grounded.max_penetration = {max_penetration} must be finite and >= 0.0"
                    )));
                }
            }
            Self::NoAabbOverlap {
                label_a,
                label_b,
                margin,
            } => {
                validate_selector("NoAabbOverlap.label_a", label_a)?;
                validate_selector("NoAabbOverlap.label_b", label_b)?;
                if !margin.is_finite() || *margin < 0.0 {
                    return Err(render_err(format!(
                        "NoAabbOverlap.margin = {margin} must be finite and >= 0.0"
                    )));
                }
            }
        }
        Ok(())
    }

    fn summary_name(&self) -> String {
        match self {
            Self::NotBlank { .. } => "not_blank".to_string(),
            Self::MotionDetected { .. } => "motion_detected".to_string(),
            Self::SubjectVisible { label, .. } => format!("subject_visible({label})"),
            Self::Grounded { label, .. } => format!("grounded({label})"),
            Self::NoAabbOverlap {
                label_a, label_b, ..
            } => format!("no_aabb_overlap({label_a}, {label_b})"),
        }
    }
}

/// Result of evaluating one [`VisualCheck`] over a frame or clip.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct VisualCheckResult {
    pub check: String,
    pub passed: bool,
    pub first_failed_tick: Option<u64>,
    pub detail: String,
    pub checked_samples: usize,
}

/// Evaluates `checks` on a single rendered frame sample.
pub fn evaluate_frame_checks(
    sample: &FrameSample<'_>,
    checks: &[VisualCheck],
) -> Result<Vec<VisualCheckResult>, Error> {
    evaluate_clip_checks(std::slice::from_ref(sample), checks)
}

/// Evaluates `checks` across an ordered sequence of rendered frames.
///
/// Fails with `E-RENDER` if `samples` is empty, `checks` is empty, ticks are
/// out of order (`tick < prev_tick`), or any check configuration is invalid.
pub fn evaluate_clip_checks(
    samples: &[FrameSample<'_>],
    checks: &[VisualCheck],
) -> Result<Vec<VisualCheckResult>, Error> {
    if samples.is_empty() {
        return Err(render_err(
            "visual checks require at least 1 rendered frame sample (got 0)",
        ));
    }
    if checks.is_empty() {
        return Err(render_err(
            "visual checks require at least 1 VisualCheck (got 0)",
        ));
    }
    for check in checks {
        check.validate()?;
    }

    // Precompute validated metrics and projected screen bounding boxes once per sample.
    let mut precomputed = Vec::with_capacity(samples.len());
    let mut prev_tick: Option<u64> = None;
    for s in samples {
        if let Some(prev) = prev_tick
            && s.frame.tick < prev
        {
            return Err(render_err(format!(
                "visual check samples must be ordered by non-decreasing tick (saw tick {} after tick {prev})",
                s.frame.tick
            )));
        }
        prev_tick = Some(s.frame.tick);
        let metrics = s.image.metrics();
        let projected = s
            .frame
            .project_instances(s.image.width(), s.image.height())?;
        precomputed.push(ProjectedSample {
            tick: s.frame.tick,
            image: s.image,
            metrics,
            projected,
        });
    }
    evaluate_projected_checks(&precomputed, checks)
}

// The clip command can release source meshes, palettes and textures at the
// end of each tick. Only the rendered image and these measurements survive.
pub(crate) struct ProjectedSample<'a> {
    pub tick: u64,
    pub image: &'a RenderedImage,
    pub metrics: ImageMetrics,
    pub projected: Vec<ProjectedInstance>,
}

// Both callers supply ordered samples and validated checks.
pub(crate) fn evaluate_projected_checks(
    samples: &[ProjectedSample<'_>],
    checks: &[VisualCheck],
) -> Result<Vec<VisualCheckResult>, Error> {
    debug_assert!(!samples.is_empty() && samples.windows(2).all(|p| p[0].tick <= p[1].tick));
    let mut results = Vec::with_capacity(checks.len());
    for check in checks {
        let res = match check {
            VisualCheck::NotBlank {
                min_luma_std,
                min_mean_luma,
            } => eval_not_blank(samples, *min_luma_std, *min_mean_luma),
            VisualCheck::MotionDetected {
                min_diff_fraction,
                min_mean_abs_error,
            } => eval_motion_detected(samples, *min_diff_fraction, *min_mean_abs_error)?,
            VisualCheck::SubjectVisible {
                label,
                min_coverage_pct,
                require_unclipped,
            } => eval_subject_visible(samples, label, *min_coverage_pct, *require_unclipped),
            VisualCheck::Grounded {
                label,
                ground_y,
                max_gap,
                max_penetration,
            } => eval_grounded(samples, label, *ground_y, *max_gap, *max_penetration),
            VisualCheck::NoAabbOverlap {
                label_a,
                label_b,
                margin,
            } => eval_no_aabb_overlap(samples, label_a, label_b, *margin),
        };
        results.push(VisualCheckResult {
            check: check.summary_name(),
            ..res
        });
    }
    Ok(results)
}

/// Returns true iff `results` is non-empty and every evaluated check passed.
pub fn all_passed(results: &[VisualCheckResult]) -> bool {
    !results.is_empty() && results.iter().all(|r| r.passed)
}

fn eval_not_blank(
    samples: &[ProjectedSample<'_>],
    min_luma_std: f64,
    min_mean_luma: f64,
) -> VisualCheckResult {
    let mut worst_std = f64::INFINITY;
    let mut worst_mean = f64::INFINITY;
    for ProjectedSample {
        tick, metrics: m, ..
    } in samples
    {
        if m.luma_std < worst_std {
            worst_std = m.luma_std;
        }
        if m.mean_luma < worst_mean {
            worst_mean = m.mean_luma;
        }
        let mut reasons = Vec::new();
        if min_luma_std > 0.0 && m.is_blank {
            reasons.push(format!(
                "flat/uniform frame (luma range=[{:.4}, {:.4}])",
                m.min_luma, m.max_luma
            ));
        }
        if m.luma_std < min_luma_std {
            reasons.push(format!(
                "luma_std={:.4} < min_luma_std={min_luma_std:.4}",
                m.luma_std
            ));
        }
        if m.mean_luma < min_mean_luma {
            reasons.push(format!(
                "mean_luma={:.4} < min_mean_luma={min_mean_luma:.4}",
                m.mean_luma
            ));
        }
        if !reasons.is_empty() {
            return VisualCheckResult {
                check: String::new(),
                passed: false,
                first_failed_tick: Some(*tick),
                detail: format!("tick {tick}: frame appears blank ({})", reasons.join("; ")),
                checked_samples: samples.len(),
            };
        }
    }
    VisualCheckResult {
        check: String::new(),
        passed: true,
        first_failed_tick: None,
        detail: format!(
            "all {} frames non-blank (min luma_std={worst_std:.4}, min mean_luma={worst_mean:.4})",
            samples.len()
        ),
        checked_samples: samples.len(),
    }
}

fn eval_motion_detected(
    samples: &[ProjectedSample<'_>],
    min_diff_fraction: f64,
    min_mean_abs_error: f64,
) -> Result<VisualCheckResult, Error> {
    if samples.len() < 2 {
        return Ok(VisualCheckResult {
            check: String::new(),
            passed: false,
            first_failed_tick: Some(samples[0].tick),
            detail: format!(
                "motion_detected requires >= 2 frames to compare, got {}",
                samples.len()
            ),
            checked_samples: samples.len(),
        });
    }
    let mut peak_frac = 0.0_f64;
    let mut peak_mae = 0.0_f64;
    let mut pair_passed = false;
    for pair in samples.windows(2) {
        let diff = pair[0].image.diff(pair[1].image)?;
        if diff.diff_fraction > peak_frac {
            peak_frac = diff.diff_fraction;
        }
        if diff.mean_abs_error > peak_mae {
            peak_mae = diff.mean_abs_error;
        }
        if diff.diff_fraction >= min_diff_fraction && diff.mean_abs_error >= min_mean_abs_error {
            pair_passed = true;
        }
    }
    if pair_passed {
        Ok(VisualCheckResult {
            check: String::new(),
            passed: true,
            first_failed_tick: None,
            detail: format!(
                "motion confirmed across {} frame pairs (peak diff_fraction={peak_frac:.4}, peak mae={peak_mae:.4})",
                samples.len() - 1
            ),
            checked_samples: samples.len(),
        })
    } else {
        Ok(VisualCheckResult {
            check: String::new(),
            passed: false,
            first_failed_tick: Some(samples[samples.len() - 1].tick),
            detail: format!(
                "no visible motion across {} frame pairs (peak diff_fraction={peak_frac:.4} vs threshold {min_diff_fraction:.4}, peak mae={peak_mae:.4} vs threshold {min_mean_abs_error:.4})",
                samples.len() - 1
            ),
            checked_samples: samples.len(),
        })
    }
}

fn eval_subject_visible(
    samples: &[ProjectedSample<'_>],
    pattern: &str,
    min_coverage_pct: f32,
    require_unclipped: bool,
) -> VisualCheckResult {
    let mut min_cov_seen = f32::INFINITY;
    let mut matched_total = 0usize;
    for ProjectedSample {
        tick, projected, ..
    } in samples
    {
        let mut matched_frame = 0usize;
        for inst in projected {
            if !label_matches(pattern, &inst.label) {
                continue;
            }
            matched_frame += 1;
            matched_total += 1;
            if inst.coverage_pct < min_cov_seen {
                min_cov_seen = inst.coverage_pct;
            }
            if !inst.on_screen {
                return VisualCheckResult {
                    check: String::new(),
                    passed: false,
                    first_failed_tick: Some(*tick),
                    detail: format!(
                        "tick {tick}: instance {:?} (id={}) is off-screen (world_aabb=[{:.2},{:.2},{:.2}]..[{:.2},{:.2},{:.2}])",
                        inst.label,
                        inst.id,
                        inst.world_aabb.min.x,
                        inst.world_aabb.min.y,
                        inst.world_aabb.min.z,
                        inst.world_aabb.max.x,
                        inst.world_aabb.max.y,
                        inst.world_aabb.max.z
                    ),
                    checked_samples: samples.len(),
                };
            }
            if inst.coverage_pct < min_coverage_pct {
                return VisualCheckResult {
                    check: String::new(),
                    passed: false,
                    first_failed_tick: Some(*tick),
                    detail: format!(
                        "tick {tick}: instance {:?} (id={}) coverage {:.3}% < required {:.3}% (screen_bbox={:?})",
                        inst.label, inst.id, inst.coverage_pct, min_coverage_pct, inst.screen_bbox
                    ),
                    checked_samples: samples.len(),
                };
            }
            if require_unclipped && inst.clipped {
                return VisualCheckResult {
                    check: String::new(),
                    passed: false,
                    first_failed_tick: Some(*tick),
                    detail: format!(
                        "tick {tick}: instance {:?} (id={}) is clipped by camera frustum (screen_bbox={:?}, coverage={:.2}%)",
                        inst.label, inst.id, inst.screen_bbox, inst.coverage_pct
                    ),
                    checked_samples: samples.len(),
                };
            }
        }
        if matched_frame == 0 {
            return VisualCheckResult {
                check: String::new(),
                passed: false,
                first_failed_tick: Some(*tick),
                detail: format!(
                    "tick {tick}: no instance matched selector `{pattern}` (zero-match checks fail loudly)"
                ),
                checked_samples: samples.len(),
            };
        }
    }
    VisualCheckResult {
        check: String::new(),
        passed: true,
        first_failed_tick: None,
        detail: format!(
            "{matched_total} matched projections visible across {} frames (min coverage={min_cov_seen:.2}%)",
            samples.len()
        ),
        checked_samples: samples.len(),
    }
}

fn eval_grounded(
    samples: &[ProjectedSample<'_>],
    pattern: &str,
    ground_y: f32,
    max_gap: f32,
    max_penetration: f32,
) -> VisualCheckResult {
    let mut worst_abs_delta = 0.0_f32;
    let mut checked_instances = 0usize;
    for ProjectedSample {
        tick, projected, ..
    } in samples
    {
        let mut matched_frame = 0usize;
        for inst in projected {
            if !label_matches(pattern, &inst.label) {
                continue;
            }
            matched_frame += 1;
            checked_instances += 1;
            let delta = inst.world_aabb.min.y - ground_y;
            let abs_d = delta.abs();
            if abs_d > worst_abs_delta {
                worst_abs_delta = abs_d;
            }
            if delta > max_gap {
                return VisualCheckResult {
                    check: String::new(),
                    passed: false,
                    first_failed_tick: Some(*tick),
                    detail: format!(
                        "tick {tick}: instance {:?} (id={}) is floating {delta:.4}m above ground_y={ground_y:.3} (world_aabb.min.y={:.4}, max_gap={max_gap:.4})",
                        inst.label, inst.id, inst.world_aabb.min.y
                    ),
                    checked_samples: samples.len(),
                };
            }
            if delta < -max_penetration {
                return VisualCheckResult {
                    check: String::new(),
                    passed: false,
                    first_failed_tick: Some(*tick),
                    detail: format!(
                        "tick {tick}: instance {:?} (id={}) is sinking {:.4}m below ground_y={ground_y:.3} (world_aabb.min.y={:.4}, max_penetration={max_penetration:.4})",
                        inst.label, inst.id, -delta, inst.world_aabb.min.y
                    ),
                    checked_samples: samples.len(),
                };
            }
        }
        if matched_frame == 0 {
            return VisualCheckResult {
                check: String::new(),
                passed: false,
                first_failed_tick: Some(*tick),
                detail: format!(
                    "tick {tick}: no instance matched selector `{pattern}` (zero-match checks fail loudly)"
                ),
                checked_samples: samples.len(),
            };
        }
    }
    VisualCheckResult {
        check: String::new(),
        passed: true,
        first_failed_tick: None,
        detail: format!(
            "{checked_instances} matched instances grounded at y={ground_y:.3} across {} frames (max |delta|={worst_abs_delta:.4}m)",
            samples.len()
        ),
        checked_samples: samples.len(),
    }
}

fn eval_no_aabb_overlap(
    samples: &[ProjectedSample<'_>],
    pattern_a: &str,
    pattern_b: &str,
    margin: f32,
) -> VisualCheckResult {
    let mut pairs_checked = 0usize;
    for ProjectedSample {
        tick, projected, ..
    } in samples
    {
        let group_a: Vec<(usize, &ProjectedInstance)> = projected
            .iter()
            .enumerate()
            .filter(|(_, inst)| label_matches(pattern_a, &inst.label))
            .collect();
        let group_b: Vec<(usize, &ProjectedInstance)> = projected
            .iter()
            .enumerate()
            .filter(|(_, inst)| label_matches(pattern_b, &inst.label))
            .collect();

        if group_a.is_empty() || group_b.is_empty() {
            return VisualCheckResult {
                check: String::new(),
                passed: false,
                first_failed_tick: Some(*tick),
                detail: format!(
                    "tick {tick}: no_aabb_overlap({pattern_a}, {pattern_b}) matched {} vs {} instances (zero-match checks fail loudly)",
                    group_a.len(),
                    group_b.len()
                ),
                checked_samples: samples.len(),
            };
        }

        let mut frame_pairs = 0usize;
        for &(ia, a) in &group_a {
            for &(ib, b) in &group_b {
                if ia == ib {
                    continue;
                }
                if pattern_a == pattern_b && ia > ib {
                    continue;
                }
                frame_pairs += 1;
                pairs_checked += 1;
                if a.world_aabb.overlaps_with_margin(b.world_aabb, margin) {
                    return VisualCheckResult {
                        check: String::new(),
                        passed: false,
                        first_failed_tick: Some(*tick),
                        detail: format!(
                            "tick {tick}: {:?} (id={}, aabb=[{:.2},{:.2},{:.2}]..[{:.2},{:.2},{:.2}]) overlaps {:?} (id={}, aabb=[{:.2},{:.2},{:.2}]..[{:.2},{:.2},{:.2}]) with margin={margin:.4}",
                            a.label,
                            a.id,
                            a.world_aabb.min.x,
                            a.world_aabb.min.y,
                            a.world_aabb.min.z,
                            a.world_aabb.max.x,
                            a.world_aabb.max.y,
                            a.world_aabb.max.z,
                            b.label,
                            b.id,
                            b.world_aabb.min.x,
                            b.world_aabb.min.y,
                            b.world_aabb.min.z,
                            b.world_aabb.max.x,
                            b.world_aabb.max.y,
                            b.world_aabb.max.z
                        ),
                        checked_samples: samples.len(),
                    };
                }
            }
        }
        if frame_pairs == 0 {
            return VisualCheckResult {
                check: String::new(),
                passed: false,
                first_failed_tick: Some(*tick),
                detail: format!(
                    "tick {tick}: no_aabb_overlap({pattern_a}, {pattern_b}) formed 0 distinct instance pairs (need >= 2 distinct instances)"
                ),
                checked_samples: samples.len(),
            };
        }
    }
    VisualCheckResult {
        check: String::new(),
        passed: true,
        first_failed_tick: None,
        detail: format!(
            "{pairs_checked} distinct AABB pairs clear across {} frames (margin={margin:.4})",
            samples.len()
        ),
        checked_samples: samples.len(),
    }
}

fn validate_selector(field: &str, pattern: &str) -> Result<(), Error> {
    if pattern.is_empty() {
        return Err(render_err(format!("{field} must not be empty")));
    }
    if pattern.contains('*') && (!pattern.ends_with('*') || pattern.matches('*').count() > 1) {
        return Err(render_err(format!(
            "{field} = {pattern:?}: only a single trailing `*` prefix wildcard is supported"
        )));
    }
    Ok(())
}

fn label_matches(pattern: &str, label: &str) -> bool {
    if let Some(prefix) = pattern.strip_suffix('*') {
        label.starts_with(prefix)
    } else {
        label == pattern
    }
}
