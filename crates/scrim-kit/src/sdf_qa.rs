//! Streaming deformed-vertex and world-space point-vs-SDF clearance QA (`#143`).
//!
//! # Scope & Explicit Boundary
//! [`PointSdfClearanceAccumulator`] measures signed distance from **discrete
//! world-space point samples** (such as final LBS/DQS-deformed surface vertices
//! produced by `scrim_render_ir::skin_vertices_dqs_into`) against a prepared
//! [`scrim_math::sdf::ValidatedSdf`] at each evaluated frame.
//!
//! **What this catches:** skinning bulges, elbow/knuckle creases, and soft-tissue
//! deformations that penetrate an analytical SDF even when rigid bone probes
//! (such as `scrim_anim::MotionAnalyzer::attachment_sdf_clearance`) still report
//! positive clearance (for example, `+3 mm` rigid probe vs. `-16 mm` DQS vertex).
//!
//! **What this does NOT certify:**
//! - Triangle interiors between sampled vertices (subdivide or add interior samples
//!   if large triangles span thin obstacles).
//! - Continuous **swept volumes** between discrete frames (for example, a fast
//!   120 Hz release whose held and next frames are each clear while the segment
//!   connecting consecutive deformed vertex positions crosses the prop).
//! - True interior penetration depth inside overlapping `SdfNode::Union` children
//!   (a union evaluates the minimum child distance and returns that child's witness).

use scrim_core::Error;
use scrim_math::bits::canonical_f64;
use scrim_math::glam::{DVec3, Quat, Vec3};
use scrim_math::sdf::ValidatedSdf;
use scrim_render_ir::Vertex;

/// Maximum finite coordinate or tolerance magnitude accepted by [`PointSdfClearanceAccumulator`] (`m`).
pub const MAX_QA_COORD: f64 = 100_000.0;

#[inline]
fn range_err(msg: impl Into<String>) -> Error {
    Error::new("E-RANGE", msg)
}

#[inline]
fn split_sum(a: DVec3, b: DVec3) -> (DVec3, DVec3) {
    let sum = a + b;
    let from_b = sum - a;
    (sum, (a - (sum - from_b)) + (b - from_b))
}

/// First occurrence of the minimum signed distance observed across all pushed samples.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WorstPointClearance {
    /// Caller-supplied frame index where the worst sample occurred.
    pub frame_index: usize,
    /// Stable caller-supplied sample identifier (for example, vertex index).
    pub sample_id: u32,
    /// World-space sample position (`m`), canonicalized (`-0.0` -> `+0.0`).
    pub world_position: [f64; 3],
    /// Closest point on the SDF surface returned by `ValidatedSdf` (`m`).
    pub closest_point: [f64; 3],
    /// Signed distance at `world_position` (`m`; negative indicates penetration).
    pub signed_distance_m: f64,
}

/// Summary report emitted by [`PointSdfClearanceAccumulator`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SdfPointClearanceReport {
    /// Total number of point samples evaluated across all frames.
    pub evaluated_samples: usize,
    /// Number of samples strictly deeper than `-tolerance_m` (`signed_distance_m < -tolerance_m`).
    pub violation_count: usize,
    /// Non-negative penetration tolerance (`m`) configured on the accumulator.
    pub tolerance_m: f64,
    /// Minimum signed distance (`m`) across all evaluated samples, or `None` if `evaluated_samples == 0`.
    pub min_signed_distance_m: Option<f64>,
    /// Deterministic first-occurrence witness of `min_signed_distance_m`, if any sample was evaluated.
    pub worst: Option<WorstPointClearance>,
}

/// Streaming deterministic world-space point-vs-SDF clearance accumulator (`f64`).
///
/// Accumulates signed distances over arbitrary frames without storing per-frame point clouds
/// or coupling `scrim-anim` to `scrim-render`. Ties on `min_signed_distance_m` break strictly
/// by earliest push order (`d < current_min`).
#[derive(Clone, Debug, PartialEq)]
pub struct PointSdfClearanceAccumulator {
    tolerance_m: f64,
    evaluated_samples: usize,
    violation_count: usize,
    min_signed_distance_m: Option<f64>,
    worst: Option<WorstPointClearance>,
}

impl PointSdfClearanceAccumulator {
    /// Creates an empty accumulator flagging samples with `signed_distance_m < -tolerance_m`.
    ///
    /// Pass `0.0` to flag every strictly negative penetration (exact `0.0` grazing contact
    /// does not count as a violation).
    pub fn new(tolerance_m: f64) -> Result<Self, Error> {
        if !tolerance_m.is_finite() || !(0.0..=MAX_QA_COORD).contains(&tolerance_m) {
            return Err(range_err(format!(
                "PointSdfClearanceAccumulator tolerance_m={tolerance_m} must be finite in 0.0..={MAX_QA_COORD}"
            )));
        }
        Ok(Self {
            tolerance_m: canonical_f64(tolerance_m),
            evaluated_samples: 0,
            violation_count: 0,
            min_signed_distance_m: None,
            worst: None,
        })
    }

    /// Evaluates one world-space point sample against `sdf` and updates aggregate metrics.
    pub fn push_sample(
        &mut self,
        frame_index: usize,
        sample_id: u32,
        world_position: [f64; 3],
        sdf: &ValidatedSdf,
    ) -> Result<f64, Error> {
        self.push_sample_with_offset(frame_index, sample_id, world_position, [0.0; 3], sdf)
    }

    fn push_sample_with_offset(
        &mut self,
        frame_index: usize,
        sample_id: u32,
        world_position: [f64; 3],
        residual_offset: [f64; 3],
        sdf: &ValidatedSdf,
    ) -> Result<f64, Error> {
        for (axis, &c) in world_position.iter().enumerate() {
            if !c.is_finite() || c.abs() > MAX_QA_COORD {
                return Err(range_err(format!(
                    "sdf_qa frame {frame_index} sample {sample_id} axis[{axis}]={c} must be finite within ±{MAX_QA_COORD}"
                )));
            }
        }
        if !residual_offset.iter().all(|v| v.is_finite()) {
            return Err(range_err(format!(
                "sdf_qa frame {frame_index} sample {sample_id} residual offset must be finite"
            )));
        }

        let pos = world_position.map(canonical_f64);
        let hit = sdf.query_with_offset(pos, residual_offset).map_err(|e| {
            range_err(format!(
                "sdf_qa frame {frame_index} sample {sample_id}: {e}"
            ))
        })?;
        let dist = canonical_f64(hit.signed_distance);
        let closest = hit.closest_point.map(canonical_f64);
        if !dist.is_finite() || !closest.iter().all(|v| v.is_finite()) {
            return Err(range_err(format!(
                "sdf_qa frame {frame_index} sample {sample_id} produced non-finite SDF query output"
            )));
        }

        self.evaluated_samples = self
            .evaluated_samples
            .checked_add(1)
            .ok_or_else(|| range_err("sdf_qa evaluated_samples overflow"))?;
        if dist < -self.tolerance_m {
            self.violation_count += 1;
        }
        if self.min_signed_distance_m.is_none_or(|prev| dist < prev) {
            self.min_signed_distance_m = Some(dist);
            self.worst = Some(WorstPointClearance {
                frame_index,
                sample_id,
                world_position: pos,
                closest_point: closest,
                signed_distance_m: dist,
            });
        }
        Ok(dist)
    }

    /// Evaluates an iterator of `(sample_id, world_position)` samples for `frame_index`.
    ///
    /// Returns the number of samples evaluated in this call.
    pub fn push_points_frame<I>(
        &mut self,
        frame_index: usize,
        points: I,
        sdf: &ValidatedSdf,
    ) -> Result<usize, Error>
    where
        I: IntoIterator<Item = (u32, [f64; 3])>,
    {
        let mut count = 0usize;
        for (sample_id, pos) in points {
            self.push_sample(frame_index, sample_id, pos, sdf)?;
            count += 1;
        }
        Ok(count)
    }

    /// Transforms a slice of deformed model-space [`Vertex`] positions into world space
    /// using `(body_translation, body_rotation, body_scale)` in `f64` (with TwoSum
    /// residual precision for millimeter clearances at large world translations) and
    /// evaluates every vertex against `sdf` using `sample_id = vertex_index as u32`.
    pub fn push_deformed_vertices(
        &mut self,
        frame_index: usize,
        body_translation: Vec3,
        body_rotation: Quat,
        body_scale: Vec3,
        vertices: &[Vertex],
        sdf: &ValidatedSdf,
    ) -> Result<usize, Error> {
        if !body_translation
            .to_array()
            .into_iter()
            .all(|v| v.is_finite() && f64::from(v).abs() <= MAX_QA_COORD)
        {
            return Err(range_err(format!(
                "sdf_qa frame {frame_index}: body_translation must be finite within ±{MAX_QA_COORD}"
            )));
        }
        if !body_scale
            .to_array()
            .into_iter()
            .all(|v| v.is_finite() && f64::from(v).abs() <= MAX_QA_COORD)
        {
            return Err(range_err(format!(
                "sdf_qa frame {frame_index}: body_scale must be finite within ±{MAX_QA_COORD}"
            )));
        }
        let rot_d = body_rotation.as_dquat();
        let rot_len_sq = rot_d.length_squared();
        if !rot_len_sq.is_finite() || (rot_len_sq - 1.0).abs() > 1e-3 {
            return Err(range_err(format!(
                "sdf_qa frame {frame_index}: body_rotation must be finite and unit-length (|q|^2={rot_len_sq})"
            )));
        }
        let rot_unit = rot_d.normalize();
        let body_t = body_translation.as_dvec3();
        let body_s = body_scale.as_dvec3();

        if vertices.len() > (u32::MAX as usize) {
            return Err(range_err(format!(
                "sdf_qa frame {frame_index}: vertex count {} exceeds u32 sample_id range",
                vertices.len()
            )));
        }

        for (vi, v) in vertices.iter().enumerate() {
            if !v
                .position
                .iter()
                .all(|&c| c.is_finite() && f64::from(c).abs() <= MAX_QA_COORD)
            {
                return Err(range_err(format!(
                    "sdf_qa frame {frame_index}: vertex[{vi}] position must be finite within ±{MAX_QA_COORD}"
                )));
            }
            let local = DVec3::new(
                f64::from(v.position[0]) * body_s.x,
                f64::from(v.position[1]) * body_s.y,
                f64::from(v.position[2]) * body_s.z,
            );
            let rotated = rot_unit * local;
            let (world_pos, residual) = split_sum(body_t, rotated);
            self.push_sample_with_offset(
                frame_index,
                vi as u32,
                world_pos.to_array(),
                residual.to_array(),
                sdf,
            )?;
        }
        Ok(vertices.len())
    }

    /// Returns a snapshot of the current clearance report without consuming the accumulator.
    #[must_use]
    pub fn report(&self) -> SdfPointClearanceReport {
        SdfPointClearanceReport {
            evaluated_samples: self.evaluated_samples,
            violation_count: self.violation_count,
            tolerance_m: self.tolerance_m,
            min_signed_distance_m: self.min_signed_distance_m,
            worst: self.worst,
        }
    }

    /// Consumes the accumulator and returns the final [`SdfPointClearanceReport`].
    #[must_use]
    pub fn finish(self) -> SdfPointClearanceReport {
        self.report()
    }
}
