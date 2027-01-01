//! CPU linear blend skinning for an existing position, normal and UV stream.
//!
//! Matrices are column-major model × inverse bind. All four indices address
//! the palette, even for zero weights. Normals use the cofactor of the
//! **blended** linear part, not a blend of transformed normals. No renderer,
//! graphics device or animation crate is required.

use super::{Aabb, MAX_VERTICES_PER_MESH, Vertex, c0, render_err};
use bytemuck::{Pod, Zeroable};
use scrim_core::Error;
use scrim_core::glam::Vec3;
use scrim_math::dmath;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Maximum number of transforms in one skin palette.
pub const MAX_SKIN_BONES: usize = 256;

/// One additional vertex stream with four u16 indices at byte 0 and
/// four f32 weights at byte 8. Direct uploads have a stride of 24 bytes.
/// Validate raw/deserialized data before upload.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize, Pod, Zeroable)]
pub struct SkinInfluence {
    pub joints: [u16; 4],
    pub weights: [f32; 4],
}
const _: () = assert!(std::mem::size_of::<SkinInfluence>() == 24);

fn sum([a, b, c, d]: [f32; 4]) -> f32 {
    (a + b) + (c + d)
}

impl SkinInfluence {
    /// Bind to one joint. The palette check is deferred until validation.
    pub const fn rigid(joint: u16) -> Self {
        Self {
            joints: [joint, 0, 0, 0],
            weights: [1., 0., 0., 0.],
        }
    }

    /// Bind to two joints with nonnegative relative weights.
    pub fn from_two(j0: u16, w0: f32, j1: u16, w1: f32) -> Result<Self, Error> {
        Self::try_normalized([j0, j1, 0, 0], [w0, w1, 0., 0.])
    }

    /// Normalize finite, nonnegative weights with nonzero total.
    /// Unlike a raw struct literal, this also checks the global index bound.
    pub fn try_normalized(joints: [u16; 4], weights: [f32; 4]) -> Result<Self, Error> {
        for (lane, joint) in joints.into_iter().enumerate() {
            if usize::from(joint) >= MAX_SKIN_BONES {
                return Err(render_err(format!(
                    "skin joint[{lane}]={joint} exceeds the palette index limit (< {MAX_SKIN_BONES})"
                )));
            }
        }
        // Scaling first covers subnormals and sums larger than f32::MAX.
        let mut largest = 0.;
        for (lane, w) in weights.into_iter().enumerate() {
            if !w.is_finite() || w < 0. {
                return Err(render_err(format!(
                    "skin weight[{lane}]={w} must be finite and nonnegative"
                )));
            }
            if w > largest {
                largest = w;
            }
        }
        if largest == 0. {
            return Err(render_err("skin weights cannot all be zero"));
        }
        let scaled = weights.map(|w| w / largest);
        let total = sum(scaled);
        Ok(Self {
            joints,
            weights: scaled.map(|w| c0(w / total)),
        })
    }
}

fn palette_size(len: usize) -> Result<(), Error> {
    if (1..=MAX_SKIN_BONES).contains(&len) {
        Ok(())
    } else {
        Err(render_err(format!(
            "skin palette length {len} outside 1..={MAX_SKIN_BONES}"
        )))
    }
}

/// Check every transform, including unused ones, for finite affine
/// coefficients and orientation-preserving linear parts. Bottom-row
/// tolerance is 1e-4. Reject a determinant indistinguishable from 1e-12
/// or smaller, even under severe cancellation.
pub fn validate_skin_palette(palette: &[[f32; 16]]) -> Result<(), Error> {
    palette_size(palette.len())?;
    for (i, m) in palette.iter().enumerate() {
        if !m.iter().all(|x| x.is_finite())
            || m[3].abs() > 1e-4
            || m[7].abs() > 1e-4
            || m[11].abs() > 1e-4
            || (m[15] - 1.).abs() > 1e-4
        {
            return Err(render_err(format!(
                "skin matrix[{i}] must be finite and affine"
            )));
        }
        if !positive_det([m[0], m[1], m[2]], [m[4], m[5], m[6]], [m[8], m[9], m[10]]) {
            return Err(render_err(format!(
                "skin matrix[{i}] needs positive determinant > 1e-12"
            )));
        }
    }
    Ok(())
}

/// Validate a full stream. The count must be in the vertex domain and
/// each row's four weights must sum to one to within 0.001.
pub fn validate_skin_influences(
    influences: &[SkinInfluence],
    palette_len: usize,
) -> Result<(), Error> {
    palette_size(palette_len)?;
    if !(1..=MAX_VERTICES_PER_MESH).contains(&influences.len()) {
        return Err(render_err(format!(
            "skin influence count {} outside 1..={MAX_VERTICES_PER_MESH}",
            influences.len()
        )));
    }
    for (i, v) in influences.iter().enumerate() {
        for (lane, (&j, &w)) in v.joints.iter().zip(&v.weights).enumerate() {
            if usize::from(j) >= palette_len {
                return Err(render_err(format!(
                    "skin influence[{i}] lane {lane} joint {j} outside palette length {palette_len}"
                )));
            }
            if !(w.is_finite() && w >= 0.) {
                return Err(render_err(format!(
                    "skin influence[{i}] lane {lane} needs a finite nonnegative weight"
                )));
            }
        }
        if (sum(v.weights) - 1.).abs() > 1e-3 {
            return Err(render_err(format!(
                "skin influence[{i}] weights must sum to one"
            )));
        }
    }
    Ok(())
}

type Triple = [f32; 3];

// a · (b × c). Products of two f32s are exact in f64. For six
// three-factor terms, allow one rounding per final product and five
// additions, with margin for summing the absolute values. Reject
// results indistinguishable from the requested floor, including when a
// nearly cancelled determinant rounds up across the positive threshold.
fn triple(a: Triple, b: Triple, c: Triple, floor: f64) -> f64 {
    let [x, y, z] = a.map(f64::from);
    let [p, q, r] = b.map(f64::from);
    let [u, v, w] = c.map(f64::from);
    let terms = [
        x * q * w,
        -x * r * v,
        y * r * u,
        -y * p * w,
        z * p * v,
        -z * q * u,
    ];
    let value = terms.iter().sum::<f64>();
    let magnitude = terms.map(f64::abs).iter().sum::<f64>();
    if value.abs() <= floor + 8. * f64::EPSILON * magnitude {
        0.
    } else {
        value
    }
}
fn positive_det(x: Triple, y: Triple, z: Triple) -> bool {
    let det = triple(x, y, z, 1e-12);
    det.is_finite() && det > 0.
}

fn apply(cols: [Triple; 3], [a, b, c]: Triple) -> Triple {
    std::array::from_fn(|k| (a * cols[0][k] + b * cols[1][k]) + c * cols[2][k])
}

// Explicit scalar order for host and wasm. Validation and output run
// exactly this same function over immutable inputs.
fn blend(inf: &SkinInfluence, palette: &[[f32; 16]]) -> [Triple; 4] {
    let m = inf.joints.map(|j| &palette[usize::from(j)]);
    let col = |i| {
        std::array::from_fn(|k| {
            let at = 4 * i + k;
            sum(std::array::from_fn(|l| inf.weights[l] * m[l][at]))
        })
    };
    std::array::from_fn(col)
}

fn transform(v: &Vertex, [x, y, z, t]: [Triple; 4]) -> Vertex {
    let p = apply([x, y, z], v.position);
    // Row i of the cofactor matrix is row i+1 crossed with row i+2.
    let row = |i: usize| [x[i], y[i], z[i]];
    let n =
        std::array::from_fn(|i| triple(v.normal, row((i + 1) % 3), row((i + 2) % 3), 0.) as f32);
    Vertex::new(std::array::from_fn(|k| p[k] + t[k]), n, v.uv)
}

fn norm_sq([x, y, z]: Triple) -> f32 {
    (x * x + y * y) + z * z
}

/// Deform bind vertices into a caller-owned buffer, retaining UVs.
/// Keep the original index buffer. A translated wrist and a scaled sleeve
/// both use the same column-major matrix convention.
///
/// This function validates all streams and all transformed vertices
/// before the first output write. No scratch buffers or heap allocations
/// on success. Failure returns `E-RENDER` with the output untouched.
/// A blend can mirror or flatten the mesh even if all joints are valid.
/// The linear part at every vertex must pass the same determinant check
/// as [`validate_skin_palette`], independent of the bind normal.
/// Reject non-finite results, overflow in squared lengths and normals
/// of length at most 1e-6. Output normals have unit length. The blend
/// is pairwise f32. Cofactors use wider intermediates, treating a
/// component whose sign is lost in cancellation as zero.
pub fn skin_vertices_into(
    bind_vertices: &[Vertex],
    influences: &[SkinInfluence],
    palette: &[[f32; 16]],
    out_vertices: &mut [Vertex],
) -> Result<(), Error> {
    if bind_vertices.len() != out_vertices.len() || bind_vertices.len() != influences.len() {
        return Err(render_err(format!(
            "skin buffer lengths differ: {} bind, {} influences, {} output",
            bind_vertices.len(),
            influences.len(),
            out_vertices.len()
        )));
    }
    validate_skin_palette(palette)?;
    validate_skin_influences(influences, palette.len())?;
    for (i, (v, inf)) in bind_vertices.iter().zip(influences).enumerate() {
        let len = norm_sq(v.normal);
        if !v.uv.iter().chain(&v.position).all(|c| c.is_finite())
            || !len.is_finite()
            || len <= 1e-12
        {
            return Err(render_err(format!("invalid skin bind vertex[{i}]")));
        }
        let cols = blend(inf, palette);
        if !positive_det(cols[0], cols[1], cols[2]) {
            return Err(render_err(format!(
                "skin vertex[{i}] blend needs positive determinant > 1e-12"
            )));
        }
        let mapped = transform(v, cols);
        let len = norm_sq(mapped.normal);
        if !mapped.position.iter().all(|x| x.is_finite()) || !len.is_finite() || len <= 1e-12 {
            return Err(render_err(format!(
                "skin vertex[{i}] has a non-finite position or degenerate transformed normal"
            )));
        }
    }
    for ((v, inf), dest) in bind_vertices.iter().zip(influences).zip(out_vertices) {
        let mut mapped = transform(v, blend(inf, palette));
        let length = norm_sq(mapped.normal).sqrt();
        mapped.normal = mapped.normal.map(|x| c0(x / length));
        *dest = mapped;
    }
    Ok(())
}

/// Per-pair deterministic CPU telemetry from [`validate_and_bounds_skinned_prevalidated`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct PosedBoundsTelemetry {
    pub vertices_walked: u64,
    pub influence_blends: u64,
    pub cofactor_fallbacks: u64,
}

#[inline]
fn blend_fast(inf: &SkinInfluence, palette: &[[f32; 16]]) -> [Triple; 4] {
    let w = inf.weights;
    let m0 = &palette[usize::from(inf.joints[0])];
    // Rigid single-bone fast path: weights = [1.0, 0.0, 0.0, 0.0].
    if w[0] == 1.0 && w[1] == 0.0 && w[2] == 0.0 && w[3] == 0.0 {
        return [
            [m0[0], m0[1], m0[2]],
            [m0[4], m0[5], m0[6]],
            [m0[8], m0[9], m0[10]],
            [m0[12], m0[13], m0[14]],
        ];
    }
    let m1 = &palette[usize::from(inf.joints[1])];
    // Two-bone fast path: contiguous 16-lane blend preserves exact IEEE-754 lane math.
    if w[2] == 0.0 && w[3] == 0.0 {
        let (w0, w1) = (w[0], w[1]);
        let mut out = [0.0_f32; 16];
        for i in 0..16 {
            out[i] = w0 * m0[i] + w1 * m1[i];
        }
        return [
            [out[0], out[1], out[2]],
            [out[4], out[5], out[6]],
            [out[8], out[9], out[10]],
            [out[12], out[13], out[14]],
        ];
    }
    let m2 = &palette[usize::from(inf.joints[2])];
    let m3 = &palette[usize::from(inf.joints[3])];
    let (w0, w1, w2, w3) = (w[0], w[1], w[2], w[3]);
    let mut out = [0.0_f32; 16];
    for i in 0..16 {
        out[i] = (w0 * m0[i] + w1 * m1[i]) + (w2 * m2[i] + w3 * m3[i]);
    }
    [
        [out[0], out[1], out[2]],
        [out[4], out[5], out[6]],
        [out[8], out[9], out[10]],
        [out[12], out[13], out[14]],
    ]
}

/// Fast pure-`f32` sufficient certificate for well-conditioned skeletal blends on
/// meshes whose bind normals satisfy `0.01 < min_n2 <= max_n2 < 256.0`.
///
/// Whenever `f2 < 256.0`, every linear entry has `|M_jk| < 16.0`, so `det32` and
/// `mag32` are guaranteed finite with rounding error `<= 3.1e-7 * mag32`.
/// Requiring `det32 > 1e-2 && det32 > 1e-4 * mag32` guarantees exact
/// `det_exact > 0.996 * det32 > 0.996e-2` and satisfies all three inequalities of
/// [`normal_certificate_ok`] with >15× margin on the lower bound, >9 orders on the
/// cancellation bound, and >26 orders on the finiteness bound.
///
/// Any matrix failing this guard falls through to the exact `f64` [`triple`] +
/// [`normal_certificate_ok`] + 3× cofactor check — zero false accepts or rejects.
#[inline]
fn fast_well_conditioned_blend(cols: &[Triple; 3]) -> bool {
    let f2 = (norm_sq(cols[0]) + norm_sq(cols[1])) + norm_sq(cols[2]);
    if !(f2 > 0.0 && f2 < 256.0) {
        return false;
    }
    let [x, y, z] = cols[0];
    let [p, q, r] = cols[1];
    let [u, v, w] = cols[2];
    let t0 = x * q * w;
    let t1 = -x * r * v;
    let t2 = y * r * u;
    let t3 = -y * p * w;
    let t4 = z * p * v;
    let t5 = -z * q * u;
    let det32 = ((t0 + t1) + (t2 + t3)) + (t4 + t5);
    let mag32 = ((t0.abs() + t1.abs()) + (t2.abs() + t3.abs())) + (t4.abs() + t5.abs());
    det32 > 1e-2 && det32 > 1e-4 * mag32
}

#[inline]
fn frobenius_sq([x, y, z]: &[Triple; 3]) -> f64 {
    let sq = |v: Triple| {
        let a = f64::from(v[0]);
        let b = f64::from(v[1]);
        let c = f64::from(v[2]);
        (a * a + b * b) + c * c
    };
    (sq(*x) + sq(*y)) + sq(*z)
}

/// Conservative, sqrt-free `f64` certificate proving that for every bind normal `n`
/// with `min_n2 <= norm_sq(n) <= max_n2`, the transformed cofactor normal `n_out = C n`
/// computed via three [`triple`] calls is strictly finite (`norm_sq(n_out) < 1e34 < f32::MAX`)
/// and strictly non-degenerate (`norm_sq(n_out) > 1e-12`).
///
/// Proof sketch:
/// - `det = triple(c0, c1, c2, 1e-12) > 0` implies exact `|det_exact(M)| > 0.5 * det`
///   because `triple` suppresses values within `8 * f64::EPSILON * magnitude` while the
///   6-term `f64` rounding error is at most `3 * f64::EPSILON * magnitude`.
/// - By `M^T (C n) = (det_exact M) n`, `||C n||_2 >= |det_exact M| ||n||_2 / ||M||_F`,
///   giving `||C n||_2^2 > 0.24 * det^2 * min_n2 / f2`.
/// - By Cauchy-Schwarz and AM-GM, each component's 6-term `magnitude_i` satisfies
///   `magnitude_i <= sqrt(2) ||n||_2 ||r1||_2 ||r2||_2 <= (1 / sqrt(2)) ||n||_2 ||M||_F^2`,
///   so `norm_sq(n_out) < 3 * max_n2 * f2^2` (even after `as f32` and `f32` `norm_sq` rounding)
///   and `triple(..., 0.0)` cancellation/zeroing perturbations satisfy
///   `||v_computed - C n||_2^2 < 1.5e-29 * max_n2 * f2^2`.
/// - Requiring `0.06 * det^2 * min_n2 >= 1e-26 * max_n2 * f2^3` forces the perturbation
///   below `0.5 * ||C n||_2`, and `det^2 * min_n2 > 2.56e-10 * f2` guarantees
///   `norm_sq(n_out) > 1.5e-11 > 1e-12` including `f64 -> f32` cast and `f32` `norm_sq` rounding.
///
/// Whenever this certificate returns `false` (extreme shear, tiny determinant, or huge
/// scale), callers fall back to the exact 3× [`triple`] cofactor evaluation — yielding
/// zero false accepts and zero false rejects.
#[inline]
fn normal_certificate_ok(det: f64, f2: f64, min_n2: f32, max_n2: f32) -> bool {
    let min_n = f64::from(min_n2);
    let max_n = f64::from(max_n2);
    if !(f2.is_finite()
        && f2 > 0.0
        && f2 < 1e60
        && min_n.is_finite()
        && min_n > 0.0
        && max_n.is_finite()
        && max_n >= min_n)
    {
        return false;
    }
    let f2_sq = f2 * f2;
    let det2_min = det * det * min_n;
    3.0 * max_n * f2_sq < 1e34
        && 0.06 * det2_min >= 1e-26 * max_n * f2_sq * f2
        && det2_min > 2.56e-10 * f2
}

#[inline]
fn transform_normal(normal: Triple, [x, y, z]: &[Triple; 3]) -> Triple {
    let row = |i: usize| [x[i], y[i], z[i]];
    std::array::from_fn(|i| triple(normal, row((i + 1) % 3), row((i + 2) % 3), 0.) as f32)
}

/// Validates a skinned mesh against a pre-validated [`SkinPaletteData`](crate::ir::SkinPaletteData)
/// and [`SkinInfluenceData`](crate::ir::SkinInfluenceData) with bit-exact identical error and
/// local-space [`Aabb`] semantics as [`skin_vertices_into`], with zero heap allocations.
///
/// Callers must only pass `influences` / `max_referenced_joint` from a validated
/// `SkinInfluenceData` (`1..=MAX_VERTICES_PER_MESH`, valid nonnegative weights summing to 1,
/// `max_referenced_joint` equal to the maximum joint index across all 4 lanes) and `palette`
/// from a validated `SkinPaletteData` (`1..=MAX_SKIN_BONES`, finite affine matrices with
/// positive determinant `> 1e-12`).
///
/// Pass `bind_vertices_validated = true` only when every bind vertex already passed
/// `MeshData::validate`, and `normal_len_sq_range = Some((min_n2, max_n2))` only when
/// precomputed over all vertices of `bind_vertices`.
pub(crate) fn validate_and_bounds_skinned_prevalidated(
    bind_vertices: &[Vertex],
    influences: &[SkinInfluence],
    max_referenced_joint: u16,
    palette: &[[f32; 16]],
    bind_vertices_validated: bool,
    normal_len_sq_range: Option<(f32, f32)>,
) -> Result<(Aabb, PosedBoundsTelemetry), Error> {
    if bind_vertices.len() != influences.len() {
        return Err(render_err(format!(
            "skin influence count {} does not match mesh vertex count {}",
            influences.len(),
            bind_vertices.len()
        )));
    }
    palette_size(palette.len())?;
    if !(1..=MAX_VERTICES_PER_MESH).contains(&influences.len()) {
        return Err(render_err(format!(
            "skin influence count {} outside 1..={MAX_VERTICES_PER_MESH}",
            influences.len()
        )));
    }
    let palette_len = palette.len();
    if usize::from(max_referenced_joint) >= palette_len {
        for (i, inf) in influences.iter().enumerate() {
            for (lane, &j) in inf.joints.iter().enumerate() {
                if usize::from(j) >= palette_len {
                    return Err(render_err(format!(
                        "skin influence[{i}] lane {lane} joint {j} outside palette length {palette_len}"
                    )));
                }
            }
        }
    }

    let mesh_normals_well_scaled = matches!(
        normal_len_sq_range,
        Some((lo, hi)) if lo > 0.01 && hi < 256.0
    );

    let mut min_x = f32::INFINITY;
    let mut min_y = f32::INFINITY;
    let mut min_z = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    let mut max_z = f32::NEG_INFINITY;

    let mut last_key: Option<([u16; 4], [u32; 4])> = None;
    let mut last_cols: [Triple; 4] = [[0.0; 3]; 4];
    let mut last_det: f64 = 0.0;
    let mut last_f2: f64 = 0.0;
    let mut last_mesh_cert_ok = false;

    let mut influence_blends = 0u64;
    let mut cofactor_fallbacks = 0u64;

    for (i, (v, inf)) in bind_vertices.iter().zip(influences).enumerate() {
        let mut vertex_n2 = 0.0_f32;
        if !bind_vertices_validated {
            vertex_n2 = norm_sq(v.normal);
            if !v.uv.iter().chain(&v.position).all(|c| c.is_finite())
                || !vertex_n2.is_finite()
                || vertex_n2 <= 1e-12
            {
                return Err(render_err(format!("invalid skin bind vertex[{i}]")));
            }
        }

        let key = (inf.joints, inf.weights.map(f32::to_bits));
        if last_key != Some(key) {
            let cols = blend_fast(inf, palette);
            let lin = [cols[0], cols[1], cols[2]];
            if mesh_normals_well_scaled && fast_well_conditioned_blend(&lin) {
                last_mesh_cert_ok = true;
            } else {
                let det = triple(cols[0], cols[1], cols[2], 1e-12);
                if !det.is_finite() || det <= 0.0 {
                    return Err(render_err(format!(
                        "skin vertex[{i}] blend needs positive determinant > 1e-12"
                    )));
                }
                let f2 = frobenius_sq(&lin);
                last_det = det;
                last_f2 = f2;
                last_mesh_cert_ok = match normal_len_sq_range {
                    Some((min_n2, max_n2)) => normal_certificate_ok(det, f2, min_n2, max_n2),
                    None => false,
                };
            }
            last_key = Some(key);
            last_cols = cols;
            influence_blends += 1;
        }

        let lin = [last_cols[0], last_cols[1], last_cols[2]];
        let p = apply(lin, v.position);
        let px = p[0] + last_cols[3][0];
        let py = p[1] + last_cols[3][1];
        let pz = p[2] + last_cols[3][2];
        if !(px.is_finite() && py.is_finite() && pz.is_finite()) {
            return Err(render_err(format!(
                "skin vertex[{i}] has a non-finite position or degenerate transformed normal"
            )));
        }

        if !last_mesh_cert_ok {
            let cert_ok = if normal_len_sq_range.is_none() {
                if bind_vertices_validated {
                    vertex_n2 = norm_sq(v.normal);
                }
                normal_certificate_ok(last_det, last_f2, vertex_n2, vertex_n2)
            } else {
                false
            };
            if !cert_ok {
                cofactor_fallbacks += 1;
                let n_out = transform_normal(v.normal, &lin);
                let n_len = norm_sq(n_out);
                if !n_len.is_finite() || n_len <= 1e-12 {
                    return Err(render_err(format!(
                        "skin vertex[{i}] has a non-finite position or degenerate transformed normal"
                    )));
                }
            }
        }

        if px < min_x {
            min_x = px;
        }
        if py < min_y {
            min_y = py;
        }
        if pz < min_z {
            min_z = pz;
        }
        if px > max_x {
            max_x = px;
        }
        if py > max_y {
            max_y = py;
        }
        if pz > max_z {
            max_z = pz;
        }
    }

    let aabb = Aabb {
        min: Vec3::new(c0(min_x), c0(min_y), c0(min_z)),
        max: Vec3::new(c0(max_x), c0(max_y), c0(max_z)),
    };
    let telemetry = PosedBoundsTelemetry {
        vertices_walked: bind_vertices.len() as u64,
        influence_blends,
        cofactor_fallbacks,
    };
    Ok((aabb, telemetry))
}

/// Reference oracle for testing bit-exact parity with [`validate_and_bounds_skinned_prevalidated`].
#[cfg(test)]
pub(crate) fn validate_and_bounds_skinned(
    bind_vertices: &[Vertex],
    influences: &[SkinInfluence],
    palette: &[[f32; 16]],
) -> Result<Aabb, Error> {
    if bind_vertices.len() != influences.len() {
        return Err(render_err(format!(
            "skin influence count {} does not match mesh vertex count {}",
            influences.len(),
            bind_vertices.len()
        )));
    }
    validate_skin_palette(palette)?;
    validate_skin_influences(influences, palette.len())?;
    let mut min_v = Vec3::splat(f32::INFINITY);
    let mut max_v = Vec3::splat(f32::NEG_INFINITY);
    for (i, (v, inf)) in bind_vertices.iter().zip(influences).enumerate() {
        let len = norm_sq(v.normal);
        if !v.uv.iter().chain(&v.position).all(|c| c.is_finite())
            || !len.is_finite()
            || len <= 1e-12
        {
            return Err(render_err(format!("invalid skin bind vertex[{i}]")));
        }
        let cols = blend(inf, palette);
        if !positive_det(cols[0], cols[1], cols[2]) {
            return Err(render_err(format!(
                "skin vertex[{i}] blend needs positive determinant > 1e-12"
            )));
        }
        let mapped = transform(v, cols);
        let len = norm_sq(mapped.normal);
        if !mapped.position.iter().all(|x| x.is_finite()) || !len.is_finite() || len <= 1e-12 {
            return Err(render_err(format!(
                "skin vertex[{i}] has a non-finite position or degenerate transformed normal"
            )));
        }
        min_v.x = dmath::min(min_v.x, mapped.position[0]);
        min_v.y = dmath::min(min_v.y, mapped.position[1]);
        min_v.z = dmath::min(min_v.z, mapped.position[2]);
        max_v.x = dmath::max(max_v.x, mapped.position[0]);
        max_v.y = dmath::max(max_v.y, mapped.position[1]);
        max_v.z = dmath::max(max_v.z, mapped.position[2]);
    }
    Ok(Aabb {
        min: Vec3::new(c0(min_v.x), c0(min_v.y), c0(min_v.z)),
        max: Vec3::new(c0(max_v.x), c0(max_v.y), c0(max_v.z)),
    })
}

/// Compresses an arbitrary `(joint, weight)` influence list into a validated 4-influence
/// [`SkinInfluence`] minimizing the quadratic approximation error `(x - w)^T G (x - w)`
/// over the 4-sparse probability simplex (`sum(x) = 1`, `x >= 0`).
///
/// Adapted clean-room from the Schur-complement KKT active-set `bestFour` solver in
/// `gokayfem/conceptual-smooth-rigging` (Copyright (c) 2026 Gökay Aydoğan, MIT License;
/// see `THIRD_PARTY.md`).
///
/// - When `gram` is `None` (`G = I`), computes the closed-form globally optimal L2
///   projection onto the 4-sparse simplex (top-4 weights plus uniform deficit shift)
///   and merges duplicate joints automatically.
/// - When `gram` is `Some(g)` (row-major `n × n` symmetric PSD matrix corresponding 1:1
///   to `influences`), evaluates all 4-subsets of the top `min(n, 8)` candidates via
///   exact `f64` Schur-complement KKT + active-set subset recursion, seeded with top-4
///   renormalization so singular/degenerate Gram matrices fall back deterministically.
/// - Output lanes are sorted deterministically by `(weight desc, joint asc)` with unused
///   lanes padded to `(0, 0.0)` and normalized through [`SkinInfluence::try_normalized`].
pub fn compress_best_four(
    influences: &[(u16, f32)],
    gram: Option<&[f64]>,
    palette_len: usize,
) -> Result<SkinInfluence, Error> {
    palette_size(palette_len)?;
    if influences.is_empty() {
        return Err(render_err(
            "compress_best_four: influences must not be empty",
        ));
    }

    let mut largest = 0.0_f64;
    for (idx, &(joint, weight)) in influences.iter().enumerate() {
        if usize::from(joint) >= palette_len {
            return Err(render_err(format!(
                "compress_best_four: influence[{idx}] joint {joint} outside palette length {palette_len}"
            )));
        }
        if !weight.is_finite() || weight < 0.0 {
            return Err(render_err(format!(
                "compress_best_four: influence[{idx}] weight={weight} must be finite and nonnegative"
            )));
        }
        let w64 = f64::from(weight);
        if w64 > largest {
            largest = w64;
        }
    }
    if largest == 0.0 {
        return Err(render_err(
            "compress_best_four: influence weights cannot all be zero",
        ));
    }

    if let Some(g) = gram {
        let n = influences.len();
        let expected_len = n
            .checked_mul(n)
            .ok_or_else(|| render_err("compress_best_four: gram dimensions overflow"))?;
        if g.len() != expected_len {
            return Err(render_err(format!(
                "compress_best_four: gram length {} does not match {}x{} ({expected_len})",
                g.len(),
                n,
                n
            )));
        }
        let mut seen = BTreeMap::<u16, usize>::new();
        for (i, &(j, _)) in influences.iter().enumerate() {
            if let Some(prev) = seen.insert(j, i) {
                return Err(render_err(format!(
                    "compress_best_four: duplicate joint {j} at indices {prev} and {i} is disallowed when gram is provided"
                )));
            }
        }
        let mut max_abs = 0.0_f64;
        for (idx, &val) in g.iter().enumerate() {
            if !val.is_finite() {
                return Err(render_err(format!(
                    "compress_best_four: gram[{idx}]={val} must be finite"
                )));
            }
            max_abs = dmath::max_f64(max_abs, val.abs());
        }
        // Scale and symmetrize Gram access in f64 so symmetry checks and the KKT solver are
        // scale-invariant and immune to overflow/underflow across extreme/subnormal magnitudes.
        let inv_g_scale = if max_abs > 0.0 && (1.0 / max_abs).is_finite() {
            1.0 / max_abs
        } else {
            0.0
        };
        let sym_tol = if inv_g_scale > 0.0 {
            1e-9
        } else {
            1e-9 * dmath::max_f64(1.0, max_abs)
        };
        for i in 0..n {
            let diag_s = if inv_g_scale > 0.0 {
                g[i * n + i] * inv_g_scale
            } else {
                g[i * n + i]
            };
            if diag_s < -sym_tol {
                return Err(render_err(format!(
                    "compress_best_four: gram diagonal [{i},{i}]={} must be nonnegative",
                    g[i * n + i]
                )));
            }
            for j in (i + 1)..n {
                let diff = if inv_g_scale > 0.0 {
                    (g[i * n + j] * inv_g_scale - g[j * n + i] * inv_g_scale).abs()
                } else {
                    (g[i * n + j] - g[j * n + i]).abs()
                };
                if diff > sym_tol {
                    return Err(render_err(format!(
                        "compress_best_four: gram is not symmetric at ({i},{j}): scaled diff={diff} > {sym_tol}"
                    )));
                }
            }
        }
        // Verify positive semidefiniteness of the scaled symmetrized Gram matrix so every
        // KKT interior stationary point is guaranteed to be a global simplex minimizer.
        if inv_g_scale > 0.0 {
            let mut work = vec![0.0_f64; n * n];
            for r in 0..n {
                work[r * n + r] = dmath::max_f64(0.0, g[r * n + r] * inv_g_scale);
                for c in (r + 1)..n {
                    let v = 0.5 * (g[r * n + c] * inv_g_scale) + 0.5 * (g[c * n + r] * inv_g_scale);
                    work[r * n + c] = v;
                    work[c * n + r] = v;
                }
            }
            validate_scaled_gram_psd(&mut work, n)?;
        }

        let mut scaled_w = Vec::with_capacity(n);
        let mut total = 0.0_f64;
        for &(_, w) in influences {
            let s = f64::from(w) / largest;
            scaled_w.push(s);
            total += s;
        }
        let w_norm: Vec<f64> = scaled_w.into_iter().map(|s| s / total).collect();

        if n <= 4 {
            let pairs: Vec<(u16, f64)> = influences
                .iter()
                .zip(w_norm.iter())
                .map(|(&(j, _), &w)| (j, w))
                .collect();
            return finalize_four_lanes(&pairs);
        }

        let g_sym = |r: usize, c: usize| -> f64 {
            if r == c {
                dmath::max_f64(0.0, g[r * n + r] * inv_g_scale)
            } else {
                0.5 * (g[r * n + c] * inv_g_scale) + 0.5 * (g[c * n + r] * inv_g_scale)
            }
        };

        // Rank indices deterministically by (w_norm desc, joint asc) and take top K = min(n, 8).
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&a, &b| {
            w_norm[b]
                .total_cmp(&w_norm[a])
                .then_with(|| influences[a].0.cmp(&influences[b].0))
        });
        let pool_len = order.len().min(8);
        let pool = &order[..pool_len];

        // Precompute b_i = (G * w_norm)_i for every candidate in `pool`.
        let mut b_pool = vec![0.0_f64; pool_len];
        for (pi, &row_idx) in pool.iter().enumerate() {
            let mut acc = 0.0_f64;
            for (col_idx, &wc) in w_norm.iter().enumerate() {
                acc += g_sym(row_idx, col_idx) * wc;
            }
            b_pool[pi] = acc;
        }

        // Helper evaluating exact un-ridged objective J(x) = x^T G_{SS} x - 2 b_S^T x.
        let eval_obj = |subset: &[usize], x: &[f64]| -> f64 {
            let mut quad = 0.0_f64;
            let mut lin = 0.0_f64;
            for (a, &pa) in subset.iter().enumerate() {
                lin += b_pool[pa] * x[a];
                for (b, &pb) in subset.iter().enumerate() {
                    quad += x[a] * g_sym(pool[pa], pool[pb]) * x[b];
                }
            }
            quad - 2.0 * lin
        };

        // Seed best solution with top-4 renormalization so singular/zero Gram matrices
        // fall back cleanly to deterministic top-4 renormalization.
        let top4_sub = [0usize, 1, 2, 3];
        let top4_sum: f64 = top4_sub.iter().map(|&p| w_norm[pool[p]]).sum();
        let mut best_x = [0.0_f64; 4];
        if top4_sum > 0.0 {
            for (k, &p) in top4_sub.iter().enumerate() {
                best_x[k] = w_norm[pool[p]] / top4_sum;
            }
        } else {
            best_x = [0.25; 4];
        }
        let mut best_sub = top4_sub;
        let mut best_obj = eval_obj(&best_sub, &best_x);

        // Enumerate all C(pool_len, 4) <= 70 4-subsets in deterministic lexicographic order.
        for i0 in 0..pool_len {
            for i1 in (i0 + 1)..pool_len {
                for i2 in (i1 + 1)..pool_len {
                    for i3 in (i2 + 1)..pool_len {
                        let sub4 = [i0, i1, i2, i3];
                        if let Some((cand_x, cand_obj)) =
                            solve_simplex_qp_4(&sub4, pool, &b_pool, &g_sym, &eval_obj)
                        {
                            let tol = 1e-12 * dmath::max_f64(1.0, best_obj.abs());
                            if cand_obj < best_obj - tol {
                                best_obj = cand_obj;
                                best_sub = sub4;
                                best_x = cand_x;
                            }
                        }
                    }
                }
            }
        }

        let pairs: Vec<(u16, f64)> = best_sub
            .iter()
            .zip(best_x.iter())
            .map(|(&p, &w)| (influences[pool[p]].0, w))
            .collect();
        return finalize_four_lanes(&pairs);
    }

    // gram == None (G = I): merge duplicate joints in deterministic ascending joint order.
    let mut merged = BTreeMap::<u16, f64>::new();
    for &(j, w) in influences {
        *merged.entry(j).or_insert(0.0) += f64::from(w) / largest;
    }
    let total: f64 = merged.values().copied().sum();
    let mut items: Vec<(u16, f64)> = merged.into_iter().map(|(j, s)| (j, s / total)).collect();
    items.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    if items.len() <= 4 {
        return finalize_four_lanes(&items);
    }

    // Closed-form exact L2 projection onto the 4-sparse probability simplex:
    // keep top-4 weights and add uniform deficit `(1 - sum_top4) / 4`.
    let sum_top4: f64 = items[..4].iter().map(|&(_, w)| w).sum();
    let shift = dmath::max_f64(0.0, 1.0 - sum_top4) * 0.25;
    let projected: Vec<(u16, f64)> = items[..4].iter().map(|&(j, w)| (j, w + shift)).collect();
    finalize_four_lanes(&projected)
}

fn solve_simplex_qp_4(
    sub4: &[usize; 4],
    pool: &[usize],
    b_pool: &[f64],
    g_sym: &impl Fn(usize, usize) -> f64,
    eval_obj: &impl Fn(&[usize], &[f64]) -> f64,
) -> Option<([f64; 4], f64)> {
    // 1. Try full 4x4 interior KKT solve first.
    if let Some(x4) = solve_kkt_subset(sub4, pool, b_pool, g_sym)
        && x4.iter().all(|&v| v >= -1e-12)
    {
        let mut x = [0.0_f64; 4];
        let mut sum_x = 0.0_f64;
        for i in 0..4 {
            x[i] = dmath::max_f64(0.0, x4[i]);
            sum_x += x[i];
        }
        if sum_x > 0.0 {
            for v in &mut x {
                *v /= sum_x;
            }
            return Some((x, eval_obj(sub4, &x)));
        }
    }

    // 2. Active-set recursion over all 14 non-empty proper subsets (masks 1..15).
    let mut best: Option<([f64; 4], f64)> = None;
    for mask in 1u8..15u8 {
        let mut active_pos = [0usize; 4];
        let mut active_pool = [0usize; 4];
        let mut k = 0usize;
        for (bit, &pool_idx) in sub4.iter().enumerate() {
            if (mask & (1 << bit)) != 0 {
                active_pos[k] = bit;
                active_pool[k] = pool_idx;
                k += 1;
            }
        }
        let Some(xk) = solve_kkt_subset(&active_pool[..k], pool, b_pool, g_sym) else {
            continue;
        };
        if !xk[..k].iter().all(|&v| v >= -1e-12) {
            continue;
        }
        let mut full_x = [0.0_f64; 4];
        let mut sum_x = 0.0_f64;
        for m in 0..k {
            let v = dmath::max_f64(0.0, xk[m]);
            full_x[active_pos[m]] = v;
            sum_x += v;
        }
        if sum_x <= 0.0 {
            continue;
        }
        for v in &mut full_x {
            *v /= sum_x;
        }
        let obj = eval_obj(sub4, &full_x);
        if obj.is_finite() && best.is_none_or(|(_, b_obj)| obj < b_obj) {
            best = Some((full_x, obj));
        }
    }
    best
}

/// Solves equality-constrained KKT system on `sub` (`k in 1..=4`):
/// `min x^T G_sub x - 2 b_sub^T x` s.t. `sum(x) = 1` via Schur complement.
fn solve_kkt_subset(
    sub: &[usize],
    pool: &[usize],
    b_pool: &[f64],
    g_sym: &impl Fn(usize, usize) -> f64,
) -> Option<[f64; 4]> {
    let k = sub.len();
    debug_assert!((1..=4).contains(&k));
    if k == 1 {
        return Some([1.0, 0.0, 0.0, 0.0]);
    }

    let mut a = [[0.0_f64; 4]; 4];
    let mut b_vec = [0.0_f64; 4];
    let mut ones = [1.0_f64; 4];
    let mut trace = 0.0_f64;
    for r in 0..k {
        b_vec[r] = b_pool[sub[r]];
        for c in 0..k {
            let v = g_sym(pool[sub[r]], pool[sub[c]]);
            a[r][c] = v;
            if r == c {
                trace += v;
            }
        }
    }
    let ridge = 1e-12 * dmath::max_f64(trace / (k as f64), 1.0);
    for (r, row) in a.iter_mut().enumerate().take(k) {
        row[r] += ridge;
    }

    // Solve A * [x_free | u] = [b_vec | 1] simultaneously with partial pivoting.
    for col in 0..k {
        let mut pivot_row = col;
        let mut pivot_abs = a[col][col].abs();
        for (r, row) in a.iter().enumerate().take(k).skip(col + 1) {
            let v = row[col].abs();
            if v > pivot_abs {
                pivot_abs = v;
                pivot_row = r;
            }
        }
        if !pivot_abs.is_finite() || pivot_abs <= 1e-18 {
            return None;
        }
        if pivot_row != col {
            a.swap(col, pivot_row);
            b_vec.swap(col, pivot_row);
            ones.swap(col, pivot_row);
        }
        let diag = a[col][col];
        for r in (col + 1)..k {
            let factor = a[r][col] / diag;
            a[r][col] = 0.0;
            for c in (col + 1)..k {
                a[r][c] -= factor * a[col][c];
            }
            b_vec[r] -= factor * b_vec[col];
            ones[r] -= factor * ones[col];
        }
    }

    let mut x_free = [0.0_f64; 4];
    let mut u = [0.0_f64; 4];
    for r in (0..k).rev() {
        let mut sb = b_vec[r];
        let mut su = ones[r];
        for c in (r + 1)..k {
            sb -= a[r][c] * x_free[c];
            su -= a[r][c] * u[c];
        }
        x_free[r] = sb / a[r][r];
        u[r] = su / a[r][r];
    }

    let sum_u: f64 = u[..k].iter().sum();
    if !sum_u.is_finite() || sum_u.abs() <= 1e-15 {
        return None;
    }
    let sum_x_free: f64 = x_free[..k].iter().sum();
    let lambda = (sum_x_free - 1.0) / sum_u;
    if !lambda.is_finite() {
        return None;
    }
    let mut out = [0.0_f64; 4];
    for i in 0..k {
        let v = x_free[i] - lambda * u[i];
        if !v.is_finite() {
            return None;
        }
        out[i] = v;
    }
    Some(out)
}

fn finalize_four_lanes(pairs: &[(u16, f64)]) -> Result<SkinInfluence, Error> {
    let mut sorted: Vec<(u16, f64)> = pairs.to_vec();
    sorted.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let mut joints = [0u16; 4];
    let mut weights = [0.0_f32; 4];
    for (lane, &(j, w)) in sorted.iter().take(4).enumerate() {
        let wf = dmath::max_f64(0.0, w) as f32;
        if wf > 0.0 {
            joints[lane] = j;
            weights[lane] = wf;
        }
    }
    SkinInfluence::try_normalized(joints, weights)
}

/// Complete-pivoted Cholesky positive-semidefiniteness check on a unit-scaled
/// symmetric `n × n` matrix (`max_abs == 1`). Rejects any negative Schur pivot
/// or nonzero off-diagonal remainder in a zero-diagonal trailing block with `E-RENDER`.
fn validate_scaled_gram_psd(a: &mut [f64], n: usize) -> Result<(), Error> {
    const NEG_TOL: f64 = 1e-7;
    const ZERO_TOL: f64 = 1e-12;
    const OFFDIAG_TOL: f64 = 1e-6;

    for step in 0..n {
        let mut pivot = step;
        let mut max_diag = a[step * n + step];
        for i in step..n {
            let d = a[i * n + i];
            if !d.is_finite() || d < -NEG_TOL {
                return Err(render_err(
                    "compress_best_four: gram matrix is not positive semidefinite",
                ));
            }
            if d > max_diag {
                max_diag = d;
                pivot = i;
            }
        }
        if max_diag <= ZERO_TOL {
            for r in step..n {
                for c in (r + 1)..n {
                    if !a[r * n + c].is_finite() || a[r * n + c].abs() > OFFDIAG_TOL {
                        return Err(render_err(
                            "compress_best_four: gram matrix is not positive semidefinite",
                        ));
                    }
                }
            }
            return Ok(());
        }
        if pivot != step {
            for col in 0..n {
                a.swap(step * n + col, pivot * n + col);
            }
            for row in 0..n {
                a.swap(row * n + step, row * n + pivot);
            }
        }
        let diag = a[step * n + step];
        for r in (step + 1)..n {
            let factor = a[r * n + step] / diag;
            for c in r..n {
                let v = a[r * n + c] - factor * a[step * n + c];
                a[r * n + c] = v;
                a[c * n + r] = v;
            }
        }
    }
    Ok(())
}

// ============================================================================
// Tier A Stateless Dual Quaternion Skinning (DQS) & Analytical Soft-Tissue
// ============================================================================

/// Maximum adjacent-bone capsule crease pairs processed in one Tier A DQS pass.
pub const MAX_TIER_A_CREASE_PAIRS: usize = 64;

/// Maximum viscoelastic soft-pad contact descriptors processed in one Tier A DQS pass.
pub const MAX_TIER_A_SOFT_PADS: usize = 64;

/// Maximum Hill muscle-belly bulge descriptors processed in one Tier A DQS pass.
pub const MAX_TIER_A_MUSCLES: usize = 64;

/// Maximum spatial coordinate magnitude accepted by Tier A deformation descriptors (`m`).
const MAX_TIER_A_COORD: f32 = 1.0e6;

/// Adjacent-bone capsule pair driving simplified Vaillant crease self-intersection
/// clamping and localized inner-crease rim bulge (pure value struct; zero `scrim-anim` coupling).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CapsuleCreasePair {
    /// First bone index in the active skin palette.
    pub bone_a: u16,
    /// Second bone index in the active skin palette (`bone_b != bone_a`).
    pub bone_b: u16,
    /// Posed capsule A segment start point (in skinned mesh space).
    pub a_start: Vec3,
    /// Posed capsule A segment end point (in skinned mesh space).
    pub a_end: Vec3,
    /// Capsule A skin rest radius (`> 1e-5`).
    pub a_radius: f32,
    /// Posed capsule B segment start point (in skinned mesh space).
    pub b_start: Vec3,
    /// Posed capsule B segment end point (in skinned mesh space).
    pub b_end: Vec3,
    /// Capsule B skin rest radius (`> 1e-5`).
    pub b_radius: f32,
    /// Joint bend angle in radians `[0.0, PI]` (smoothstep ramp across `[0.35, 1.57]`).
    pub bend_angle_rad: f32,
    /// Maximum outward crease rim bulge amplitude (`>= 0.0`, `<= 1.0` m).
    pub bulge_height: f32,
    /// Scalar field iso-band half-width `(1e-4, 1.0]` around `f_a == f_b` (typical `0.25`).
    pub crease_band: f32,
    /// Optional unit dorsal direction (attenuates crease bulge on dorsal/knuckle surfaces).
    pub dorsal_dir: Option<Vec3>,
}

/// Closed-form soft-pad indentation & volume-preserving lateral annular bulge descriptor
/// mirroring `scrim-anim::retarget::soft_pad::SoftPadEvalOutput` with zero Cargo coupling.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SoftPadDeformSpec {
    /// Optional owning bone index (`< palette.len()`): when `Some(b)`, multiplies vertex
    /// displacement by the vertex's normalized skin weight on bone `b` so adjacent limbs stay untouched.
    pub bone_idx: Option<u16>,
    /// Posed contact center on the contacting prop surface (in skinned mesh space).
    pub contact_center: Vec3,
    /// Unit outward normal of the prop pointing into the pad (`sdf_normal`).
    pub prop_normal: Vec3,
    /// Unit palmar direction of the pad (opposite rigid dorsal bone/nail backing).
    pub palmar_dir: Vec3,
    /// Clamped geometric indentation depth `δ_geom >= 0.0` (`m`).
    pub indentation: f32,
    /// Contact indentation patch radius `a >= 0.0` (`m`).
    pub patch_radius: f32,
    /// Inner radius of the volume-preserving annular bulge ring (`>= 0.0` m).
    pub bulge_inner_radius: f32,
    /// Outer radius of the volume-preserving annular bulge ring (`>= bulge_inner_radius` m).
    pub bulge_outer_radius: f32,
    /// Peak radial lateral bulge amplitude (`>= 0.0` m) evaluated with `16 u^2 (1 - u)^2`.
    pub peak_radial_bulge: f32,
    /// Outward normal flare weight `[0.0, 1.0]` blended with the radial bulge vector (default `0.15`).
    pub axial_flare: f32,
}

/// Closed-form Hill muscle-belly constant-volume radial bulge descriptor mirroring
/// `scrim-anim::retarget::soft_pad::HillMuscleEval` with zero Cargo coupling.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MuscleBellyDeformSpec {
    /// Optional owning bone index (`< palette.len()`) gating vertex participation by skin weight.
    pub bone_idx: Option<u16>,
    /// Posed muscle belly origin point (in skinned mesh space).
    pub origin: Vec3,
    /// Posed muscle belly insertion point (`||insertion - origin|| > 1e-5`).
    pub insertion: Vec3,
    /// Radial spatial influence radius around the muscle axis (`> 1e-5` m).
    pub belly_radius: f32,
    /// Constant-volume radial bulge ratio `clamp(1 / sqrt(l̃_M) - 1, -0.20, 0.35)`.
    pub bulge_ratio: f32,
    /// Normalized muscle tension `[0.0, 1.0]` modulating belly firmness `(0.3 + 0.7 * tension_norm)`.
    pub tension_norm: f32,
    /// Peak radial displacement scale (`>= 0.0` m, typically `belly_radius`).
    pub peak_displacement: f32,
}

/// Optional Tier A closed-form analytical soft-tissue modifiers layered atop Dual Quaternion Skinning.
#[derive(Clone, Copy, Debug)]
pub struct TierADeformParams<'a> {
    /// Adjacent-bone capsule crease clamp & bulge pairs (`<= MAX_TIER_A_CREASE_PAIRS`).
    pub crease_pairs: &'a [CapsuleCreasePair],
    /// Soft-pad contact indentation & annular lateral bulge specs (`<= MAX_TIER_A_SOFT_PADS`).
    pub soft_pads: &'a [SoftPadDeformSpec],
    /// Hill muscle-belly radial bulge specs (`<= MAX_TIER_A_MUSCLES`).
    pub muscles: &'a [MuscleBellyDeformSpec],
    /// When `true` and at least one crease/pad/muscle modifier is active, recomputes deformed
    /// vertex normals via zero-topology local tangent-frame finite differences.
    pub recompute_normals_fd: bool,
}

impl Default for TierADeformParams<'_> {
    fn default() -> Self {
        Self {
            crease_pairs: &[],
            soft_pads: &[],
            muscles: &[],
            recompute_normals_fd: true,
        }
    }
}

#[derive(Clone, Copy)]
struct DualQuatBone {
    /// Unit rotation quaternion `[x, y, z, w]` in `f64`.
    qr: [f64; 4],
    /// Dual translation quaternion `[x, y, z, w]` (`0.5 * (0, t) * qr`) in `f64`.
    qd: [f64; 4],
    /// Positive per-axis scale `[sx, sy, sz]` extracted from linear columns.
    scale: [f64; 3],
}

#[inline]
fn d3_dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    (a[0] * b[0] + a[1] * b[1]) + a[2] * b[2]
}

#[inline]
fn d3_cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn d3_add(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
fn d3_sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn d3_scale(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

#[inline]
fn d3_len(a: [f64; 3]) -> f64 {
    d3_dot(a, a).sqrt()
}

#[inline]
fn d4_dot(a: [f64; 4], b: [f64; 4]) -> f64 {
    (a[0] * b[0] + a[1] * b[1]) + (a[2] * b[2] + a[3] * b[3])
}

#[inline]
fn smoothstep_f64(edge0: f64, edge1: f64, x: f64) -> f64 {
    let u = dmath::clamp_f64((x - edge0) / (edge1 - edge0), 0.0, 1.0);
    u * u * (3.0 - 2.0 * u)
}

#[inline]
fn vec3_to_d3(v: Vec3) -> [f64; 3] {
    [f64::from(v.x), f64::from(v.y), f64::from(v.z)]
}

#[inline]
fn vec3_in_tier_a_range(v: Vec3) -> bool {
    v.x.is_finite()
        && v.y.is_finite()
        && v.z.is_finite()
        && v.x.abs() <= MAX_TIER_A_COORD
        && v.y.abs() <= MAX_TIER_A_COORD
        && v.z.abs() <= MAX_TIER_A_COORD
}

#[inline]
fn vec3_is_unit(v: Vec3) -> bool {
    if !v.is_finite() {
        return false;
    }
    let d = vec3_to_d3(v);
    let l2 = d3_dot(d, d);
    l2.is_finite() && (l2 - 1.0).abs() <= 1e-4
}

/// Pure `f64` Shepperd extraction of a canonical unit quaternion `[x, y, z, w]` from a
/// right-handed orthonormal 3×3 rotation matrix stored column-major (`[c0, c1, c2]`).
fn mat3_to_unit_quat_f64(cols: [[f64; 3]; 3]) -> [f64; 4] {
    let r00 = cols[0][0];
    let r10 = cols[0][1];
    let r20 = cols[0][2];
    let r01 = cols[1][0];
    let r11 = cols[1][1];
    let r21 = cols[1][2];
    let r02 = cols[2][0];
    let r12 = cols[2][1];
    let r22 = cols[2][2];

    let tr = (r00 + r11) + r22;
    let (mut x, mut y, mut z, mut w) = if tr > 0.0 {
        let s = 2.0 * dmath::max_f64(1.0 + tr, 1e-30).sqrt();
        ((r21 - r12) / s, (r02 - r20) / s, (r10 - r01) / s, 0.25 * s)
    } else if r00 >= r11 && r00 >= r22 {
        let s = 2.0 * dmath::max_f64(1.0 + r00 - r11 - r22, 1e-30).sqrt();
        (0.25 * s, (r01 + r10) / s, (r02 + r20) / s, (r21 - r12) / s)
    } else if r11 >= r22 {
        let s = 2.0 * dmath::max_f64(1.0 + r11 - r00 - r22, 1e-30).sqrt();
        ((r01 + r10) / s, 0.25 * s, (r12 + r21) / s, (r02 - r20) / s)
    } else {
        let s = 2.0 * dmath::max_f64(1.0 + r22 - r00 - r11, 1e-30).sqrt();
        ((r02 + r20) / s, (r12 + r21) / s, 0.25 * s, (r10 - r01) / s)
    };

    let n = d4_dot([x, y, z, w], [x, y, z, w]).sqrt();
    if n > 1e-15 && n.is_finite() {
        x /= n;
        y /= n;
        z /= n;
        w /= n;
    } else {
        return [0.0, 0.0, 0.0, 1.0];
    }
    // Canonical hemisphere sign for cross-platform bit determinism.
    let flip = if w.abs() > 1e-12 {
        w < 0.0
    } else if x.abs() > 1e-12 {
        x < 0.0
    } else if y.abs() > 1e-12 {
        y < 0.0
    } else {
        z < 0.0
    };
    if flip { [-x, -y, -z, -w] } else { [x, y, z, w] }
}

fn decompose_bone_dual_quat(m: &[f32; 16], bone_idx: usize) -> Result<DualQuatBone, Error> {
    let c0 = [f64::from(m[0]), f64::from(m[1]), f64::from(m[2])];
    let c1 = [f64::from(m[4]), f64::from(m[5]), f64::from(m[6])];
    let c2 = [f64::from(m[8]), f64::from(m[9]), f64::from(m[10])];
    let t = [f64::from(m[12]), f64::from(m[13]), f64::from(m[14])];

    let s0 = d3_len(c0);
    let s1 = d3_len(c1);
    let s2 = d3_len(c2);
    if !s0.is_finite()
        || !s1.is_finite()
        || !s2.is_finite()
        || s0 <= 1e-6
        || s1 <= 1e-6
        || s2 <= 1e-6
    {
        return Err(render_err(format!(
            "dqs skin matrix[{bone_idx}] has degenerate column scale"
        )));
    }

    // Orthonormalize linear basis in pure f64 and reject sheared affine transforms loudly.
    let u0 = d3_scale(c0, 1.0 / s0);
    let n1 = d3_scale(c1, 1.0 / s1);
    let n2 = d3_scale(c2, 1.0 / s2);
    let dot01 = d3_dot(u0, n1);
    let dot02 = d3_dot(u0, n2);
    let dot12 = d3_dot(n1, n2);
    if !dot01.is_finite()
        || !dot02.is_finite()
        || !dot12.is_finite()
        || dot01.abs() > 1e-3
        || dot02.abs() > 1e-3
        || dot12.abs() > 1e-3
    {
        return Err(render_err(format!(
            "dqs skin matrix[{bone_idx}] has sheared linear columns (dots=({dot01:.4}, {dot02:.4}, {dot12:.4})); dual quaternion skinning requires orthogonal TRS transforms (use skin_vertices_into for sheared matrices)"
        )));
    }
    let c1_orth = d3_sub(n1, d3_scale(u0, dot01));
    let l1 = d3_len(c1_orth);
    if !l1.is_finite() || l1 <= 1e-6 {
        return Err(render_err(format!(
            "dqs skin matrix[{bone_idx}] has collinear linear columns"
        )));
    }
    let u1 = d3_scale(c1_orth, 1.0 / l1);
    let u2 = d3_cross(u0, u1);
    if d3_dot(u2, c2) <= 0.0 {
        return Err(render_err(format!(
            "dqs skin matrix[{bone_idx}] must be orientation-preserving (det > 0)"
        )));
    }

    let qr = mat3_to_unit_quat_f64([u0, u1, u2]);
    let [rx, ry, rz, rw] = qr;
    // Dual part `q_d = 0.5 * (0, t) * q_r`.
    let qd = [
        0.5 * ((t[0] * rw + t[1] * rz) - t[2] * ry),
        0.5 * ((-t[0] * rz + t[1] * rw) + t[2] * rx),
        0.5 * ((t[0] * ry - t[1] * rx) + t[2] * rw),
        0.5 * ((-t[0] * rx - t[1] * ry) - t[2] * rz),
    ];
    Ok(DualQuatBone {
        qr,
        qd,
        scale: [s0, s1, s2],
    })
}

fn validate_tier_a_deform(deform: &TierADeformParams<'_>, palette_len: usize) -> Result<(), Error> {
    if deform.crease_pairs.len() > MAX_TIER_A_CREASE_PAIRS {
        return Err(render_err(format!(
            "TierADeformParams: {} crease_pairs exceeds MAX_TIER_A_CREASE_PAIRS ({MAX_TIER_A_CREASE_PAIRS})",
            deform.crease_pairs.len()
        )));
    }
    if deform.soft_pads.len() > MAX_TIER_A_SOFT_PADS {
        return Err(render_err(format!(
            "TierADeformParams: {} soft_pads exceeds MAX_TIER_A_SOFT_PADS ({MAX_TIER_A_SOFT_PADS})",
            deform.soft_pads.len()
        )));
    }
    if deform.muscles.len() > MAX_TIER_A_MUSCLES {
        return Err(render_err(format!(
            "TierADeformParams: {} muscles exceeds MAX_TIER_A_MUSCLES ({MAX_TIER_A_MUSCLES})",
            deform.muscles.len()
        )));
    }

    for (idx, cp) in deform.crease_pairs.iter().enumerate() {
        if usize::from(cp.bone_a) >= palette_len
            || usize::from(cp.bone_b) >= palette_len
            || cp.bone_a == cp.bone_b
        {
            return Err(render_err(format!(
                "crease_pairs[{idx}]: bones ({}, {}) must be distinct and < {palette_len}",
                cp.bone_a, cp.bone_b
            )));
        }
        if !vec3_in_tier_a_range(cp.a_start)
            || !vec3_in_tier_a_range(cp.a_end)
            || !vec3_in_tier_a_range(cp.b_start)
            || !vec3_in_tier_a_range(cp.b_end)
        {
            return Err(render_err(format!(
                "crease_pairs[{idx}]: capsule endpoints must be finite and in [-{MAX_TIER_A_COORD}, {MAX_TIER_A_COORD}]"
            )));
        }
        if !cp.a_radius.is_finite()
            || cp.a_radius <= 1e-5
            || cp.a_radius > MAX_TIER_A_COORD
            || !cp.b_radius.is_finite()
            || cp.b_radius <= 1e-5
            || cp.b_radius > MAX_TIER_A_COORD
        {
            return Err(render_err(format!(
                "crease_pairs[{idx}]: capsule radii must be finite and in (1e-5, {MAX_TIER_A_COORD}]"
            )));
        }
        if !cp.bend_angle_rad.is_finite()
            || !(0.0..=std::f32::consts::PI).contains(&cp.bend_angle_rad)
        {
            return Err(render_err(format!(
                "crease_pairs[{idx}]: bend_angle_rad={} must be finite in [0, PI]",
                cp.bend_angle_rad
            )));
        }
        if !cp.bulge_height.is_finite() || !(0.0..=1.0).contains(&cp.bulge_height) {
            return Err(render_err(format!(
                "crease_pairs[{idx}]: bulge_height={} must be finite in [0.0, 1.0]",
                cp.bulge_height
            )));
        }
        if !cp.crease_band.is_finite() || cp.crease_band <= 1e-4 || cp.crease_band > 1.0 {
            return Err(render_err(format!(
                "crease_pairs[{idx}]: crease_band={} must be finite in (1e-4, 1.0]",
                cp.crease_band
            )));
        }
        if let Some(d) = cp.dorsal_dir
            && !vec3_is_unit(d)
        {
            return Err(render_err(format!(
                "crease_pairs[{idx}]: dorsal_dir={d:?} must be a finite unit vector"
            )));
        }
    }

    for (idx, pad) in deform.soft_pads.iter().enumerate() {
        if let Some(bi) = pad.bone_idx
            && usize::from(bi) >= palette_len
        {
            return Err(render_err(format!(
                "soft_pads[{idx}]: bone_idx={bi} >= palette_len ({palette_len})"
            )));
        }
        if !vec3_in_tier_a_range(pad.contact_center) {
            return Err(render_err(format!(
                "soft_pads[{idx}]: contact_center out of finite range"
            )));
        }
        if !vec3_is_unit(pad.prop_normal) || !vec3_is_unit(pad.palmar_dir) {
            return Err(render_err(format!(
                "soft_pads[{idx}]: prop_normal and palmar_dir must be finite unit vectors"
            )));
        }
        if !pad.indentation.is_finite()
            || pad.indentation < 0.0
            || pad.indentation > MAX_TIER_A_COORD
            || !pad.patch_radius.is_finite()
            || pad.patch_radius < 0.0
            || pad.patch_radius > MAX_TIER_A_COORD
            || !pad.bulge_inner_radius.is_finite()
            || pad.bulge_inner_radius < 0.0
            || pad.bulge_inner_radius > MAX_TIER_A_COORD
            || !pad.bulge_outer_radius.is_finite()
            || pad.bulge_outer_radius < pad.bulge_inner_radius
            || pad.bulge_outer_radius > MAX_TIER_A_COORD
            || !pad.peak_radial_bulge.is_finite()
            || pad.peak_radial_bulge < 0.0
            || pad.peak_radial_bulge > MAX_TIER_A_COORD
        {
            return Err(render_err(format!(
                "soft_pads[{idx}]: indentation/radius/bulge scalars must be finite, non-negative, and ordered"
            )));
        }
        if !pad.axial_flare.is_finite() || !(0.0..=1.0).contains(&pad.axial_flare) {
            return Err(render_err(format!(
                "soft_pads[{idx}]: axial_flare={} must be finite in [0.0, 1.0]",
                pad.axial_flare
            )));
        }
    }

    for (idx, mus) in deform.muscles.iter().enumerate() {
        if let Some(bi) = mus.bone_idx
            && usize::from(bi) >= palette_len
        {
            return Err(render_err(format!(
                "muscles[{idx}]: bone_idx={bi} >= palette_len ({palette_len})"
            )));
        }
        if !vec3_in_tier_a_range(mus.origin) || !vec3_in_tier_a_range(mus.insertion) {
            return Err(render_err(format!(
                "muscles[{idx}]: origin/insertion out of finite range"
            )));
        }
        let seg_len = d3_len(d3_sub(vec3_to_d3(mus.insertion), vec3_to_d3(mus.origin)));
        if !seg_len.is_finite() || seg_len <= 1e-5 {
            return Err(render_err(format!(
                "muscles[{idx}]: origin and insertion must be separated by > 1e-5 m"
            )));
        }
        if !mus.belly_radius.is_finite()
            || mus.belly_radius <= 1e-5
            || mus.belly_radius > MAX_TIER_A_COORD
        {
            return Err(render_err(format!(
                "muscles[{idx}]: belly_radius={} must be finite in (1e-5, {MAX_TIER_A_COORD}]",
                mus.belly_radius
            )));
        }
        if !mus.bulge_ratio.is_finite() || !(-0.20..=0.35).contains(&mus.bulge_ratio) {
            return Err(render_err(format!(
                "muscles[{idx}]: bulge_ratio={} must be finite in [-0.20, 0.35]",
                mus.bulge_ratio
            )));
        }
        if !mus.tension_norm.is_finite() || !(0.0..=1.0).contains(&mus.tension_norm) {
            return Err(render_err(format!(
                "muscles[{idx}]: tension_norm={} must be finite in [0.0, 1.0]",
                mus.tension_norm
            )));
        }
        if !mus.peak_displacement.is_finite()
            || mus.peak_displacement < 0.0
            || mus.peak_displacement > MAX_TIER_A_COORD
        {
            return Err(render_err(format!(
                "muscles[{idx}]: peak_displacement={} must be finite in [0, {MAX_TIER_A_COORD}]",
                mus.peak_displacement
            )));
        }
    }

    Ok(())
}

#[inline]
fn bone_weight_for(inf: &SkinInfluence, bone: u16) -> f64 {
    let mut w = 0.0_f64;
    for l in 0..4 {
        if inf.joints[l] == bone {
            w += f64::from(inf.weights[l]);
        }
    }
    w
}

/// Zero-cost instrumentation hook for verifying Tier A modifier culling without wall-clock
/// benchmarks or production overhead.
trait DqsWorkCounter {
    #[inline]
    fn on_crease_segment_query(&mut self) {}
    #[inline]
    fn on_muscle_bone_weight_check(&mut self) {}
    #[inline]
    fn on_muscle_segment_query(&mut self) {}
    #[inline]
    fn on_tile_culled_crease(&mut self) {}
    #[inline]
    fn on_tile_culled_muscle(&mut self) {}
    #[inline]
    fn on_sample_culled_crease(&mut self) {}
    #[inline]
    fn on_sample_culled_muscle(&mut self) {}
}

struct NoopDqsWorkCounter;
impl DqsWorkCounter for NoopDqsWorkCounter {}

#[cfg(test)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct DqsTierAWorkStats {
    crease_segment_queries: u64,
    muscle_bone_weight_checks: u64,
    muscle_segment_queries: u64,
    tile_culled_creases: u64,
    tile_culled_muscles: u64,
    sample_culled_creases: u64,
    sample_culled_muscles: u64,
}

#[cfg(test)]
impl DqsWorkCounter for DqsTierAWorkStats {
    #[inline]
    fn on_crease_segment_query(&mut self) {
        self.crease_segment_queries += 1;
    }
    #[inline]
    fn on_muscle_bone_weight_check(&mut self) {
        self.muscle_bone_weight_checks += 1;
    }
    #[inline]
    fn on_muscle_segment_query(&mut self) {
        self.muscle_segment_queries += 1;
    }
    #[inline]
    fn on_tile_culled_crease(&mut self) {
        self.tile_culled_creases += 1;
    }
    #[inline]
    fn on_tile_culled_muscle(&mut self) {
        self.tile_culled_muscles += 1;
    }
    #[inline]
    fn on_sample_culled_crease(&mut self) {
        self.sample_culled_creases += 1;
    }
    #[inline]
    fn on_sample_culled_muscle(&mut self) {
        self.sample_culled_muscles += 1;
    }
}

/// Conservative `f64` AABB around segment `[p0, p1]` inflated by `radius` plus `64 * f64::EPSILON`
/// rounding slack so any point strictly outside the box is guaranteed to satisfy `dist >= radius`.
#[inline]
fn conservative_segment_aabb(p0: [f64; 3], p1: [f64; 3], radius: f64) -> ([f64; 3], [f64; 3]) {
    let mut min = [0.0_f64; 3];
    let mut max = [0.0_f64; 3];
    for k in 0..3 {
        let s = dmath::max_f64(p0[k].abs(), p1[k].abs()) + radius;
        let pad = radius + 64.0 * f64::EPSILON * s;
        min[k] = dmath::min_f64(p0[k], p1[k]) - pad;
        max[k] = dmath::max_f64(p0[k], p1[k]) + pad;
    }
    (min, max)
}

/// Returns `true` strictly when `p` lies outside `[min, max]` on at least one axis.
/// Fails open (`false`) on `NaN` so malformed/non-finite samples are never skipped.
#[inline]
fn point_outside_aabb(p: [f64; 3], min: [f64; 3], max: [f64; 3]) -> bool {
    p[0] < min[0]
        || p[0] > max[0]
        || p[1] < min[1]
        || p[1] > max[1]
        || p[2] < min[2]
        || p[2] > max[2]
}

/// Returns `true` strictly when a tile's AABB inflated by `r_cum` (plus `16 * f64::EPSILON`
/// coordinate-scaled rounding slack) is disjoint from `[b_min, b_max]`. Fails open (`false`) on
/// `NaN`/`Inf`.
#[inline]
fn tile_disjoint_from_aabb(
    tile_min: [f64; 3],
    tile_max: [f64; 3],
    r_cum: f64,
    b_min: [f64; 3],
    b_max: [f64; 3],
) -> bool {
    let scale = dmath::max_f64(tile_min[0].abs(), tile_max[0].abs())
        + dmath::max_f64(tile_min[1].abs(), tile_max[1].abs())
        + dmath::max_f64(tile_min[2].abs(), tile_max[2].abs())
        + r_cum;
    let pad = r_cum + 16.0 * f64::EPSILON * scale;
    (tile_max[0] + pad) < b_min[0]
        || (tile_min[0] - pad) > b_max[0]
        || (tile_max[1] + pad) < b_min[1]
        || (tile_min[1] - pad) > b_max[1]
        || (tile_max[2] + pad) < b_min[2]
        || (tile_min[2] - pad) > b_max[2]
}

struct PreparedCreasePair {
    bone_a: u16,
    bone_b: u16,
    a0: [f64; 3],
    a1: [f64; 3],
    b0: [f64; 3],
    b1: [f64; 3],
    ra: f64,
    rb: f64,
    bend_angle_rad: f64,
    bulge_height: f64,
    crease_band: f64,
    dorsal_dir: Option<[f64; 3]>,
    min: [f64; 3],
    max: [f64; 3],
    empty: bool,
    max_disp: f64,
}

impl PreparedCreasePair {
    fn from_spec(cp: &CapsuleCreasePair) -> Self {
        let a0 = vec3_to_d3(cp.a_start);
        let a1 = vec3_to_d3(cp.a_end);
        let b0 = vec3_to_d3(cp.b_start);
        let b1 = vec3_to_d3(cp.b_end);
        let ra = f64::from(cp.a_radius);
        let rb = f64::from(cp.b_radius);
        let bend_angle_rad = f64::from(cp.bend_angle_rad);
        let bulge_height = f64::from(cp.bulge_height);
        let bulge_active = bulge_height > 0.0 && smoothstep_f64(0.35, 1.57, bend_angle_rad) > 0.0;
        // When rim bulge is inactive (`bulge_height == 0.0` or `bend_gate == 0.0`), only the
        // Voronoi clamp (`fa > 0.25 && fb > 0.25`, i.e. `da < ra && db < rb`) can move `pos`;
        // otherwise the rim bulge uses `fa > 0 && fb > 0` (`da < 2*ra && db < 2*rb`). Both
        // capsules must contain `pos`, so intersect their boxes.
        let ra_sup = if bulge_active { 2.0 * ra } else { ra };
        let rb_sup = if bulge_active { 2.0 * rb } else { rb };
        let (min_a, max_a) = conservative_segment_aabb(a0, a1, ra_sup);
        let (min_b, max_b) = conservative_segment_aabb(b0, b1, rb_sup);
        let min = [
            dmath::max_f64(min_a[0], min_b[0]),
            dmath::max_f64(min_a[1], min_b[1]),
            dmath::max_f64(min_a[2], min_b[2]),
        ];
        let max = [
            dmath::min_f64(max_a[0], max_b[0]),
            dmath::min_f64(max_a[1], max_b[1]),
            dmath::min_f64(max_a[2], max_b[2]),
        ];
        let empty = min[0] > max[0] || min[1] > max[1] || min[2] > max[2];
        // Voronoi clamp shifts by at most `0.5 * |sa - sb| <= 0.5 * max(ra, rb)` when `da < ra &&
        // db < rb`; active rim bulge shifts by at most `bulge_height`.
        let bulge_disp = if bulge_active { bulge_height } else { 0.0 };
        let max_disp = (0.5 * dmath::max_f64(ra, rb) + bulge_disp) * (1.0 + 32.0 * f64::EPSILON);
        Self {
            bone_a: cp.bone_a,
            bone_b: cp.bone_b,
            a0,
            a1,
            b0,
            b1,
            ra,
            rb,
            bend_angle_rad,
            bulge_height,
            crease_band: f64::from(cp.crease_band),
            dorsal_dir: cp.dorsal_dir.map(vec3_to_d3),
            min,
            max,
            empty,
            max_disp,
        }
    }
}

struct PreparedSoftPad {
    bone_idx: Option<u16>,
    center: [f64; 3],
    n_prop: [f64; 3],
    n_prop_len: f64,
    palmar: [f64; 3],
    a_patch: f64,
    delta: f64,
    r_in: f64,
    r_out: f64,
    peak: f64,
    axial_flare: f64,
    indent_active: bool,
    bulge_active: bool,
    active: bool,
}

impl PreparedSoftPad {
    fn from_spec(pad: &SoftPadDeformSpec) -> Self {
        let n_prop = vec3_to_d3(pad.prop_normal);
        let a_patch = f64::from(pad.patch_radius);
        let delta = f64::from(pad.indentation);
        let r_in = f64::from(pad.bulge_inner_radius);
        let r_out = f64::from(pad.bulge_outer_radius);
        let peak = f64::from(pad.peak_radial_bulge);
        let indent_active = a_patch > 1e-12 && delta > 0.0;
        let bulge_active = peak > 0.0 && r_out > r_in;
        Self {
            bone_idx: pad.bone_idx,
            center: vec3_to_d3(pad.contact_center),
            n_prop,
            n_prop_len: d3_len(n_prop),
            palmar: vec3_to_d3(pad.palmar_dir),
            a_patch,
            delta,
            r_in,
            r_out,
            peak,
            axial_flare: f64::from(pad.axial_flare),
            indent_active,
            bulge_active,
            active: indent_active || bulge_active,
        }
    }

    #[inline]
    fn max_disp(&self, w_max: f64) -> f64 {
        let indent_bound = if self.indent_active {
            self.delta * self.n_prop_len
        } else {
            0.0
        };
        let bulge_bound = if self.bulge_active {
            self.peak * (1.0 + self.axial_flare * self.n_prop_len)
        } else {
            0.0
        };
        w_max * (indent_bound + bulge_bound) * (1.0 + 32.0 * f64::EPSILON)
    }
}

struct PreparedMuscle {
    bone_idx: Option<u16>,
    o: [f64; 3],
    ins: [f64; 3],
    r_belly: f64,
    peak: f64,
    bulge_ratio: f64,
    tension_mod: f64,
    min: [f64; 3],
    max: [f64; 3],
    active: bool,
}

impl PreparedMuscle {
    fn from_spec(mus: &MuscleBellyDeformSpec) -> Self {
        let o = vec3_to_d3(mus.origin);
        let ins = vec3_to_d3(mus.insertion);
        let r_belly = f64::from(mus.belly_radius);
        let (min, max) = conservative_segment_aabb(o, ins, r_belly);
        Self {
            bone_idx: mus.bone_idx,
            o,
            ins,
            r_belly,
            peak: f64::from(mus.peak_displacement),
            bulge_ratio: f64::from(mus.bulge_ratio),
            tension_mod: 0.3 + 0.7 * f64::from(mus.tension_norm),
            min,
            max,
            active: mus.peak_displacement > 0.0 && mus.bulge_ratio != 0.0,
        }
    }

    #[inline]
    fn max_disp(&self, w_max: f64) -> f64 {
        // `bulge_ratio` may be negative (`[-0.20, 0.35]`), so bound magnitude via `.abs()`.
        w_max * self.peak * self.bulge_ratio.abs() * self.tension_mod * (1.0 + 32.0 * f64::EPSILON)
    }
}

/// Evaluates the closed-form Tier A analytical soft-tissue displacement `Δp(p, n)` for one
/// DQS-skinned sample point `p` with unit DQS normal `n`, bone influence `inf`, and
/// tile-filtered prepared descriptor indices, applying per-sample conservative `f64` AABB guards
/// against the **current displaced point** `pos` while preserving exact modifier order and
/// bit-identical floating-point results.
#[allow(clippy::too_many_arguments)]
fn eval_tier_a_displacement_prepared<C: DqsWorkCounter>(
    p: [f64; 3],
    n_dqs: [f64; 3],
    inf: &SkinInfluence,
    creases: &[PreparedCreasePair],
    active_creases: &[usize],
    pads: &[PreparedSoftPad],
    active_pads: &[usize],
    muscles: &[PreparedMuscle],
    active_muscles: &[usize],
    counter: &mut C,
) -> Result<[f64; 3], Error> {
    if active_creases.is_empty() && active_pads.is_empty() && active_muscles.is_empty() {
        return Ok([0.0; 3]);
    }
    let mut pos = p;

    // Stage 2: Simplified Vaillant adjacent-bone capsule crease clamp & rim bulge.
    for &idx in active_creases {
        let cp = &creases[idx];
        if point_outside_aabb(pos, cp.min, cp.max) {
            counter.on_sample_culled_crease();
            continue;
        }
        counter.on_crease_segment_query();
        let (ca, _) = scrim_math::sdf::closest_point_on_segment_f64(cp.a0, cp.a1, pos)
            .map_err(|e| render_err(format!("dqs crease capsule A query failed: {e}")))?;
        let (cb, _) = scrim_math::sdf::closest_point_on_segment_f64(cp.b0, cp.b1, pos)
            .map_err(|e| render_err(format!("dqs crease capsule B query failed: {e}")))?;
        let va = d3_sub(pos, ca);
        let vb = d3_sub(pos, cb);
        let da = d3_len(va);
        let db = d3_len(vb);
        let fa_lin = dmath::max_f64(0.0, 1.0 - da / (2.0 * cp.ra));
        let fb_lin = dmath::max_f64(0.0, 1.0 - db / (2.0 * cp.rb));
        let fa = fa_lin * fa_lin;
        let fb = fb_lin * fb_lin;
        if fa <= 0.0 || fb <= 0.0 {
            continue;
        }
        let ga = if da > 1e-12 {
            d3_scale(va, 1.0 / da)
        } else {
            n_dqs
        };
        let gb = if db > 1e-12 {
            d3_scale(vb, 1.0 / db)
        } else {
            n_dqs
        };
        let g_dot = dmath::clamp_f64(d3_dot(ga, gb), -1.0, 1.0);

        // Crease self-intersection clamp onto Voronoi separating surface `d_a - r_a == d_b - r_b`.
        if fa > 0.25 && fb > 0.25 && g_dot < 0.0 {
            let sa = da - cp.ra;
            let sb = db - cp.rb;
            let wa = bone_weight_for(inf, cp.bone_a);
            let wb = bone_weight_for(inf, cp.bone_b);
            if wa > wb || ((wa - wb).abs() <= 1e-9 && sa > sb) {
                if sb < sa {
                    pos = d3_add(pos, d3_scale(gb, 0.5 * (sa - sb)));
                }
            } else if sa < sb {
                pos = d3_add(pos, d3_scale(ga, 0.5 * (sb - sa)));
            }
        }

        // Localized crease rim bulge modulated by joint bend and gradient angle.
        let u = dmath::max_f64(0.0, 1.0 - (fa - fb).abs() / cp.crease_band);
        if u > 0.0 && cp.bulge_height > 0.0 {
            let bend_gate = smoothstep_f64(0.35, 1.57, cp.bend_angle_rad);
            let theta = f64::from(dmath::acos_clamped(g_dot as f32));
            let ang_gate = smoothstep_f64(0.6, 2.5, theta);
            let dorsal_gate = match cp.dorsal_dir {
                Some(d) => 1.0 - smoothstep_f64(-0.15, 0.35, d3_dot(n_dqs, d)),
                None => 1.0,
            };
            let amp = cp.bulge_height * bend_gate * (u * u) * ang_gate * dorsal_gate;
            pos = d3_add(pos, d3_scale(n_dqs, amp));
        }
    }

    // Stage 3: Soft-pad indentation flattening + exact `16 u^2 (1 - u)^2` annular lateral bulge.
    // Note: indentation extends along the semi-infinite half-cylinder `h < 0`, so soft pads are
    // not box-culled spatially (only statically inactive and zero-region-weight pads are skipped).
    for &idx in active_pads {
        let pad = &pads[idx];
        let w_bone = match pad.bone_idx {
            Some(bi) => bone_weight_for(inf, bi),
            None => 1.0,
        };
        if w_bone <= 0.0 {
            continue;
        }
        let m_palmar = smoothstep_f64(-0.15, 0.35, d3_dot(n_dqs, pad.palmar));
        if m_palmar <= 0.0 {
            continue;
        }
        let d_vec = d3_sub(pos, pad.center);
        let h = d3_dot(d_vec, pad.n_prop);
        let d_tan = d3_sub(d_vec, d3_scale(pad.n_prop, h));
        let r = d3_len(d_tan);

        // Indentation flatten inside contact patch when vertex penetrates below prop plane (`h < 0`).
        if pad.a_patch > 1e-12 && pad.delta > 0.0 && r < pad.a_patch && h < 0.0 {
            let rho = r / pad.a_patch;
            let taper = 1.0 - rho * rho;
            let lift = dmath::min_f64(-h, pad.delta) * taper * m_palmar * w_bone;
            pos = d3_add(pos, d3_scale(pad.n_prop, lift));
        }

        // Volume-preserving `C^1` annular lateral bulge ring (`r_in < r < r_out`).
        if pad.peak > 0.0 && pad.r_out > pad.r_in && r > pad.r_in && r < pad.r_out {
            let axial_band = 1.0 - smoothstep_f64(0.75 * pad.r_out, 2.0 * pad.r_out, h.abs());
            if axial_band > 0.0 {
                let u = (r - pad.r_in) / (pad.r_out - pad.r_in);
                let om = 1.0 - u;
                let bell = 16.0 * (u * u) * (om * om);
                let e_r = d3_scale(d_tan, 1.0 / r);
                let flare = d3_add(e_r, d3_scale(pad.n_prop, pad.axial_flare));
                let amp = pad.peak * bell * m_palmar * w_bone * axial_band;
                pos = d3_add(pos, d3_scale(flare, amp));
            }
        }
    }

    // Stage 4: Constant-volume Hill muscle-belly radial bulge.
    for &idx in active_muscles {
        let mus = &muscles[idx];
        let w_bone = match mus.bone_idx {
            Some(bi) => {
                counter.on_muscle_bone_weight_check();
                bone_weight_for(inf, bi)
            }
            None => 1.0,
        };
        if w_bone <= 0.0 {
            continue;
        }
        if point_outside_aabb(pos, mus.min, mus.max) {
            counter.on_sample_culled_muscle();
            continue;
        }
        counter.on_muscle_segment_query();
        let (closest, t) = scrim_math::sdf::closest_point_on_segment_f64(mus.o, mus.ins, pos)
            .map_err(|e| render_err(format!("dqs muscle belly query failed: {e}")))?;
        let d_rad = d3_len(d3_sub(pos, closest));
        if d_rad >= mus.r_belly {
            continue;
        }
        let bell_t = 4.0 * t * (1.0 - t);
        let e_long = bell_t * bell_t;
        let rad_lin = 1.0 - d_rad / mus.r_belly;
        let e_rad = rad_lin * rad_lin;
        let w_m = w_bone * e_long * e_rad;
        let amp = w_m * mus.peak * mus.bulge_ratio * mus.tension_mod;
        pos = d3_add(pos, d3_scale(n_dqs, amp));
    }

    Ok(d3_sub(pos, p))
}

/// Evaluates the exact unculled Tier A analytical soft-tissue displacement `Δp(p, n)` — retained
/// strictly under `#[cfg(test)]` as the bit-exact reference oracle for verifying spatial culling.
#[cfg(test)]
fn eval_tier_a_displacement_reference(
    p: [f64; 3],
    n_dqs: [f64; 3],
    inf: &SkinInfluence,
    deform: &TierADeformParams<'_>,
) -> Result<[f64; 3], Error> {
    let mut pos = p;

    // Stage 2: Simplified Vaillant adjacent-bone capsule crease clamp & rim bulge.
    for cp in deform.crease_pairs {
        let a0 = vec3_to_d3(cp.a_start);
        let a1 = vec3_to_d3(cp.a_end);
        let b0 = vec3_to_d3(cp.b_start);
        let b1 = vec3_to_d3(cp.b_end);
        let ra = f64::from(cp.a_radius);
        let rb = f64::from(cp.b_radius);
        let (ca, _) = scrim_math::sdf::closest_point_on_segment_f64(a0, a1, pos)
            .map_err(|e| render_err(format!("dqs crease capsule A query failed: {e}")))?;
        let (cb, _) = scrim_math::sdf::closest_point_on_segment_f64(b0, b1, pos)
            .map_err(|e| render_err(format!("dqs crease capsule B query failed: {e}")))?;
        let va = d3_sub(pos, ca);
        let vb = d3_sub(pos, cb);
        let da = d3_len(va);
        let db = d3_len(vb);
        let fa_lin = dmath::max_f64(0.0, 1.0 - da / (2.0 * ra));
        let fb_lin = dmath::max_f64(0.0, 1.0 - db / (2.0 * rb));
        let fa = fa_lin * fa_lin;
        let fb = fb_lin * fb_lin;
        if fa <= 0.0 || fb <= 0.0 {
            continue;
        }
        let ga = if da > 1e-12 {
            d3_scale(va, 1.0 / da)
        } else {
            n_dqs
        };
        let gb = if db > 1e-12 {
            d3_scale(vb, 1.0 / db)
        } else {
            n_dqs
        };
        let g_dot = dmath::clamp_f64(d3_dot(ga, gb), -1.0, 1.0);

        if fa > 0.25 && fb > 0.25 && g_dot < 0.0 {
            let sa = da - ra;
            let sb = db - rb;
            let wa = bone_weight_for(inf, cp.bone_a);
            let wb = bone_weight_for(inf, cp.bone_b);
            if wa > wb || ((wa - wb).abs() <= 1e-9 && sa > sb) {
                if sb < sa {
                    pos = d3_add(pos, d3_scale(gb, 0.5 * (sa - sb)));
                }
            } else if sa < sb {
                pos = d3_add(pos, d3_scale(ga, 0.5 * (sb - sa)));
            }
        }

        let band = f64::from(cp.crease_band);
        let u = dmath::max_f64(0.0, 1.0 - (fa - fb).abs() / band);
        if u > 0.0 && cp.bulge_height > 0.0 {
            let bend_gate = smoothstep_f64(0.35, 1.57, f64::from(cp.bend_angle_rad));
            let theta = f64::from(dmath::acos_clamped(g_dot as f32));
            let ang_gate = smoothstep_f64(0.6, 2.5, theta);
            let dorsal_gate = match cp.dorsal_dir {
                Some(d) => 1.0 - smoothstep_f64(-0.15, 0.35, d3_dot(n_dqs, vec3_to_d3(d))),
                None => 1.0,
            };
            let amp = f64::from(cp.bulge_height) * bend_gate * (u * u) * ang_gate * dorsal_gate;
            pos = d3_add(pos, d3_scale(n_dqs, amp));
        }
    }

    // Stage 3: Soft-pad indentation flattening + exact `16 u^2 (1 - u)^2` annular lateral bulge.
    for pad in deform.soft_pads {
        if pad.indentation <= 0.0 && pad.peak_radial_bulge <= 0.0 {
            continue;
        }
        let w_bone = match pad.bone_idx {
            Some(bi) => bone_weight_for(inf, bi),
            None => 1.0,
        };
        if w_bone <= 0.0 {
            continue;
        }
        let center = vec3_to_d3(pad.contact_center);
        let n_prop = vec3_to_d3(pad.prop_normal);
        let palmar = vec3_to_d3(pad.palmar_dir);
        let m_palmar = smoothstep_f64(-0.15, 0.35, d3_dot(n_dqs, palmar));
        if m_palmar <= 0.0 {
            continue;
        }
        let d_vec = d3_sub(pos, center);
        let h = d3_dot(d_vec, n_prop);
        let d_tan = d3_sub(d_vec, d3_scale(n_prop, h));
        let r = d3_len(d_tan);

        let a_patch = f64::from(pad.patch_radius);
        let delta = f64::from(pad.indentation);
        if a_patch > 1e-12 && delta > 0.0 && r < a_patch && h < 0.0 {
            let rho = r / a_patch;
            let taper = 1.0 - rho * rho;
            let lift = dmath::min_f64(-h, delta) * taper * m_palmar * w_bone;
            pos = d3_add(pos, d3_scale(n_prop, lift));
        }

        let r_in = f64::from(pad.bulge_inner_radius);
        let r_out = f64::from(pad.bulge_outer_radius);
        let peak = f64::from(pad.peak_radial_bulge);
        if peak > 0.0 && r_out > r_in && r > r_in && r < r_out {
            let axial_band = 1.0 - smoothstep_f64(0.75 * r_out, 2.0 * r_out, h.abs());
            if axial_band > 0.0 {
                let u = (r - r_in) / (r_out - r_in);
                let om = 1.0 - u;
                let bell = 16.0 * (u * u) * (om * om);
                let e_r = d3_scale(d_tan, 1.0 / r);
                let flare = d3_add(e_r, d3_scale(n_prop, f64::from(pad.axial_flare)));
                let amp = peak * bell * m_palmar * w_bone * axial_band;
                pos = d3_add(pos, d3_scale(flare, amp));
            }
        }
    }

    // Stage 4: Constant-volume Hill muscle-belly radial bulge.
    for mus in deform.muscles {
        let w_bone = match mus.bone_idx {
            Some(bi) => bone_weight_for(inf, bi),
            None => 1.0,
        };
        if w_bone <= 0.0 || mus.peak_displacement <= 0.0 || mus.bulge_ratio == 0.0 {
            continue;
        }
        let o = vec3_to_d3(mus.origin);
        let ins = vec3_to_d3(mus.insertion);
        let (closest, t) = scrim_math::sdf::closest_point_on_segment_f64(o, ins, pos)
            .map_err(|e| render_err(format!("dqs muscle belly query failed: {e}")))?;
        let d_rad = d3_len(d3_sub(pos, closest));
        let r_belly = f64::from(mus.belly_radius);
        if d_rad >= r_belly {
            continue;
        }
        let bell_t = 4.0 * t * (1.0 - t);
        let e_long = bell_t * bell_t;
        let rad_lin = 1.0 - d_rad / r_belly;
        let e_rad = rad_lin * rad_lin;
        let w_m = w_bone * e_long * e_rad;
        let tension_mod = 0.3 + 0.7 * f64::from(mus.tension_norm);
        let amp = w_m * f64::from(mus.peak_displacement) * f64::from(mus.bulge_ratio) * tension_mod;
        pos = d3_add(pos, d3_scale(n_dqs, amp));
    }

    Ok(d3_sub(pos, p))
}

#[inline]
fn eval_dqs_vertex_pose(
    i: usize,
    v: &Vertex,
    inf: &SkinInfluence,
    dq_bones: &[DualQuatBone],
) -> Result<([f64; 3], [f64; 3]), Error> {
    let len_n = norm_sq(v.normal);
    if !v.uv.iter().chain(&v.position).all(|c| c.is_finite())
        || !len_n.is_finite()
        || len_n <= 1e-12
    {
        return Err(render_err(format!("invalid dqs bind vertex[{i}]")));
    }

    // Deterministic antipodality reference: highest weight lane, tie-break smallest joint then lane.
    let mut ref_lane = 0usize;
    for l in 1..4 {
        let wl = inf.weights[l];
        let wr = inf.weights[ref_lane];
        if wl > wr || (wl == wr && inf.joints[l] < inf.joints[ref_lane]) {
            ref_lane = l;
        }
    }
    let q_ref = dq_bones[usize::from(inf.joints[ref_lane])].qr;

    let mut br = [0.0_f64; 4];
    let mut bd = [0.0_f64; 4];
    let mut b_scale = [0.0_f64; 3];
    for l in 0..4 {
        let w = f64::from(inf.weights[l]);
        if w == 0.0 {
            continue;
        }
        let bone = dq_bones[usize::from(inf.joints[l])];
        let sign = if d4_dot(bone.qr, q_ref) < 0.0 {
            -1.0
        } else {
            1.0
        };
        let ws = w * sign;
        for k in 0..4 {
            br[k] += ws * bone.qr[k];
            bd[k] += ws * bone.qd[k];
        }
        for k in 0..3 {
            b_scale[k] += w * bone.scale[k];
        }
    }

    let norm_r = d4_dot(br, br).sqrt();
    if !norm_r.is_finite() || norm_r <= 1e-6 {
        return Err(render_err(format!(
            "dqs vertex[{i}] blended dual quaternion norm {norm_r} is degenerate"
        )));
    }
    let inv_r = 1.0 / norm_r;
    let r = [br[0] * inv_r, br[1] * inv_r, br[2] * inv_r, br[3] * inv_r];
    let d_raw = [bd[0] * inv_r, bd[1] * inv_r, bd[2] * inv_r, bd[3] * inv_r];
    // Enforce exact unit-dual-quaternion orthogonality `r · d == 0`.
    let rd = d4_dot(r, d_raw);
    let d = [
        d_raw[0] - r[0] * rd,
        d_raw[1] - r[1] * rd,
        d_raw[2] - r[2] * rd,
        d_raw[3] - r[3] * rd,
    ];

    let vr = [r[0], r[1], r[2]];
    let wr = r[3];
    let vd = [d[0], d[1], d[2]];
    let wd = d[3];

    // Scale bind position & cofactor-scale bind normal before unit-quaternion rotation.
    let p_s = [
        f64::from(v.position[0]) * b_scale[0],
        f64::from(v.position[1]) * b_scale[1],
        f64::from(v.position[2]) * b_scale[2],
    ];
    let p_rot = d3_add(
        p_s,
        d3_scale(
            d3_cross(vr, d3_add(d3_cross(vr, p_s), d3_scale(p_s, wr))),
            2.0,
        ),
    );
    let t_dqs = d3_scale(
        d3_add(d3_sub(d3_scale(vd, wr), d3_scale(vr, wd)), d3_cross(vr, vd)),
        2.0,
    );
    let p_dqs = d3_add(p_rot, t_dqs);

    let n_cof = [
        f64::from(v.normal[0]) * (b_scale[1] * b_scale[2]),
        f64::from(v.normal[1]) * (b_scale[2] * b_scale[0]),
        f64::from(v.normal[2]) * (b_scale[0] * b_scale[1]),
    ];
    let n_rot = d3_add(
        n_cof,
        d3_scale(
            d3_cross(vr, d3_add(d3_cross(vr, n_cof), d3_scale(n_cof, wr))),
            2.0,
        ),
    );
    let n_rot_len = d3_len(n_rot);
    if !n_rot_len.is_finite() || n_rot_len <= 1e-12 {
        return Err(render_err(format!(
            "dqs vertex[{i}] produced degenerate rotated normal"
        )));
    }
    let n_dqs = d3_scale(n_rot, 1.0 / n_rot_len);
    Ok((p_dqs, n_dqs))
}

#[inline]
fn finalize_dqs_vertex(
    i: usize,
    v: &Vertex,
    p_final: [f64; 3],
    n_final: [f64; 3],
) -> Result<Vertex, Error> {
    let out_pos = [
        c0(p_final[0] as f32),
        c0(p_final[1] as f32),
        c0(p_final[2] as f32),
    ];
    let out_nrm = [n_final[0] as f32, n_final[1] as f32, n_final[2] as f32];
    let out_n_sq = norm_sq(out_nrm);
    if !out_pos.iter().all(|c| c.is_finite())
        || !out_nrm.iter().all(|c| c.is_finite())
        || !out_n_sq.is_finite()
        || out_n_sq <= 1e-12
    {
        return Err(render_err(format!(
            "dqs vertex[{i}] produced non-finite position or degenerate normal"
        )));
    }
    let inv_n32 = 1.0 / out_n_sq.sqrt();
    Ok(Vertex::new(
        out_pos,
        [
            c0(out_nrm[0] * inv_n32),
            c0(out_nrm[1] * inv_n32),
            c0(out_nrm[2] * inv_n32),
        ],
        [c0(v.uv[0]), c0(v.uv[1])],
    ))
}

/// Accumulates per-bone maximum summed vertex weight for one vertex into `tile_max_w`,
/// accurately summing duplicate joint lanes (weights may sum up to `1.001`).
#[inline]
fn accum_tile_bone_weights(inf: &SkinInfluence, tile_max_w: &mut [f64]) {
    for l in 0..4 {
        let w = f64::from(inf.weights[l]);
        if w == 0.0 {
            continue;
        }
        let bi = inf.joints[l];
        let mut seen = false;
        for prev in 0..l {
            if inf.weights[prev] != 0.0 && inf.joints[prev] == bi {
                seen = true;
                break;
            }
        }
        if seen {
            continue;
        }
        let mut sum_w = w;
        for m in (l + 1)..4 {
            if inf.joints[m] == bi {
                sum_w += f64::from(inf.weights[m]);
            }
        }
        let slot = &mut tile_max_w[usize::from(bi)];
        if sum_w > *slot {
            *slot = sum_w;
        }
    }
}

/// Deforms a bind mesh into `out_vertices` using pure-`f64` **Dual Quaternion Skinning**
/// (Kavan et al. 2008 — zero candy-wrapper twist collapse) followed by optional closed-form
/// Tier A analytical soft-tissue modifiers (Vaillant-inspired capsule crease clamping/bulge,
/// soft-pad indentation + volume-preserving lateral bulge, Hill muscle-belly bulge, and
/// zero-topology tangent-frame FD normal recomputation).
///
/// Atomic on error: validates all buffers, bone decompositions, deformation descriptors, and
/// transformed outputs before writing `out_vertices`. Fails with `E-RENDER` leaving
/// `out_vertices` untouched.
pub fn skin_vertices_dqs_into(
    bind_vertices: &[Vertex],
    influences: &[SkinInfluence],
    palette: &[[f32; 16]],
    deform: &TierADeformParams<'_>,
    out_vertices: &mut [Vertex],
) -> Result<(), Error> {
    let mut noop = NoopDqsWorkCounter;
    skin_vertices_dqs_into_inner(
        bind_vertices,
        influences,
        palette,
        deform,
        out_vertices,
        &mut noop,
    )
}

/// Fixed vertex tile size for exact region-level modifier culling (bit-identical output).
const DQS_DEFORM_TILE: usize = 1024;

fn skin_vertices_dqs_into_inner<C: DqsWorkCounter>(
    bind_vertices: &[Vertex],
    influences: &[SkinInfluence],
    palette: &[[f32; 16]],
    deform: &TierADeformParams<'_>,
    out_vertices: &mut [Vertex],
    counter: &mut C,
) -> Result<(), Error> {
    if bind_vertices.len() != out_vertices.len() || bind_vertices.len() != influences.len() {
        return Err(render_err(format!(
            "dqs skin buffer lengths differ: {} bind, {} influences, {} output",
            bind_vertices.len(),
            influences.len(),
            out_vertices.len()
        )));
    }
    validate_skin_palette(palette)?;
    validate_skin_influences(influences, palette.len())?;
    validate_tier_a_deform(deform, palette.len())?;

    let mut dq_bones = Vec::with_capacity(palette.len());
    for (bi, mat) in palette.iter().enumerate() {
        dq_bones.push(decompose_bone_dual_quat(mat, bi)?);
    }

    let has_deform = !deform.crease_pairs.is_empty()
        || !deform.soft_pads.is_empty()
        || !deform.muscles.is_empty();
    let mut staged = Vec::with_capacity(bind_vertices.len());

    if !has_deform {
        for (i, (v, inf)) in bind_vertices.iter().zip(influences).enumerate() {
            let (p_dqs, n_dqs) = eval_dqs_vertex_pose(i, v, inf, &dq_bones)?;
            staged.push(finalize_dqs_vertex(i, v, p_dqs, n_dqs)?);
        }
        out_vertices.copy_from_slice(&staged);
        return Ok(());
    }

    // Meter-scale finite-difference tangent step (0.1 mm, tuned for anatomical
    // finger/hand/limb meshes in SI meters).
    const FD_EPS: f64 = 1.0e-4;

    let prepared_creases: Vec<PreparedCreasePair> = deform
        .crease_pairs
        .iter()
        .map(PreparedCreasePair::from_spec)
        .collect();
    let prepared_pads: Vec<PreparedSoftPad> = deform
        .soft_pads
        .iter()
        .map(PreparedSoftPad::from_spec)
        .collect();
    let prepared_muscles: Vec<PreparedMuscle> = deform
        .muscles
        .iter()
        .map(PreparedMuscle::from_spec)
        .collect();

    let need_bone_weights = prepared_pads
        .iter()
        .any(|p| p.active && p.bone_idx.is_some())
        || prepared_muscles
            .iter()
            .any(|m| m.active && m.bone_idx.is_some());
    let mut tile_max_w = if need_bone_weights {
        vec![0.0_f64; palette.len()]
    } else {
        Vec::new()
    };

    let tile_cap = bind_vertices.len().min(DQS_DEFORM_TILE);
    let mut tile_poses: Vec<([f64; 3], [f64; 3])> = Vec::with_capacity(tile_cap);
    let mut active_creases: Vec<usize> = Vec::with_capacity(prepared_creases.len());
    let mut active_pads: Vec<usize> = Vec::with_capacity(prepared_pads.len());
    let mut active_muscles: Vec<usize> = Vec::with_capacity(prepared_muscles.len());

    let n_verts = bind_vertices.len();
    let mut tile_start = 0usize;
    while tile_start < n_verts {
        let tile_end = (tile_start + DQS_DEFORM_TILE).min(n_verts);
        tile_poses.clear();
        if need_bone_weights {
            tile_max_w.fill(0.0);
        }

        let mut tile_min = [f64::INFINITY; 3];
        let mut tile_max = [f64::NEG_INFINITY; 3];
        for i in tile_start..tile_end {
            let v = &bind_vertices[i];
            let inf = &influences[i];
            let (p_dqs, n_dqs) = eval_dqs_vertex_pose(i, v, inf, &dq_bones)?;
            if !p_dqs[0].is_finite() || !p_dqs[1].is_finite() || !p_dqs[2].is_finite() {
                return Err(render_err(format!(
                    "dqs vertex[{i}] produced non-finite position or degenerate normal"
                )));
            }
            for k in 0..3 {
                tile_min[k] = dmath::min_f64(tile_min[k], p_dqs[k]);
                tile_max[k] = dmath::max_f64(tile_max[k], p_dqs[k]);
            }
            if need_bone_weights {
                accum_tile_bone_weights(inf, &mut tile_max_w);
            }
            tile_poses.push((p_dqs, n_dqs));
        }

        // Build per-tile active modifier lists in exact original declaration order, advancing a
        // conservative cumulative displacement bound `r_cum` for every retained modifier so a
        // preceding modifier pushing vertices into a later modifier's AABB never causes false
        // culling (and tangent FD probes stay inside `r_cum` from the start). Every retained
        // modifier charges coordinate-scaled `d3_add` rounding slack (`16 * eps * (tile_abs + next)`)
        // so up to 320 sequential outward `f64` roundings at large coordinates can never outrun
        // `r_cum`.
        active_creases.clear();
        active_pads.clear();
        active_muscles.clear();
        let tile_abs = dmath::max_f64(
            dmath::max_f64(tile_min[0].abs(), tile_max[0].abs()),
            dmath::max_f64(
                dmath::max_f64(tile_min[1].abs(), tile_max[1].abs()),
                dmath::max_f64(tile_min[2].abs(), tile_max[2].abs()),
            ),
        );
        let mut r_cum = if deform.recompute_normals_fd {
            let base = FD_EPS * (1.0 + 128.0 * f64::EPSILON);
            base + 16.0 * f64::EPSILON * (tile_abs + base)
        } else {
            0.0
        };

        for (idx, cp) in prepared_creases.iter().enumerate() {
            if cp.empty || tile_disjoint_from_aabb(tile_min, tile_max, r_cum, cp.min, cp.max) {
                counter.on_tile_culled_crease();
                continue;
            }
            active_creases.push(idx);
            let next = r_cum + cp.max_disp;
            r_cum = next + 16.0 * f64::EPSILON * (tile_abs + next);
        }

        for (idx, pad) in prepared_pads.iter().enumerate() {
            if !pad.active {
                continue;
            }
            let w_max = match pad.bone_idx {
                Some(bi) => tile_max_w[usize::from(bi)],
                None => 1.0,
            };
            if w_max <= 0.0 {
                continue;
            }
            active_pads.push(idx);
            let d_pad = pad.max_disp(w_max);
            let next = r_cum + d_pad;
            r_cum = next + 16.0 * f64::EPSILON * (tile_abs + next);
        }

        for (idx, mus) in prepared_muscles.iter().enumerate() {
            if !mus.active {
                counter.on_tile_culled_muscle();
                continue;
            }
            let w_max = match mus.bone_idx {
                Some(bi) => tile_max_w[usize::from(bi)],
                None => 1.0,
            };
            if w_max <= 0.0 || tile_disjoint_from_aabb(tile_min, tile_max, r_cum, mus.min, mus.max)
            {
                counter.on_tile_culled_muscle();
                continue;
            }
            active_muscles.push(idx);
            let d_mus = mus.max_disp(w_max);
            let next = r_cum + d_mus;
            r_cum = next + 16.0 * f64::EPSILON * (tile_abs + next);
        }

        for (local_i, &(p_dqs, n_dqs)) in tile_poses.iter().enumerate() {
            let i = tile_start + local_i;
            let v = &bind_vertices[i];
            let inf = &influences[i];
            let disp0 = eval_tier_a_displacement_prepared(
                p_dqs,
                n_dqs,
                inf,
                &prepared_creases,
                &active_creases,
                &prepared_pads,
                &active_pads,
                &prepared_muscles,
                &active_muscles,
                counter,
            )?;
            let p_def = d3_add(p_dqs, disp0);
            let n_def = if deform.recompute_normals_fd {
                let ref_axis = if n_dqs[1].abs() < 0.9 {
                    [0.0, 1.0, 0.0]
                } else {
                    [1.0, 0.0, 0.0]
                };
                let t1_raw = d3_cross(ref_axis, n_dqs);
                let t1_len = d3_len(t1_raw);
                if t1_len > 1e-12 {
                    let t1 = d3_scale(t1_raw, 1.0 / t1_len);
                    let t2 = d3_cross(n_dqs, t1);
                    let p1_base = d3_add(p_dqs, d3_scale(t1, FD_EPS));
                    let p2_base = d3_add(p_dqs, d3_scale(t2, FD_EPS));
                    let p1 = d3_add(
                        p1_base,
                        eval_tier_a_displacement_prepared(
                            p1_base,
                            n_dqs,
                            inf,
                            &prepared_creases,
                            &active_creases,
                            &prepared_pads,
                            &active_pads,
                            &prepared_muscles,
                            &active_muscles,
                            counter,
                        )?,
                    );
                    let p2 = d3_add(
                        p2_base,
                        eval_tier_a_displacement_prepared(
                            p2_base,
                            n_dqs,
                            inf,
                            &prepared_creases,
                            &active_creases,
                            &prepared_pads,
                            &active_pads,
                            &prepared_muscles,
                            &active_muscles,
                            counter,
                        )?,
                    );
                    let e1 = d3_sub(p1, p_def);
                    let e2 = d3_sub(p2, p_def);
                    let c = d3_cross(e1, e2);
                    let cl = d3_len(c);
                    if cl.is_finite() && cl > 1e-12 {
                        let cand = d3_scale(c, 1.0 / cl);
                        if d3_dot(cand, n_dqs) > 0.0 {
                            cand
                        } else {
                            n_dqs
                        }
                    } else {
                        n_dqs
                    }
                } else {
                    n_dqs
                }
            } else {
                n_dqs
            };
            staged.push(finalize_dqs_vertex(i, v, p_def, n_def)?);
        }

        tile_start = tile_end;
    }

    out_vertices.copy_from_slice(&staged);
    Ok(())
}

#[cfg(test)]
mod prevalidated_tests {
    use super::*;
    use scrim_core::glam::Mat4;
    use scrim_math::spatial::{quat_from_axis_angle, quat_from_rotation_z};

    fn max_joint_of(influences: &[SkinInfluence]) -> u16 {
        influences
            .iter()
            .flat_map(|inf| inf.joints)
            .max()
            .unwrap_or(0)
    }

    fn normal_range_of(vertices: &[Vertex]) -> (f32, f32) {
        let mut lo = f32::INFINITY;
        let mut hi = 0.0_f32;
        for v in vertices {
            let n2 = norm_sq(v.normal);
            if n2 < lo {
                lo = n2;
            }
            if n2 > hi {
                hi = n2;
            }
        }
        (lo, hi)
    }

    fn assert_aabb_bit_exact(a: Aabb, b: Aabb, ctx: &str) {
        assert_eq!(
            a.min.to_array().map(f32::to_bits),
            b.min.to_array().map(f32::to_bits),
            "{ctx}: Aabb.min bits differ: {a:?} vs {b:?}"
        );
        assert_eq!(
            a.max.to_array().map(f32::to_bits),
            b.max.to_array().map(f32::to_bits),
            "{ctx}: Aabb.max bits differ: {a:?} vs {b:?}"
        );
    }

    #[test]
    fn prevalidated_matches_oracle_bit_exact_across_modes_and_negative_zeros() {
        let mut palette = Vec::new();
        for b in 0..8usize {
            let angle = 0.37 * (b as f32) - 0.5;
            let axis = Vec3::new(1.0 + b as f32 * 0.2, 0.5, -0.3 - b as f32 * 0.1).normalize();
            let scale = Vec3::new(0.6 + 0.15 * b as f32, 1.4 - 0.08 * b as f32, 0.9);
            let trans = Vec3::new(-0.0, 0.25 * b as f32, -0.4 * b as f32);
            let mut cols = Mat4::from_scale_rotation_translation(
                scale,
                quat_from_axis_angle(axis, angle),
                trans,
            )
            .to_cols_array();
            if b == 0 {
                // Inject -0.0 entries to verify signed-zero bit parity after canonicalization.
                cols[1] = -0.0;
                cols[12] = -0.0;
            }
            palette.push(cols);
        }

        let mut vertices = Vec::new();
        let mut influences = Vec::new();
        for i in 0..96usize {
            let t = i as f32 / 95.0;
            let pos = [
                t * 2.0 - 1.0,
                (i % 7) as f32 * 0.15 - 0.4,
                if i % 5 == 0 { -0.0 } else { t - 0.5 },
            ];
            let nrm = [0.2 + (i % 3) as f32 * 0.3, -0.4 + (i % 5) as f32 * 0.2, 0.8];
            vertices.push(Vertex::new(pos, nrm, [t, 1.0 - t]));

            let inf = match i % 4 {
                // Consecutive rigid run + mixed single/two/four-bone weights
                0 => SkinInfluence::rigid((i / 12) as u16 % 8),
                1 => {
                    SkinInfluence::from_two((i % 8) as u16, 0.3, ((i + 3) % 8) as u16, 0.7).unwrap()
                }
                2 => SkinInfluence::try_normalized(
                    [
                        (i % 8) as u16,
                        ((i + 1) % 8) as u16,
                        ((i + 2) % 8) as u16,
                        ((i + 3) % 8) as u16,
                    ],
                    [0.1 + 0.01 * (i % 9) as f32, 0.25, 0.35, 0.30],
                )
                .unwrap(),
                _ => SkinInfluence {
                    joints: [(i % 8) as u16, ((i + 5) % 8) as u16, 0, 0],
                    weights: [0.0, 1.0, 0.0, 0.0],
                },
            };
            influences.push(inf);
        }

        let oracle = validate_and_bounds_skinned(&vertices, &influences, &palette).unwrap();
        let max_j = max_joint_of(&influences);
        let range = normal_range_of(&vertices);

        let (fast_prep, tel_prep) = validate_and_bounds_skinned_prevalidated(
            &vertices,
            &influences,
            max_j,
            &palette,
            true,
            Some(range),
        )
        .unwrap();
        assert_aabb_bit_exact(fast_prep, oracle, "prepared_mesh fast path");
        assert_eq!(tel_prep.vertices_walked, vertices.len() as u64);
        assert_eq!(tel_prep.cofactor_fallbacks, 0);

        let (fast_raw, tel_raw) = validate_and_bounds_skinned_prevalidated(
            &vertices,
            &influences,
            max_j,
            &palette,
            false,
            None,
        )
        .unwrap();
        assert_aabb_bit_exact(fast_raw, oracle, "raw unvalidated fast path");
        assert_eq!(tel_raw.vertices_walked, vertices.len() as u64);
        assert_eq!(tel_raw.cofactor_fallbacks, 0);

        // Also match full `skin_vertices_into` deformed vertex positions bit-for-bit.
        let mut skinned = vec![Vertex::new([0.0; 3], [0.0, 0.0, 1.0], [0.0; 2]); vertices.len()];
        skin_vertices_into(&vertices, &influences, &palette, &mut skinned).unwrap();
        let mut min_v = Vec3::splat(f32::INFINITY);
        let mut max_v = Vec3::splat(f32::NEG_INFINITY);
        for v in &skinned {
            min_v.x = dmath::min(min_v.x, v.position[0]);
            min_v.y = dmath::min(min_v.y, v.position[1]);
            min_v.z = dmath::min(min_v.z, v.position[2]);
            max_v.x = dmath::max(max_v.x, v.position[0]);
            max_v.y = dmath::max(max_v.y, v.position[1]);
            max_v.z = dmath::max(max_v.z, v.position[2]);
        }
        let skinned_aabb = Aabb {
            min: Vec3::new(c0(min_v.x), c0(min_v.y), c0(min_v.z)),
            max: Vec3::new(c0(max_v.x), c0(max_v.y), c0(max_v.z)),
        };
        assert_aabb_bit_exact(fast_prep, skinned_aabb, "vs skin_vertices_into");
    }

    #[test]
    fn prevalidated_fallback_catches_collapsed_and_overflowing_normals_and_bad_blends() {
        // 1) Short replacement palette — even when the OOB joint has weight 0.0!
        let verts = vec![
            Vertex::new([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0]),
            Vertex::new([1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0]),
        ];
        let infs = vec![
            SkinInfluence::rigid(0),
            SkinInfluence {
                joints: [0, 5, 0, 0],
                weights: [1.0, 0.0, 0.0, 0.0],
            },
        ];
        let short_pal = vec![Mat4::IDENTITY.to_cols_array(); 2];
        let oracle_err = validate_and_bounds_skinned(&verts, &infs, &short_pal).unwrap_err();
        let fast_err = validate_and_bounds_skinned_prevalidated(
            &verts,
            &infs,
            max_joint_of(&infs),
            &short_pal,
            true,
            Some(normal_range_of(&verts)),
        )
        .unwrap_err();
        assert_eq!(fast_err.message, oracle_err.message);
        assert!(
            fast_err
                .message
                .contains("skin influence[1] lane 1 joint 5 outside palette length 2")
        );

        // 2) Opposite 180-degree rotation blend collapses determinant to 0.
        let deg_pal = vec![
            Mat4::IDENTITY.to_cols_array(),
            Mat4::from_quat(quat_from_rotation_z(std::f32::consts::PI)).to_cols_array(),
        ];
        let half = vec![SkinInfluence::from_two(0, 0.5, 1, 0.5).unwrap(); 2];
        let oracle_det_err = validate_and_bounds_skinned(&verts, &half, &deg_pal).unwrap_err();
        let fast_det_err = validate_and_bounds_skinned_prevalidated(
            &verts,
            &half,
            max_joint_of(&half),
            &deg_pal,
            true,
            Some(normal_range_of(&verts)),
        )
        .unwrap_err();
        assert_eq!(fast_det_err.message, oracle_det_err.message);
        assert!(
            fast_det_err
                .message
                .contains("positive determinant > 1e-12")
        );

        // 3) Extreme anisotropic squash: det = 1e-11 > 1e-12 (valid palette!),
        //    but cofactor on [0, 0, 1] is 1e-7 * 1e-7 = 1e-14 -> norm_sq = 1e-28 <= 1e-12!
        let squash = Mat4::from_scale(Vec3::new(1e-7, 1e-7, 1e3)).to_cols_array();
        validate_skin_palette(&[squash]).unwrap();
        let rigid0 = vec![SkinInfluence::rigid(0); 2];
        let oracle_nrm_err = validate_and_bounds_skinned(&verts, &rigid0, &[squash]).unwrap_err();
        let fast_nrm_err = validate_and_bounds_skinned_prevalidated(
            &verts,
            &rigid0,
            0,
            &[squash],
            true,
            Some(normal_range_of(&verts)),
        )
        .unwrap_err();
        assert_eq!(fast_nrm_err.message, oracle_nrm_err.message);
        assert!(
            fast_nrm_err
                .message
                .contains("degenerate transformed normal")
        );

        // 4) Same extreme squash with normal along X ([1, 0, 0]) yields cofactor 1e-7 * 1e3 = 1e-4
        //    (norm_sq = 1e-8 > 1e-12), so it is VALID and MUST succeed via cofactor fallback!
        let valid_x_verts = vec![
            Vertex::new([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0]),
            Vertex::new([2.0, 1.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0]),
        ];
        let oracle_ok = validate_and_bounds_skinned(&valid_x_verts, &rigid0, &[squash]).unwrap();
        let (fast_ok, tel_ok) = validate_and_bounds_skinned_prevalidated(
            &valid_x_verts,
            &rigid0,
            0,
            &[squash],
            true,
            Some(normal_range_of(&valid_x_verts)),
        )
        .unwrap();
        assert_aabb_bit_exact(fast_ok, oracle_ok, "valid extreme squash fallback");
        assert_eq!(
            tel_ok.cofactor_fallbacks, 2,
            "extreme shear must trigger exact cofactor fallback on every vertex"
        );

        // 5) Huge scale causes transformed normal norm_sq to overflow f32::MAX (must reject!).
        let huge = Mat4::from_scale(Vec3::splat(1e12)).to_cols_array();
        validate_skin_palette(&[huge]).unwrap();
        let oracle_ovf = validate_and_bounds_skinned(&verts, &rigid0, &[huge]).unwrap_err();
        let fast_ovf = validate_and_bounds_skinned_prevalidated(
            &verts,
            &rigid0,
            0,
            &[huge],
            true,
            Some(normal_range_of(&verts)),
        )
        .unwrap_err();
        assert_eq!(fast_ovf.message, oracle_ovf.message);

        // 6) Huge translation causes deformed position overflow (must reject!).
        let huge_t = Mat4::from_translation(Vec3::new(3e38, 0.0, 0.0)).to_cols_array();
        let huge_v = vec![Vertex::new([2e38, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0])];
        let oracle_pos_ovf =
            validate_and_bounds_skinned(&huge_v, &[SkinInfluence::rigid(0)], &[huge_t])
                .unwrap_err();
        let fast_pos_ovf = validate_and_bounds_skinned_prevalidated(
            &huge_v,
            &[SkinInfluence::rigid(0)],
            0,
            &[huge_t],
            true,
            Some(normal_range_of(&huge_v)),
        )
        .unwrap_err();
        assert_eq!(fast_pos_ovf.message, oracle_pos_ovf.message);

        // 7) Unvalidated bind vertex (NaN UV / zero normal) rejected when bind_vertices_validated = false.
        let bad_v = vec![Vertex::new([0.0; 3], [0.0, 0.0, 1.0], [f32::NAN, 0.0])];
        let oracle_bad_v =
            validate_and_bounds_skinned(&bad_v, &[SkinInfluence::rigid(0)], &short_pal)
                .unwrap_err();
        let fast_bad_v = validate_and_bounds_skinned_prevalidated(
            &bad_v,
            &[SkinInfluence::rigid(0)],
            0,
            &short_pal,
            false,
            None,
        )
        .unwrap_err();
        assert_eq!(fast_bad_v.message, oracle_bad_v.message);
        assert!(fast_bad_v.message.contains("invalid skin bind vertex[0]"));
    }

    #[test]
    fn prevalidated_run_length_transitions_and_threshold_boundaries() {
        // Palette mixing:
        //   bone 0: identity (fast_well_conditioned_blend = true)
        //   bone 1: extreme anisotropic squash det=1e-11 (fast = false, normal_certificate_ok = false -> cofactor fallback)
        //   bone 2: uniform scale 9.5 -> f2 = 270.75 > 256.0 (fast = false, f64 normal_certificate_ok = true)
        //   bone 3: uniform scale 0.15 -> det32 = 0.003375 < 1e-2 (fast = false, f64 normal_certificate_ok = true)
        let palette = vec![
            Mat4::IDENTITY.to_cols_array(),
            Mat4::from_scale(Vec3::new(1e-7, 1e-7, 1e3)).to_cols_array(),
            Mat4::from_scale(Vec3::splat(9.5)).to_cols_array(),
            Mat4::from_scale(Vec3::splat(0.15)).to_cols_array(),
        ];
        validate_skin_palette(&palette).unwrap();

        // Transition sequence in one mesh:
        //   v0: bone 0 (fast hit)
        //   v1: bone 1 (slow miss -> cofactor fallback; normal [1,0,0] valid)
        //   v2: bone 1 (repeat hit on same slow key -> MUST still run cofactor fallback!)
        //   v3: bone 2 (straddles f2 > 256 -> f64 cert accepts with 0 fallback)
        //   v4: bone 3 (straddles det32 < 1e-2 -> f64 cert accepts with 0 fallback)
        //   v5: bone 0 (back to fast hit)
        let verts = vec![
            Vertex::new([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0]),
            Vertex::new([1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.2, 0.0]),
            Vertex::new([2.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.4, 0.0]),
            Vertex::new([0.5, 1.0, 0.0], [1.0, 0.0, 0.0], [0.6, 0.0]),
            Vertex::new([-0.5, 0.5, 0.0], [1.0, 0.0, 0.0], [0.8, 0.0]),
            Vertex::new([0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0]),
        ];
        let infs = vec![
            SkinInfluence::rigid(0),
            SkinInfluence::rigid(1),
            SkinInfluence::rigid(1),
            SkinInfluence::rigid(2),
            SkinInfluence::rigid(3),
            SkinInfluence::rigid(0),
        ];

        let oracle = validate_and_bounds_skinned(&verts, &infs, &palette).unwrap();
        let (fast, tel) = validate_and_bounds_skinned_prevalidated(
            &verts,
            &infs,
            max_joint_of(&infs),
            &palette,
            true,
            Some(normal_range_of(&verts)),
        )
        .unwrap();
        assert_aabb_bit_exact(fast, oracle, "run-length transition sequence");
        assert_eq!(tel.influence_blends, 5, "v1 and v2 share one blend");
        assert_eq!(
            tel.cofactor_fallbacks, 2,
            "both v1 and repeated-key v2 must run cofactor fallback"
        );

        // Raw mesh (`normal_len_sq_range = None`) where v0 and v1 share the SAME key (bone 1):
        // v0 has valid X normal (passes cofactor), v1 has collapsing Z normal -> MUST be rejected!
        let raw_verts = vec![
            Vertex::new([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0]),
            Vertex::new([1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0]),
        ];
        let same_key = vec![SkinInfluence::rigid(1), SkinInfluence::rigid(1)];
        let oracle_err = validate_and_bounds_skinned(&raw_verts, &same_key, &palette).unwrap_err();
        let fast_err = validate_and_bounds_skinned_prevalidated(
            &raw_verts, &same_key, 1, &palette, false, None,
        )
        .unwrap_err();
        assert_eq!(fast_err.message, oracle_err.message);
        assert!(fast_err.message.contains("skin vertex[1]"));

        // Raw mesh (`normal_len_sq_range = None`) with same bone 3 (det=0.003375, f2=0.0675):
        // v0 has huge normal (n2=100 -> f64 cert passes), v1 has tiny normal (n2=2.5e-7 -> det^2*n2 < 2.56e-10*f2 -> fallback runs, actual n_out^2 ≈ 1.27e-10 > 1e-12).
        let mixed_n_verts = vec![
            Vertex::new([0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [0.0, 0.0]),
            Vertex::new([1.0, 0.0, 0.0], [0.0005, 0.0, 0.0], [1.0, 0.0]),
        ];
        let same_b3 = vec![SkinInfluence::rigid(3), SkinInfluence::rigid(3)];
        let oracle_mixed = validate_and_bounds_skinned(&mixed_n_verts, &same_b3, &palette).unwrap();
        let (fast_mixed, tel_mixed) = validate_and_bounds_skinned_prevalidated(
            &mixed_n_verts,
            &same_b3,
            3,
            &palette,
            true,
            None,
        )
        .unwrap();
        assert_aabb_bit_exact(fast_mixed, oracle_mixed, "raw mesh mixed normal lengths");
        assert_eq!(tel_mixed.influence_blends, 1);
        assert_eq!(
            tel_mixed.cofactor_fallbacks, 1,
            "only v1 with tiny normal should trigger cofactor fallback"
        );
    }
}

#[cfg(test)]
mod dqs_culling_tests {
    use super::*;
    use scrim_core::glam::{Mat4, Vec3};
    use scrim_math::spatial::quat_from_axis_angle;

    /// Unculled reference evaluator calling `eval_tier_a_displacement_reference` verbatim on every
    /// vertex and FD sample — serves as the exact bit-for-bit (`to_bits()`) oracle.
    fn skin_vertices_dqs_reference(
        bind_vertices: &[Vertex],
        influences: &[SkinInfluence],
        palette: &[[f32; 16]],
        deform: &TierADeformParams<'_>,
        out_vertices: &mut [Vertex],
    ) -> Result<(), Error> {
        if bind_vertices.len() != out_vertices.len() || bind_vertices.len() != influences.len() {
            return Err(render_err("length mismatch".to_string()));
        }
        validate_skin_palette(palette)?;
        validate_skin_influences(influences, palette.len())?;
        validate_tier_a_deform(deform, palette.len())?;
        let mut dq_bones = Vec::with_capacity(palette.len());
        for (bi, mat) in palette.iter().enumerate() {
            dq_bones.push(decompose_bone_dual_quat(mat, bi)?);
        }
        let has_deform = !deform.crease_pairs.is_empty()
            || !deform.soft_pads.is_empty()
            || !deform.muscles.is_empty();
        let mut staged = Vec::with_capacity(bind_vertices.len());
        for (i, (v, inf)) in bind_vertices.iter().zip(influences).enumerate() {
            let (p_dqs, n_dqs) = eval_dqs_vertex_pose(i, v, inf, &dq_bones)?;
            let (p_final, n_final) = if has_deform {
                let disp0 = eval_tier_a_displacement_reference(p_dqs, n_dqs, inf, deform)?;
                let p_def = d3_add(p_dqs, disp0);
                let n_def = if deform.recompute_normals_fd {
                    const FD_EPS: f64 = 1.0e-4;
                    let ref_axis = if n_dqs[1].abs() < 0.9 {
                        [0.0, 1.0, 0.0]
                    } else {
                        [1.0, 0.0, 0.0]
                    };
                    let t1_raw = d3_cross(ref_axis, n_dqs);
                    let t1_len = d3_len(t1_raw);
                    if t1_len > 1e-12 {
                        let t1 = d3_scale(t1_raw, 1.0 / t1_len);
                        let t2 = d3_cross(n_dqs, t1);
                        let p1_base = d3_add(p_dqs, d3_scale(t1, FD_EPS));
                        let p2_base = d3_add(p_dqs, d3_scale(t2, FD_EPS));
                        let p1 = d3_add(
                            p1_base,
                            eval_tier_a_displacement_reference(p1_base, n_dqs, inf, deform)?,
                        );
                        let p2 = d3_add(
                            p2_base,
                            eval_tier_a_displacement_reference(p2_base, n_dqs, inf, deform)?,
                        );
                        let e1 = d3_sub(p1, p_def);
                        let e2 = d3_sub(p2, p_def);
                        let c = d3_cross(e1, e2);
                        let cl = d3_len(c);
                        if cl.is_finite() && cl > 1e-12 {
                            let cand = d3_scale(c, 1.0 / cl);
                            if d3_dot(cand, n_dqs) > 0.0 {
                                cand
                            } else {
                                n_dqs
                            }
                        } else {
                            n_dqs
                        }
                    } else {
                        n_dqs
                    }
                } else {
                    n_dqs
                };
                (p_def, n_def)
            } else {
                (p_dqs, n_dqs)
            };
            staged.push(finalize_dqs_vertex(i, v, p_final, n_final)?);
        }
        out_vertices.copy_from_slice(&staged);
        Ok(())
    }

    fn assert_vertices_bit_exact(actual: &[Vertex], expected: &[Vertex], label: &str) {
        assert_eq!(
            actual.len(),
            expected.len(),
            "{label}: vertex count mismatch"
        );
        for (i, (a, e)) in actual.iter().zip(expected).enumerate() {
            for k in 0..3 {
                assert_eq!(
                    a.position[k].to_bits(),
                    e.position[k].to_bits(),
                    "{label}: vertex[{i}].position[{k}] mismatch: actual={} expected={}",
                    a.position[k],
                    e.position[k]
                );
                assert_eq!(
                    a.normal[k].to_bits(),
                    e.normal[k].to_bits(),
                    "{label}: vertex[{i}].normal[{k}] mismatch: actual={} expected={}",
                    a.normal[k],
                    e.normal[k]
                );
            }
            for k in 0..2 {
                assert_eq!(
                    a.uv[k].to_bits(),
                    e.uv[k].to_bits(),
                    "{label}: vertex[{i}].uv[{k}] mismatch"
                );
            }
        }
    }

    #[test]
    fn issue_337_repro_work_counter_invariance_and_bit_exact_parity() {
        let bind: Vec<Vertex> = (0..128)
            .flat_map(|j| {
                (0..256).map(move |i| {
                    Vertex::new(
                        [(i as f32 - 128.0) * 0.001, 0.0, (j as f32 - 64.0) * 0.001],
                        [0.0, 1.0, 0.0],
                        [i as f32 / 256.0, j as f32 / 128.0],
                    )
                })
            })
            .collect();
        let weights = vec![SkinInfluence::rigid(0); bind.len()];
        let pose = [Mat4::IDENTITY.to_cols_array(); 2];
        let local = MuscleBellyDeformSpec {
            origin: Vec3::new(-0.13, 0.0, 0.0),
            insertion: Vec3::new(0.13, 0.0, 0.0),
            belly_radius: 0.03,
            peak_displacement: 0.008,
            bulge_ratio: 0.2,
            tension_norm: 0.7,
            bone_idx: Some(0),
        };

        // Reference unculled (1, 0) output
        let mut ref_out = bind.clone();
        let ref_muscles = [local];
        skin_vertices_dqs_reference(
            &bind,
            &weights,
            &pose,
            &TierADeformParams {
                muscles: &ref_muscles,
                ..Default::default()
            },
            &mut ref_out,
        )
        .unwrap();

        let mut base_stats: Option<DqsTierAWorkStats> = None;
        for (count, extra_bone) in [(1usize, 0u16), (8, 0), (64, 0), (64, 1)] {
            let mut muscles = vec![local];
            for i in 1..count {
                let dz = Vec3::Z * (0.5 + i as f32 * 0.08);
                muscles.push(MuscleBellyDeformSpec {
                    origin: local.origin + dz,
                    insertion: local.insertion + dz,
                    bone_idx: Some(extra_bone),
                    ..local
                });
            }
            let opts = TierADeformParams {
                muscles: &muscles,
                ..Default::default()
            };
            let mut out = bind.clone();
            let mut stats = DqsTierAWorkStats::default();
            skin_vertices_dqs_into_inner(&bind, &weights, &pose, &opts, &mut out, &mut stats)
                .unwrap();

            assert_vertices_bit_exact(&out, &ref_out, &format!("repro ({count}, {extra_bone})"));

            // Verify non-vacuous deformation matches Issue #337's 15,360 modified vertices
            // (rows strictly inside have position + normal changes; boundary rows have FD normal changes).
            let changed = out
                .iter()
                .zip(&bind)
                .filter(|(a, b)| a.position != b.position || a.normal != b.normal)
                .count();
            assert_eq!(changed, 15_360);

            if let Some(ref base) = base_stats {
                assert_eq!(
                    stats.muscle_segment_queries, base.muscle_segment_queries,
                    "({count}, {extra_bone}) must do zero extra segment queries for distant muscles"
                );
                assert_eq!(
                    stats.muscle_bone_weight_checks, base.muscle_bone_weight_checks,
                    "({count}, {extra_bone}) must do zero extra per-vertex weight checks for distant muscles"
                );
                assert_eq!(
                    stats.tile_culled_muscles,
                    base.tile_culled_muscles + ((count - 1) * 32) as u64,
                    "every tile (32 tiles of 1024 vertices) must cull all {} distant extras on top of baseline local-muscle tile culls",
                    count - 1
                );
            } else {
                // Even for (1, 0), Layer A + Layer B must skip the out-of-range half of the grid.
                let unculled_queries = (bind.len() as u64) * 3;
                assert!(
                    stats.muscle_segment_queries < unculled_queries * 2 / 3,
                    "expected Layer A/B to cull distant rows even on (1, 0); got {} vs {unculled_queries}",
                    stats.muscle_segment_queries
                );
                assert!(stats.muscle_segment_queries > 0);
                assert!(
                    stats.tile_culled_muscles >= 16,
                    "expected out-of-range tiles of local muscle to be tile-culled too; got {}",
                    stats.tile_culled_muscles
                );
                assert!(
                    stats.sample_culled_muscles > 0,
                    "expected Layer A per-sample AABB culling on boundary tiles"
                );
                base_stats = Some(stats);
            }
        }
    }

    #[test]
    fn issue_337_boundary_push_in_weights_creases_pads_and_atomicity() {
        let pose = [
            Mat4::IDENTITY.to_cols_array(),
            Mat4::from_rotation_translation(
                quat_from_axis_angle(Vec3::Y, 2.9),
                Vec3::new(0.25, -0.1, 0.15),
            )
            .to_cols_array(),
            Mat4::from_translation(Vec3::new(500.0, -400.0, 300.0)).to_cols_array(),
            // Bone 3 has rot_y(-2.9), whose real quaternion is antipodal to bone 1's rot_y(+2.9)
            // (`d4_dot(q1, q3) ≈ -0.971 < 0`), genuinely exercising DQS hemisphere sign-flip!
            Mat4::from_rotation_translation(
                quat_from_axis_angle(Vec3::Y, -2.9),
                Vec3::new(0.25, -0.1, 0.15),
            )
            .to_cols_array(),
        ];
        let dq1 = decompose_bone_dual_quat(&pose[1], 1).unwrap();
        let dq3 = decompose_bone_dual_quat(&pose[3], 3).unwrap();
        assert!(
            d4_dot(dq1.qr, dq3.qr) < 0.0,
            "bones 1 and 3 must have strictly negative quaternion dot product to exercise hemisphere flip"
        );

        // 1. Near-radius boundaries + FD tangent crossing (p_dqs strictly outside r_belly,
        //    p_dqs + t1*FD_EPS strictly inside r_belly) with both FD on and FD off.
        {
            let r = 0.05_f32;
            let mus = MuscleBellyDeformSpec {
                origin: Vec3::new(-0.1, 0.0, 0.0),
                insertion: Vec3::new(0.1, 0.0, 0.0),
                belly_radius: r,
                peak_displacement: 0.012,
                bulge_ratio: 0.30,
                tension_norm: 0.9,
                bone_idx: Some(0),
            };
            // Include vertices spanning strict interior, boundary +/-1 ULP, and FD probe distance.
            let bind = vec![
                Vertex::new([0.0, 0.0, r - 1e-5], [0.0, 1.0, 0.0], [0.0, 0.0]),
                Vertex::new(
                    [0.0, 0.0, f32::from_bits(r.to_bits() - 1)],
                    [0.0, 1.0, 0.0],
                    [0.0, 0.0],
                ),
                Vertex::new([0.0, 0.0, r], [0.0, 1.0, 0.0], [0.0, 0.0]),
                Vertex::new(
                    [0.0, 0.0, f32::from_bits(r.to_bits() + 1)],
                    [0.0, 1.0, 0.0],
                    [0.0, 0.0],
                ),
                Vertex::new([0.0, 0.0, r + 5e-5], [0.0, 1.0, 0.0], [0.0, 0.0]),
                Vertex::new([0.0, 0.0, -(r + 5e-5)], [0.0, 1.0, 0.0], [0.0, 0.0]),
                Vertex::new([0.1 + r + 5e-5, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0]),
            ];
            let infs = vec![SkinInfluence::rigid(0); bind.len()];
            for recompute_normals_fd in [false, true] {
                let opts = TierADeformParams {
                    muscles: &[mus],
                    recompute_normals_fd,
                    ..Default::default()
                };
                let mut actual = bind.clone();
                let mut expected = bind.clone();
                skin_vertices_dqs_into(&bind, &infs, &pose, &opts, &mut actual).unwrap();
                skin_vertices_dqs_reference(&bind, &infs, &pose, &opts, &mut expected).unwrap();
                assert_vertices_bit_exact(
                    &actual,
                    &expected,
                    &format!("near-radius + FD crossing (fd={recompute_normals_fd})"),
                );
            }
            // Isolated single vertex strictly outside `mus` (d = sqrt(0.03^2 + (-0.04001)^2) > 0.05)
            // whose FD tangent sample along t1 = cross([1,0,0], [0,1,0]) = (0, 0, +1) reaches inside
            // (z = -0.03991, d = 0.049928 < 0.05) with a +Y radial component tilting the normal.
            let solo = [Vertex::new(
                [0.0, 0.03, -(0.04 + 1e-5)],
                [0.0, 1.0, 0.0],
                [0.0, 0.0],
            )];
            let solo_inf = [SkinInfluence::rigid(0)];
            let opts_fd = TierADeformParams {
                muscles: &[mus],
                recompute_normals_fd: true,
                ..Default::default()
            };
            let mut solo_act = solo;
            let mut solo_ref = solo;
            skin_vertices_dqs_into(&solo, &solo_inf, &pose, &opts_fd, &mut solo_act).unwrap();
            skin_vertices_dqs_reference(&solo, &solo_inf, &pose, &opts_fd, &mut solo_ref).unwrap();
            assert_vertices_bit_exact(&solo_act, &solo_ref, "solo FD tangent crossing");
            assert_ne!(
                solo_act[0].normal,
                [0.0, 1.0, 0.0],
                "FD tangent sample must actually enter the muscle and tilt the normal"
            );
        }

        // 2. Overlapping sequential modifiers pushing vertices INTO a later muscle's AABB:
        //    (a) positive muscle -> second muscle, (b) negative bulge_ratio (-0.20) muscle -> second muscle,
        //    (c) crease pair -> muscle, (d) soft pad (incl. semi-infinite h = -50.0) -> muscle,
        //    (e) zero-weight crease (must NEVER be skipped!) + duplicate-lane `1.001` vertex weights.
        {
            let m_push_pos = MuscleBellyDeformSpec {
                origin: Vec3::new(-0.1, 0.0, 0.0),
                insertion: Vec3::new(0.1, 0.0, 0.0),
                belly_radius: 0.05,
                peak_displacement: 0.25,
                bulge_ratio: 0.35,
                tension_norm: 1.0,
                bone_idx: Some(0),
            };
            // Positioned at y = +0.095 so an undisturbed vertex at y = 0.0 is outside (dist 0.095 > 0.02),
            // but `m_push_pos` displaces along +Y by ~0.0875 -> y ≈ 0.0875 (inside r=0.02 of y=0.095!).
            let m_catch_pos = MuscleBellyDeformSpec {
                origin: Vec3::new(-0.1, 0.095, 0.0),
                insertion: Vec3::new(0.1, 0.095, 0.0),
                belly_radius: 0.02,
                peak_displacement: 0.015,
                bulge_ratio: 0.25,
                tension_norm: 0.8,
                bone_idx: Some(0),
            };
            // Negative bulge_ratio (-0.20) pulls vertex along -Y into `m_catch_neg` at y = -0.055!
            let m_push_neg = MuscleBellyDeformSpec {
                origin: Vec3::new(-0.1, 0.0, 0.2),
                insertion: Vec3::new(0.1, 0.0, 0.2),
                belly_radius: 0.05,
                peak_displacement: 0.25,
                bulge_ratio: -0.20,
                tension_norm: 1.0,
                bone_idx: None,
            };
            let m_catch_neg = MuscleBellyDeformSpec {
                origin: Vec3::new(-0.1, -0.055, 0.2),
                insertion: Vec3::new(0.1, -0.055, 0.2),
                belly_radius: 0.02,
                peak_displacement: 0.012,
                bulge_ratio: 0.25,
                tension_norm: 0.9,
                bone_idx: None,
            };
            // Crease pair (with bone_a=0, bone_b=1 — tested with bone_2-only vertices so wa=wb=0!)
            let crease_local = CapsuleCreasePair {
                bone_a: 0,
                bone_b: 1,
                a_start: Vec3::new(0.0, 0.0, 0.5),
                a_end: Vec3::new(0.0, 0.0, 0.6),
                a_radius: 0.04,
                b_start: Vec3::new(0.0, 0.0, 0.6),
                b_end: Vec3::new(0.0, 0.05, 0.68),
                b_radius: 0.04,
                bend_angle_rad: 1.4,
                bulge_height: 0.02,
                crease_band: 0.4,
                dorsal_dir: None,
            };
            // Statically disjoint crease pair + distant crease pair (both must be tile-culled).
            let crease_disjoint = CapsuleCreasePair {
                a_start: Vec3::new(0.0, 0.0, 0.0),
                a_end: Vec3::new(0.0, 0.0, 0.1),
                b_start: Vec3::new(10.0, 0.0, 0.0),
                b_end: Vec3::new(10.0, 0.0, 0.1),
                ..crease_local
            };
            let crease_distant = CapsuleCreasePair {
                a_start: Vec3::new(0.0, 0.0, 5000.0),
                a_end: Vec3::new(0.0, 0.0, 5000.1),
                b_start: Vec3::new(0.0, 0.0, 5000.1),
                b_end: Vec3::new(0.0, 0.05, 5000.18),
                ..crease_local
            };
            // Soft pad with contact_center at y = 0.0, prop_normal = +Y: a vertex deep below at
            // y = -50.0 (h = -50.0 < 0, r = 0 < a_patch) MUST still be lifted by indentation!
            let pad_deep = SoftPadDeformSpec {
                bone_idx: Some(0),
                contact_center: Vec3::new(0.0, 0.0, -0.5),
                prop_normal: Vec3::Y,
                palmar_dir: Vec3::Y,
                patch_radius: 0.08,
                indentation: 0.05,
                bulge_inner_radius: 0.08,
                bulge_outer_radius: 0.14,
                peak_radial_bulge: 0.015,
                axial_flare: 0.3,
            };
            // Muscle placed right above the deep vertex after pad lift (`y = -49.95`)!
            let m_after_pad = MuscleBellyDeformSpec {
                origin: Vec3::new(-0.1, -49.95, -0.5),
                insertion: Vec3::new(0.1, -49.95, -0.5),
                belly_radius: 0.02,
                peak_displacement: 0.01,
                bulge_ratio: 0.3,
                tension_norm: 1.0,
                bone_idx: Some(0),
            };
            // Statically inactive muscles (`peak_displacement == 0.0` and `bulge_ratio == 0.0`).
            let m_zero_peak = MuscleBellyDeformSpec {
                peak_displacement: 0.0,
                ..m_push_pos
            };
            let m_zero_ratio = MuscleBellyDeformSpec {
                bulge_ratio: 0.0,
                ..m_push_pos
            };

            let bind = vec![
                // Trigger positive sequential push-in with duplicate-lane weight summing to 1.001
                Vertex::new([0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0]),
                // Trigger negative bulge_ratio push-in
                Vertex::new([0.0, 0.0, 0.2], [0.0, 1.0, 0.0], [0.1, 0.0]),
                // Zero-weight crease vertex (weighted only to bone 2 -> lands at ~(0, 0, 0.6) inside crease_local)
                Vertex::new([-500.0, 400.0, -299.4], [0.0, 1.0, 0.0], [0.2, 0.0]),
                // Semi-infinite soft pad indentation vertex (h = -50.0) pushed into `m_after_pad`
                Vertex::new([0.0, -50.0, -0.5], [0.0, 1.0, 0.0], [0.3, 0.0]),
                // Antipodal hemisphere-flip blended vertex (bones 1 and 3: d4_dot(q1, q3) < 0)
                Vertex::new([0.01, 0.02, 0.01], [0.3, 0.9, 0.2], [0.4, 0.0]),
                // Far-from-origin vertex in empty active region testing exact FD normal rounding
                Vertex::new([25.0, -30.0, 40.0], [0.5, 0.7, -0.5], [0.5, 0.0]),
            ];
            let infs = vec![
                // Duplicate joint 0 across two lanes summing to 1.001 (allowed by validate_skin_influences)
                SkinInfluence {
                    joints: [0, 0, 1, 2],
                    weights: [0.5, 0.501, 0.0, 0.0],
                },
                SkinInfluence::rigid(0),
                // Zero weight on both crease bones (0 and 1), pure bone 2 -> lands at ~(0, 0, 0.6) inside crease_local!
                SkinInfluence::rigid(2),
                SkinInfluence::rigid(0),
                // Antipodal bone 1 + bone 3 blend (`d4_dot < 0.0` verified above)
                SkinInfluence {
                    joints: [1, 3, 0, 0],
                    weights: [0.5, 0.5, 0.0, 0.0],
                },
                SkinInfluence::rigid(2),
            ];
            // Measure exact vertex 2 displacement from `crease_local` alone so `m_after_crease`
            // sits strictly outside rest `y = 0` yet catches vertex 2 after `crease_local` lifts it.
            let mut only_crease = bind.clone();
            skin_vertices_dqs_reference(
                &bind,
                &infs,
                &pose,
                &TierADeformParams {
                    crease_pairs: &[crease_local],
                    recompute_normals_fd: true,
                    ..Default::default()
                },
                &mut only_crease,
            )
            .unwrap();
            let crease_lift = only_crease[2].position[1];
            assert!(
                crease_lift > 1e-4,
                "zero-weight crease vertex 2 must lift positively, got {crease_lift}"
            );
            let m_after_crease = MuscleBellyDeformSpec {
                origin: Vec3::new(-0.1, crease_lift + 0.01, 0.6),
                insertion: Vec3::new(0.1, crease_lift + 0.01, 0.6),
                belly_radius: 0.01 + 0.5 * crease_lift,
                peak_displacement: 0.01,
                bulge_ratio: 0.3,
                tension_norm: 1.0,
                bone_idx: Some(2),
            };
            // Verify `m_after_crease` alone does NOT reach vertex 2 before `crease_local` lifts it.
            let mut only_m_after_crease = bind.clone();
            skin_vertices_dqs_reference(
                &bind,
                &infs,
                &pose,
                &TierADeformParams {
                    muscles: &[m_after_crease],
                    recompute_normals_fd: true,
                    ..Default::default()
                },
                &mut only_m_after_crease,
            )
            .unwrap();
            assert_eq!(
                only_m_after_crease[2].position[1].to_bits(),
                0.0_f32.to_bits(),
                "vertex 2 must start strictly outside m_after_crease before crease_local lifts it"
            );

            let creases = [crease_local, crease_disjoint, crease_distant];
            let pads = [pad_deep];
            let muscles = [
                m_push_pos,
                m_catch_pos,
                m_push_neg,
                m_catch_neg,
                m_after_pad,
                m_after_crease,
                m_zero_peak,
                m_zero_ratio,
            ];
            let opts = TierADeformParams {
                crease_pairs: &creases,
                soft_pads: &pads,
                muscles: &muscles,
                recompute_normals_fd: true,
            };
            let mut actual = bind.clone();
            let mut expected = bind.clone();
            let mut stats = DqsTierAWorkStats::default();
            skin_vertices_dqs_into_inner(&bind, &infs, &pose, &opts, &mut actual, &mut stats)
                .unwrap();
            skin_vertices_dqs_reference(&bind, &infs, &pose, &opts, &mut expected).unwrap();
            assert_vertices_bit_exact(&actual, &expected, "push-in/crease/pad/dup-weights");

            // Confirm crease -> muscle push-in activated on zero-weight crease vertex 2.
            assert_ne!(
                actual[2].position[1].to_bits(),
                only_crease[2].position[1].to_bits(),
                "m_after_crease must activate after crease_local pushes vertex 2 into range"
            );
            // Confirm the semi-infinite soft-pad vertex (index 3) lifted AND caught `m_after_pad`!
            assert!(
                actual[3].position[1] > -49.95,
                "vertex 3 must lift via soft pad (-49.95) and bulge further via m_after_pad, got {}",
                actual[3].position[1]
            );
            // Confirm negative bulge_ratio vertex (index 1) moved down and then back up via m_catch_neg.
            let mut only_neg_push = bind.clone();
            skin_vertices_dqs_reference(
                &bind,
                &infs,
                &pose,
                &TierADeformParams {
                    muscles: &[m_push_neg],
                    recompute_normals_fd: true,
                    ..Default::default()
                },
                &mut only_neg_push,
            )
            .unwrap();
            assert_ne!(
                actual[1].position[1].to_bits(),
                only_neg_push[1].position[1].to_bits(),
                "m_catch_neg must activate after m_push_neg pulls vertex 1 into range"
            );
            // Confirm Layer B tile culling and Layer A per-sample culling both fired.
            assert!(stats.tile_culled_creases >= 2);
            assert!(stats.tile_culled_muscles >= 2);
            assert!(
                stats.sample_culled_creases > 0,
                "expected Layer A per-sample crease culling on non-crease vertices in the same tile"
            );
            assert!(
                stats.sample_culled_muscles > 0,
                "expected Layer A per-sample muscle culling on non-muscle vertices in the same tile"
            );
        }

        // 3. Empty-active-tile FD normal exactness at large coordinates (`p_dqs ≈ 500`):
        //    even when all muscles are distant and culled, output must stay 0-ULP bit-exact.
        {
            let bind = vec![
                Vertex::new([0.123, -0.456, 0.789], [0.3, 0.7, 0.648], [0.0, 0.0]),
                Vertex::new([-1.25, 2.5, -3.75], [-0.4, 0.9, 0.173], [1.0, 1.0]),
            ];
            let infs = vec![SkinInfluence::rigid(2); bind.len()];
            let far_muscle = MuscleBellyDeformSpec {
                origin: Vec3::new(-10.0, 0.0, 0.0),
                insertion: Vec3::new(-9.5, 0.0, 0.0),
                belly_radius: 0.05,
                peak_displacement: 0.01,
                bulge_ratio: 0.2,
                tension_norm: 0.5,
                bone_idx: Some(2),
            };
            let opts = TierADeformParams {
                muscles: &[far_muscle],
                recompute_normals_fd: true,
                ..Default::default()
            };
            let mut actual = bind.clone();
            let mut expected = bind.clone();
            let mut stats = DqsTierAWorkStats::default();
            skin_vertices_dqs_into_inner(&bind, &infs, &pose, &opts, &mut actual, &mut stats)
                .unwrap();
            skin_vertices_dqs_reference(&bind, &infs, &pose, &opts, &mut expected).unwrap();
            assert_vertices_bit_exact(&actual, &expected, "empty-active-tile large-coord FD");
            assert_eq!(stats.tile_culled_muscles, 1);
            assert_eq!(stats.muscle_segment_queries, 0);
            assert_eq!(stats.muscle_bone_weight_checks, 0);
        }

        // 4. Late invalid distant descriptor fails atomically with E-RENDER leaving `out` untouched.
        {
            let bind = [Vertex::new([0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0])];
            let infs = [SkinInfluence::rigid(0)];
            let sentinel = Vertex::new([42.0, -7.0, 99.0], [1.0, 0.0, 0.0], [0.25, 0.75]);
            let valid_far = MuscleBellyDeformSpec {
                origin: Vec3::new(0.0, 0.0, 100.0),
                insertion: Vec3::new(0.2, 0.0, 100.0),
                belly_radius: 0.03,
                peak_displacement: 0.008,
                bulge_ratio: 0.2,
                tension_norm: 0.7,
                bone_idx: Some(1),
            };
            let bad_cases = [
                MuscleBellyDeformSpec {
                    bone_idx: Some(99),
                    ..valid_far
                },
                MuscleBellyDeformSpec {
                    origin: Vec3::new(f32::NAN, 0.0, 100.0),
                    ..valid_far
                },
                MuscleBellyDeformSpec {
                    insertion: valid_far.origin,
                    ..valid_far
                },
                MuscleBellyDeformSpec {
                    bulge_ratio: 0.9,
                    ..valid_far
                },
            ];
            for (idx, bad) in bad_cases.into_iter().enumerate() {
                let mut muscles = vec![valid_far; 63];
                muscles.push(bad);
                let mut out = [sentinel];
                let err = skin_vertices_dqs_into(
                    &bind,
                    &infs,
                    &pose,
                    &TierADeformParams {
                        muscles: &muscles,
                        ..Default::default()
                    },
                    &mut out,
                )
                .expect_err(&format!("bad case {idx} must fail validation"));
                assert_eq!(err.code, "E-RENDER");
                assert_vertices_bit_exact(&out, &[sentinel], &format!("atomic untouched {idx}"));
            }
        }
    }

    #[test]
    fn issue_337_adversarial_p0_rounding_drift_multi_tile_and_late_descriptors() {
        // 1. Adversarial P0 counterexample: cumulative outward `d3_add` rounding drift across
        //    64 tilted soft pads + 63 pusher muscles at `x = 524_288.0` (`2^19`, `ulp = 2^-33`)
        //    must NEVER falsely cull catcher `muscles[63]`.
        {
            let ulp = f64::EPSILON * 524_288.0;
            let two_neg_28 = 1.0_f32 / ((1u32 << 28) as f32);
            let contact_x = 524_245.0_f32 + 13.0 / 16.0;
            let catcher_x = 524_288.0_f32 + 0.0625;
            let bind = [Vertex::new(
                [524_288.0, 0.0, 0.0],
                [0.9999, 0.01414, 0.0],
                [0.0, 0.0],
            )];
            let infs = [SkinInfluence::rigid(0)];
            let pose =
                [Mat4::from_translation(Vec3::new(3.0 * (ulp as f32), 0.0, 0.0)).to_cols_array()];
            let pad = SoftPadDeformSpec {
                bone_idx: Some(0),
                contact_center: Vec3::new(contact_x, 90.673, 0.0),
                prop_normal: Vec3::new(0.906_307_8, 0.422_618_3, 0.0),
                palmar_dir: Vec3::X,
                patch_radius: 100_000.0,
                indentation: (0.554 * ulp) as f32,
                bulge_inner_radius: 0.0,
                bulge_outer_radius: 200.0,
                peak_radial_bulge: (0.378 * ulp) as f32,
                axial_flare: 1.0,
            };
            let pads = vec![pad; MAX_TIER_A_SOFT_PADS];
            let pusher = MuscleBellyDeformSpec {
                origin: Vec3::new(524_288.0, 0.0, -0.1),
                insertion: Vec3::new(524_288.0, 0.0, 0.1),
                belly_radius: 0.05,
                peak_displacement: ((0.502 / 0.35) * ulp) as f32,
                bulge_ratio: 0.35,
                tension_norm: 1.0,
                bone_idx: Some(0),
            };
            let catcher = MuscleBellyDeformSpec {
                origin: Vec3::new(catcher_x, 0.0, -0.1),
                insertion: Vec3::new(catcher_x, 0.0, 0.1),
                belly_radius: 0.0625_f32 - 6.0 * two_neg_28,
                peak_displacement: 1_000_000.0,
                bulge_ratio: 0.35,
                tension_norm: 1.0,
                bone_idx: Some(0),
            };
            let mut muscles = vec![pusher; 63];
            muscles.push(catcher);

            let opts_all = TierADeformParams {
                soft_pads: &pads,
                muscles: &muscles,
                recompute_normals_fd: false,
                ..Default::default()
            };
            let mut actual = bind;
            let mut expected = bind;
            skin_vertices_dqs_into(&bind, &infs, &pose, &opts_all, &mut actual).unwrap();
            skin_vertices_dqs_reference(&bind, &infs, &pose, &opts_all, &mut expected).unwrap();
            assert_vertices_bit_exact(&actual, &expected, "P0 x=524288 cumulative d3_add drift");

            let mut only_63 = bind;
            skin_vertices_dqs_reference(
                &bind,
                &infs,
                &pose,
                &TierADeformParams {
                    soft_pads: &pads,
                    muscles: &muscles[..63],
                    recompute_normals_fd: false,
                    ..Default::default()
                },
                &mut only_63,
            )
            .unwrap();
            assert_ne!(
                actual[0].position[1].to_bits(),
                only_63[0].position[1].to_bits(),
                "catcher muscles[63] must fire after 64 pads + 63 pushers drift pos[0] across boundary"
            );
        }

        // 2. Active-modifier large-coordinate parity up to `MAX_TIER_A_COORD` (`9.9e5`) plus
        //    extreme `1e20` vertex coordinates sharing a tile with an origin-local muscle.
        {
            let scale = 9.9e5_f32;
            let bind = [
                Vertex::new([scale, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0]),
                Vertex::new([scale, 0.0, 10.0], [0.0, 1.0, 0.0], [0.5, 0.5]),
            ];
            let infs = [SkinInfluence::rigid(0); 2];
            let pose = [Mat4::IDENTITY.to_cols_array()];
            let mus = MuscleBellyDeformSpec {
                origin: Vec3::new(scale - 100.0, 0.0, 0.0),
                insertion: Vec3::new(scale + 100.0, 0.0, 0.0),
                belly_radius: 20.0,
                peak_displacement: 1.0,
                bulge_ratio: 0.3,
                tension_norm: 0.8,
                bone_idx: Some(0),
            };
            for recompute_normals_fd in [false, true] {
                let opts = TierADeformParams {
                    muscles: &[mus],
                    recompute_normals_fd,
                    ..Default::default()
                };
                let mut actual = bind;
                let mut expected = bind;
                skin_vertices_dqs_into(&bind, &infs, &pose, &opts, &mut actual).unwrap();
                skin_vertices_dqs_reference(&bind, &infs, &pose, &opts, &mut expected).unwrap();
                assert_vertices_bit_exact(
                    &actual,
                    &expected,
                    &format!("large-coord active 9.9e5 fd={recompute_normals_fd}"),
                );
                assert_ne!(
                    actual[0].position[1].to_bits(),
                    bind[0].position[1].to_bits(),
                    "9.9e5 active muscle must deform vertex 0 non-vacuously"
                );
            }

            let extreme_bind = [
                Vertex::new([0.0, 0.0, 0.01], [0.0, 1.0, 0.0], [0.0, 0.0]),
                Vertex::new([1.0e20, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0]),
            ];
            let local_mus = MuscleBellyDeformSpec {
                origin: Vec3::new(-0.1, 0.0, 0.0),
                insertion: Vec3::new(0.1, 0.0, 0.0),
                belly_radius: 0.05,
                peak_displacement: 0.01,
                bulge_ratio: 0.3,
                tension_norm: 0.8,
                bone_idx: Some(0),
            };
            for recompute_normals_fd in [false, true] {
                let opts = TierADeformParams {
                    muscles: &[local_mus],
                    recompute_normals_fd,
                    ..Default::default()
                };
                let mut actual = extreme_bind;
                let mut expected = extreme_bind;
                skin_vertices_dqs_into(&extreme_bind, &infs, &pose, &opts, &mut actual).unwrap();
                skin_vertices_dqs_reference(&extreme_bind, &infs, &pose, &opts, &mut expected)
                    .unwrap();
                assert_vertices_bit_exact(
                    &actual,
                    &expected,
                    &format!("extreme 1e20 tile scale fd={recompute_normals_fd}"),
                );
            }
        }

        // 3. Sequential `crease -> crease` push-in (crease 0 lifts vertex into crease 1's box).
        {
            let pose = [Mat4::IDENTITY.to_cols_array(); 2];
            let bind = [Vertex::new([0.0, 0.0, 0.6001], [0.0, 1.0, 0.0], [0.0, 0.0])];
            let infs = [SkinInfluence::rigid(0)];
            let c0 = CapsuleCreasePair {
                bone_a: 0,
                bone_b: 1,
                a_start: Vec3::new(0.0, 0.0, 0.5),
                a_end: Vec3::new(0.0, 0.0, 0.6),
                a_radius: 0.04,
                b_start: Vec3::new(0.0, 0.0, 0.6),
                b_end: Vec3::new(0.0, 0.05, 0.68),
                b_radius: 0.04,
                bend_angle_rad: 1.5,
                bulge_height: 0.025,
                crease_band: 0.4,
                dorsal_dir: None,
            };
            let mut only_c0 = bind;
            skin_vertices_dqs_reference(
                &bind,
                &infs,
                &pose,
                &TierADeformParams {
                    crease_pairs: &[c0],
                    ..Default::default()
                },
                &mut only_c0,
            )
            .unwrap();
            let y1 = only_c0[0].position[1];
            assert!(y1 > 1e-4, "crease 0 must lift vertex positively, got {y1}");
            let r1 = 0.25 * y1;
            let c1 = CapsuleCreasePair {
                a_start: Vec3::new(0.0, y1, 0.5),
                a_end: Vec3::new(0.0, y1, 0.6),
                a_radius: r1,
                b_start: Vec3::new(0.0, y1, 0.6),
                b_end: Vec3::new(0.0, y1 + 0.05, 0.68),
                b_radius: r1,
                ..c0
            };
            // Verify c1 alone leaves vertex untouched at y = 0 (2*r1 = 0.5*y1 < y1).
            let mut only_c1 = bind;
            skin_vertices_dqs_reference(
                &bind,
                &infs,
                &pose,
                &TierADeformParams {
                    crease_pairs: &[c1],
                    ..Default::default()
                },
                &mut only_c1,
            )
            .unwrap();
            assert_eq!(only_c1[0].position[1].to_bits(), 0.0_f32.to_bits());

            let mut actual = bind;
            let mut expected = bind;
            let opts = TierADeformParams {
                crease_pairs: &[c0, c1],
                recompute_normals_fd: true,
                ..Default::default()
            };
            skin_vertices_dqs_into(&bind, &infs, &pose, &opts, &mut actual).unwrap();
            skin_vertices_dqs_reference(&bind, &infs, &pose, &opts, &mut expected).unwrap();
            assert_vertices_bit_exact(&actual, &expected, "crease->crease sequential push-in");
            assert_ne!(
                actual[0].position[1].to_bits(),
                only_c0[0].position[1].to_bits(),
                "crease 1 must activate after crease 0 lifts vertex into its capsule support"
            );
        }

        // 4. Multi-tile (`2,048` vertices across 2 tiles) heterogeneous bone weights +
        //    non-vacuous tile-boundary push-in (`vertex 1023` pushed into `m_boundary_catch`,
        //    `vertex 1024` untouched).
        {
            let n = DQS_DEFORM_TILE * 2;
            let pose = [Mat4::IDENTITY.to_cols_array(); 2];
            let mut bind = vec![Vertex::new([0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0]); n];
            let mut infs = Vec::with_capacity(n);
            for (i, v) in bind.iter_mut().enumerate() {
                // Tile 0 (except boundary vertex 1023) weighted strictly to bone 1;
                // vertex 1023 weighted to bone 0 at y = 0.03 (pushed to 0.0328 into m_boundary_catch);
                // Tile 1 weighted to bone 0, with vertex 1024 strictly outside all muscles.
                if i < DQS_DEFORM_TILE - 1 {
                    v.position = [0.0, 0.0, 5.0];
                    infs.push(SkinInfluence::rigid(1));
                } else if i == DQS_DEFORM_TILE - 1 {
                    v.position = [0.0, 0.03, 0.0];
                    infs.push(SkinInfluence::rigid(0));
                } else if i == DQS_DEFORM_TILE {
                    v.position = [0.0, 0.0, 0.5];
                    infs.push(SkinInfluence::rigid(0));
                } else {
                    v.position = [0.0, 0.01, 0.0];
                    infs.push(SkinInfluence::rigid(0));
                }
            }
            let m_bone0_push = MuscleBellyDeformSpec {
                origin: Vec3::new(-0.1, 0.0, 0.0),
                insertion: Vec3::new(0.1, 0.0, 0.0),
                belly_radius: 0.05,
                peak_displacement: 0.05,
                bulge_ratio: 0.35,
                tension_norm: 1.0,
                bone_idx: Some(0),
            };
            // Lower boundary sits at `0.066 - 0.034 = 0.032`, strictly between vertex 1023's
            // rest height (`0.03`) and its post-pusher height (`0.0328`).
            let m_boundary_catch = MuscleBellyDeformSpec {
                origin: Vec3::new(-0.1, 0.066, 0.0),
                insertion: Vec3::new(0.1, 0.066, 0.0),
                belly_radius: 0.034,
                peak_displacement: 0.02,
                bulge_ratio: 0.35,
                tension_norm: 1.0,
                bone_idx: Some(0),
            };
            let m_bone1_only = MuscleBellyDeformSpec {
                origin: Vec3::new(-0.1, 0.0, 5.0),
                insertion: Vec3::new(0.1, 0.0, 5.0),
                belly_radius: 0.05,
                peak_displacement: 0.02,
                bulge_ratio: 0.3,
                tension_norm: 1.0,
                bone_idx: Some(1),
            };
            let mut only_catch = bind.clone();
            skin_vertices_dqs_reference(
                &bind,
                &infs,
                &pose,
                &TierADeformParams {
                    muscles: &[m_boundary_catch],
                    recompute_normals_fd: true,
                    ..Default::default()
                },
                &mut only_catch,
            )
            .unwrap();
            assert_eq!(
                only_catch[DQS_DEFORM_TILE - 1].position[1].to_bits(),
                bind[DQS_DEFORM_TILE - 1].position[1].to_bits(),
                "vertex 1023 must start strictly outside m_boundary_catch"
            );
            let mut only_push = bind.clone();
            skin_vertices_dqs_reference(
                &bind,
                &infs,
                &pose,
                &TierADeformParams {
                    muscles: &[m_bone0_push],
                    recompute_normals_fd: true,
                    ..Default::default()
                },
                &mut only_push,
            )
            .unwrap();

            let opts = TierADeformParams {
                muscles: &[m_bone0_push, m_boundary_catch, m_bone1_only],
                recompute_normals_fd: true,
                ..Default::default()
            };
            let mut actual = bind.clone();
            let mut expected = bind.clone();
            let mut stats = DqsTierAWorkStats::default();
            skin_vertices_dqs_into_inner(&bind, &infs, &pose, &opts, &mut actual, &mut stats)
                .unwrap();
            skin_vertices_dqs_reference(&bind, &infs, &pose, &opts, &mut expected).unwrap();
            assert_vertices_bit_exact(&actual, &expected, "multi-tile heterogeneous weights");
            // Tile 1 has zero weight on bone 1, so `m_bone1_only` must be tile-culled on tile 1.
            assert!(
                stats.tile_culled_muscles >= 1,
                "tile 1 must cull bone-1-only muscle via tile_max_w"
            );
            // Vertex 1024 sits strictly outside all muscles and must stay unchanged.
            assert_eq!(
                actual[DQS_DEFORM_TILE].position.map(f32::to_bits),
                bind[DQS_DEFORM_TILE].position.map(f32::to_bits)
            );
            // Vertex 1023 must actually activate `m_boundary_catch` strictly past `only_push`.
            assert_ne!(
                actual[DQS_DEFORM_TILE - 1].position[1].to_bits(),
                only_push[DQS_DEFORM_TILE - 1].position[1].to_bits(),
                "m_boundary_catch must non-vacuously deform boundary vertex 1023 after m_bone0_push"
            );
            assert!(
                actual[DQS_DEFORM_TILE - 1].position[1]
                    > only_push[DQS_DEFORM_TILE - 1].position[1],
                "m_boundary_catch must displace vertex 1023 further along +n_dqs above {}",
                only_push[DQS_DEFORM_TILE - 1].position[1]
            );
        }

        // 5. No-op `SoftPadDeformSpec` (`patch_radius <= 1e-12`, `peak == 0`), unbent
        //    `CapsuleCreasePair` (`bend_angle_rad <= 0.35`, `ra_sup = ra` tightening + exact
        //    threshold `0.35` vs `0.35 + 1 ULP`), and strict duplicate-lane `1.001` `tile_max_w`
        //    reach isolation (catcher reachable ONLY when `w_max > 1.0`).
        {
            let pose = [Mat4::IDENTITY.to_cols_array(); 2];
            let bind = [Vertex::new([0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0])];
            let infs = [SkinInfluence::rigid(0)];
            let noop_pad = SoftPadDeformSpec {
                bone_idx: Some(0),
                contact_center: Vec3::ZERO,
                prop_normal: Vec3::Y,
                palmar_dir: Vec3::Y,
                patch_radius: 1.0e-13,
                indentation: 100.0,
                bulge_inner_radius: 0.0,
                bulge_outer_radius: 0.0,
                peak_radial_bulge: 0.0,
                axial_flare: 0.0,
            };
            let unbent_crease = CapsuleCreasePair {
                bone_a: 0,
                bone_b: 1,
                a_start: Vec3::new(-0.1, 0.0, 0.0),
                a_end: Vec3::new(0.1, 0.0, 0.0),
                a_radius: 0.05,
                b_start: Vec3::new(-0.1, 0.0, 0.0),
                b_end: Vec3::new(0.1, 0.0, 0.0),
                b_radius: 0.05,
                bend_angle_rad: 0.35,
                bulge_height: 1.0,
                crease_band: 0.4,
                dorsal_dir: None,
            };
            let distant_muscle = MuscleBellyDeformSpec {
                origin: Vec3::new(-0.1, 0.5, 0.0),
                insertion: Vec3::new(0.1, 0.5, 0.0),
                belly_radius: 0.05,
                peak_displacement: 0.01,
                bulge_ratio: 0.2,
                tension_norm: 0.7,
                bone_idx: Some(0),
            };
            let opts = TierADeformParams {
                crease_pairs: &[unbent_crease],
                soft_pads: &[noop_pad],
                muscles: &[distant_muscle],
                recompute_normals_fd: true,
            };
            let mut actual = bind;
            let mut expected = bind;
            let mut stats = DqsTierAWorkStats::default();
            skin_vertices_dqs_into_inner(&bind, &infs, &pose, &opts, &mut actual, &mut stats)
                .unwrap();
            skin_vertices_dqs_reference(&bind, &infs, &pose, &opts, &mut expected).unwrap();
            assert_vertices_bit_exact(&actual, &expected, "noop pad + unbent crease");
            assert_eq!(
                stats.tile_culled_muscles, 1,
                "noop pad (delta=100, patch_radius=1e-13) and unbent crease (bulge_height=1, bend=0.35) must not prevent distant muscle at y=0.5 from being tile-culled"
            );

            // Directly exercise `ra_sup = ra` (0.05) vs `2*ra` (0.10) tightening at `y = 0.075`:
            // `bend = 0.35` and `bulge_height = 0.0` must tile-cull, while `bend = 0.35 + 1 ULP`
            // keeps `2*ra` and matches the reference bit-exact.
            let rim_band_v = [Vertex::new([0.0, 0.075, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0])];
            for (label, cp, expect_culled) in [
                ("unbent bend=0.35", unbent_crease, true),
                (
                    "zero bulge_height",
                    CapsuleCreasePair {
                        bend_angle_rad: 1.5,
                        bulge_height: 0.0,
                        ..unbent_crease
                    },
                    true,
                ),
                (
                    "just-bent bend=0.35+1ULP",
                    CapsuleCreasePair {
                        bend_angle_rad: f32::from_bits(0.35_f32.to_bits() + 1),
                        ..unbent_crease
                    },
                    false,
                ),
            ] {
                let mut act = rim_band_v;
                let mut exp = rim_band_v;
                let mut st = DqsTierAWorkStats::default();
                let o = TierADeformParams {
                    crease_pairs: &[cp],
                    recompute_normals_fd: false,
                    ..Default::default()
                };
                skin_vertices_dqs_into_inner(&rim_band_v, &infs, &pose, &o, &mut act, &mut st)
                    .unwrap();
                skin_vertices_dqs_reference(&rim_band_v, &infs, &pose, &o, &mut exp).unwrap();
                assert_vertices_bit_exact(&act, &exp, label);
                assert_eq!(
                    st.tile_culled_creases,
                    u64::from(expect_culled),
                    "{label}: unexpected tile_culled_creases"
                );
            }

            // Duplicate-lane `1.001` `tile_max_w` isolation: `m_dup_push` lifts a vertex from
            // `y = 0.0` to `0.0875` at `w = 1.0` and `0.0875875` at `w = 1.001`. Catcher lower
            // edge sits at `0.10754 - 0.02 = 0.08754` (strictly in `(0.0875, 0.0875875)`), so
            // clamping `tile_max_w` to `1.0` would falsely cull `m_dup_catch`.
            let dup_inf = [SkinInfluence {
                joints: [0, 0, 1, 1],
                weights: [0.5, 0.501, 0.0, 0.0],
            }];
            let m_dup_push = MuscleBellyDeformSpec {
                origin: Vec3::new(-0.1, 0.0, 0.0),
                insertion: Vec3::new(0.1, 0.0, 0.0),
                belly_radius: 0.05,
                peak_displacement: 0.25,
                bulge_ratio: 0.35,
                tension_norm: 1.0,
                bone_idx: Some(0),
            };
            let m_dup_catch = MuscleBellyDeformSpec {
                origin: Vec3::new(-0.1, 0.107_54, 0.0),
                insertion: Vec3::new(0.1, 0.107_54, 0.0),
                belly_radius: 0.02,
                peak_displacement: 0.02,
                bulge_ratio: 0.35,
                tension_norm: 1.0,
                bone_idx: Some(0),
            };
            let mut dup_only_push = bind;
            skin_vertices_dqs_reference(
                &bind,
                &dup_inf,
                &pose,
                &TierADeformParams {
                    muscles: &[m_dup_push],
                    recompute_normals_fd: false,
                    ..Default::default()
                },
                &mut dup_only_push,
            )
            .unwrap();
            let mut dup_act = bind;
            let mut dup_exp = bind;
            let dup_opts = TierADeformParams {
                muscles: &[m_dup_push, m_dup_catch],
                recompute_normals_fd: false,
                ..Default::default()
            };
            skin_vertices_dqs_into(&bind, &dup_inf, &pose, &dup_opts, &mut dup_act).unwrap();
            skin_vertices_dqs_reference(&bind, &dup_inf, &pose, &dup_opts, &mut dup_exp).unwrap();
            assert_vertices_bit_exact(&dup_act, &dup_exp, "dup-lane 1.001 tile_max_w isolation");
            assert_ne!(
                dup_act[0].position[1].to_bits(),
                dup_only_push[0].position[1].to_bits(),
                "m_dup_catch must fire strictly because duplicate-lane weight sums to 1.001 > 1.0"
            );
        }

        // 6. Late invalid `CapsuleCreasePair` and `SoftPadDeformSpec` atomicity (E-RENDER,
        //    output slice untouched bit-for-bit).
        {
            let pose = [Mat4::IDENTITY.to_cols_array(); 2];
            let bind = [Vertex::new([0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0])];
            let infs = [SkinInfluence::rigid(0)];
            let sentinel = Vertex::new([13.0, -29.0, 47.0], [0.0, 0.0, 1.0], [0.1, 0.9]);
            let valid_crease = CapsuleCreasePair {
                bone_a: 0,
                bone_b: 1,
                a_start: Vec3::new(0.0, 0.0, 50.0),
                a_end: Vec3::new(0.0, 0.0, 50.1),
                a_radius: 0.04,
                b_start: Vec3::new(0.0, 0.0, 50.1),
                b_end: Vec3::new(0.0, 0.05, 50.2),
                b_radius: 0.04,
                bend_angle_rad: 1.0,
                bulge_height: 0.01,
                crease_band: 0.4,
                dorsal_dir: None,
            };
            let mut creases = vec![valid_crease; MAX_TIER_A_CREASE_PAIRS - 1];
            creases.push(CapsuleCreasePair {
                a_radius: 0.0,
                ..valid_crease
            });
            let mut out = [sentinel];
            let err = skin_vertices_dqs_into(
                &bind,
                &infs,
                &pose,
                &TierADeformParams {
                    crease_pairs: &creases,
                    ..Default::default()
                },
                &mut out,
            )
            .expect_err("late invalid crease pair must fail");
            assert_eq!(err.code, "E-RENDER");
            assert_vertices_bit_exact(&out, &[sentinel], "late invalid crease atomic");

            let valid_pad = SoftPadDeformSpec {
                bone_idx: Some(0),
                contact_center: Vec3::new(0.0, 50.0, 0.0),
                prop_normal: Vec3::Y,
                palmar_dir: Vec3::Y,
                patch_radius: 0.05,
                indentation: 0.01,
                bulge_inner_radius: 0.05,
                bulge_outer_radius: 0.10,
                peak_radial_bulge: 0.005,
                axial_flare: 0.2,
            };
            let mut pads = vec![valid_pad; MAX_TIER_A_SOFT_PADS - 1];
            pads.push(SoftPadDeformSpec {
                prop_normal: Vec3::ZERO,
                ..valid_pad
            });
            let mut out = [sentinel];
            let err = skin_vertices_dqs_into(
                &bind,
                &infs,
                &pose,
                &TierADeformParams {
                    soft_pads: &pads,
                    ..Default::default()
                },
                &mut out,
            )
            .expect_err("late invalid soft pad must fail");
            assert_eq!(err.code, "E-RENDER");
            assert_vertices_bit_exact(&out, &[sentinel], "late invalid pad atomic");
        }
    }
}
