//! CPU linear blend skinning for an existing position, normal and UV stream.
//!
//! Matrices are column-major model × inverse bind. All four indices address
//! the palette, even for zero weights. Normals use the cofactor of the
//! **blended** linear part, not a blend of transformed normals. No renderer,
//! graphics device or animation crate is required.

use super::{MAX_VERTICES_PER_MESH, Vertex, c0, render_err};
use bytemuck::{Pod, Zeroable};
use scrim_core::Error;
use serde::{Deserialize, Serialize};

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
