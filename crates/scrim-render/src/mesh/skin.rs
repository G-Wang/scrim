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

/// Validates a skinned mesh against a skin palette with the exact same per-vertex
/// determinant and transformed-normal rules as [`skin_vertices_into`], returning
/// its deformed local-space [`Aabb`] with zero heap allocations.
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
