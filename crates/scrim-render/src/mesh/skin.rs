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

/// Evaluates the closed-form Tier A analytical soft-tissue displacement `Δp(p, n)` for one
/// DQS-skinned sample point `p` with unit DQS normal `n` and bone influence `inf`.
fn eval_tier_a_displacement(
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

        // Crease self-intersection clamp onto Voronoi separating surface `d_a - r_a == d_b - r_b`.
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

        // Localized crease rim bulge modulated by joint bend and gradient angle.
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

        // Indentation flatten inside contact patch when vertex penetrates below prop plane (`h < 0`).
        let a_patch = f64::from(pad.patch_radius);
        let delta = f64::from(pad.indentation);
        if a_patch > 1e-12 && delta > 0.0 && r < a_patch && h < 0.0 {
            let rho = r / a_patch;
            let taper = 1.0 - rho * rho;
            let lift = dmath::min_f64(-h, delta) * taper * m_palmar * w_bone;
            pos = d3_add(pos, d3_scale(n_prop, lift));
        }

        // Volume-preserving `C^1` annular lateral bulge ring (`r_in < r < r_out`).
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

    for (i, (v, inf)) in bind_vertices.iter().zip(influences).enumerate() {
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

        let (p_final, n_final) = if has_deform {
            let disp0 = eval_tier_a_displacement(p_dqs, n_dqs, inf, deform)?;
            let p_def = d3_add(p_dqs, disp0);
            let n_def = if deform.recompute_normals_fd {
                // Meter-scale finite-difference tangent step (0.1 mm, tuned for anatomical
                // finger/hand/limb meshes in SI meters).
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
                        eval_tier_a_displacement(p1_base, n_dqs, inf, deform)?,
                    );
                    let p2 = d3_add(
                        p2_base,
                        eval_tier_a_displacement(p2_base, n_dqs, inf, deform)?,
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
        staged.push(Vertex::new(
            out_pos,
            [
                c0(out_nrm[0] * inv_n32),
                c0(out_nrm[1] * inv_n32),
                c0(out_nrm[2] * inv_n32),
            ],
            [c0(v.uv[0]), c0(v.uv[1])],
        ));
    }

    out_vertices.copy_from_slice(&staged);
    Ok(())
}
