//! Stateless baked 2D octahedral HDR reflection probe asset (`ReflectionProbeData`),
//! per-frame configuration (`ReflectionProbeConfig`), and bake specification
//! (`ReflectionProbeBakeSpec`).
//!
//! Designed for cross-architecture bit-exact determinism (`x86_64 == arm64`, `dev == release`,
//! `wasm32`-clean) and strict `wgpu::Limits::downlevel_defaults()` portability:
//! - Stores concatenated `Rgba16Float` mip levels of a `+Y`-up octahedral environment map
//!   (Cigolle et al., *JCGT* 2014).
//! - Roughness mip levels `1..mip_levels` are deterministically GGX-prefiltered on the CPU
//!   using Hammersley filtered importance sampling (Karis 2013; Křivánek & Colbert 2008)
//!   routed exclusively through [`scrim_math::dmath`].
//! - Sampling uses seamless octahedral border wrapping and manual 4-tap `textureLoad`
//!   trilinear interpolation, requiring zero extra samplers and zero float-filterable
//!   extensions.

use super::Camera;
use super::helpers::{aabb_finite, vec3_finite};
use super::render_err;
use crate::mesh::Aabb;
use scrim_core::Error;
use scrim_core::glam::Vec3;
use scrim_math::{dmath, hash::Fnv1a64};
use serde::{Deserialize, Serialize};
use std::f32::consts::PI;
use std::sync::Arc;

/// Minimum supported base mip-0 resolution of a [`ReflectionProbeData`] (`16 × 16`).
pub const MIN_REFLECTION_PROBE_SIZE: u32 = 16;
/// Maximum supported base mip-0 resolution of a [`ReflectionProbeData`] (`256 × 256`).
pub const MAX_REFLECTION_PROBE_SIZE: u32 = 256;
/// Minimum allowed dimension of the smallest mip level (`4 × 4`).
pub const MIN_REFLECTION_PROBE_MIP_SIZE: u32 = 4;
/// Maximum supported mip levels in a [`ReflectionProbeData`] (`6`).
pub const MAX_REFLECTION_PROBE_MIPS: u32 = 6;
/// Maximum total payload size of a [`ReflectionProbeData`] (`1 MiB`).
pub const MAX_REFLECTION_PROBE_BYTES: usize = 1024 * 1024;
/// Maximum allowed linear radiance multiplier on [`ReflectionProbeConfig::intensity`].
pub const MAX_REFLECTION_PROBE_INTENSITY: f32 = 16.0;
/// Minimum cube-face capture resolution accepted by [`ReflectionProbeBakeSpec`].
pub const MIN_REFLECTION_PROBE_FACE_SIZE: u32 = 16;
/// Maximum cube-face capture resolution accepted by [`ReflectionProbeBakeSpec`].
pub const MAX_REFLECTION_PROBE_FACE_SIZE: u32 = 512;
/// Maximum cube-face resolution accepted by [`ReflectionProbeData::from_cube_faces_linear`].
const MAX_CPU_CUBE_FACE_SIZE: u32 = 1024;
/// Deterministic Hammersley sample count per texel during CPU GGX roughness prefiltering.
const GGX_PREFILTER_SAMPLES: usize = 64;
/// Maximum finite IEEE-754 binary16 value (`65504.0`).
const F16_MAX: f32 = 65504.0;

/// Orthonormal right-handed `(forward, right_s, up_u)` bases for the 6 cube faces
/// (`+X, -X, +Y, -Y, +Z, -Z`), shared identically by [`cube_face_cameras`] and
/// [`ReflectionProbeData::from_cube_faces_linear`].
///
/// Every entry satisfies `forward.cross(up_u) == right_s` and `right_s.cross(forward) == up_u`,
/// matching [`Camera::view_matrix`] so projected cube-face pixels and directional lookups
/// stay axis-exact without mirrored reflections.
pub const CUBE_FACE_BASES: [(Vec3, Vec3, Vec3); 6] = [
    (Vec3::X, Vec3::Z, Vec3::Y),         // +X
    (Vec3::NEG_X, Vec3::NEG_Z, Vec3::Y), // -X
    (Vec3::Y, Vec3::X, Vec3::Z),         // +Y
    (Vec3::NEG_Y, Vec3::X, Vec3::NEG_Z), // -Y
    (Vec3::Z, Vec3::NEG_X, Vec3::Y),     // +Z
    (Vec3::NEG_Z, Vec3::X, Vec3::Y),     // -Z
];

/// Builds the 6 validated 90-degree cube-face [`Camera`]s centered at `position`
/// in [`CUBE_FACE_BASES`] order (`+X, -X, +Y, -Y, +Z, -Z`).
pub fn cube_face_cameras(position: Vec3, near: f32, far: f32) -> Result<[Camera; 6], Error> {
    if !vec3_finite(position) {
        return Err(render_err(
            "reflection probe position contains non-finite coordinates",
        ));
    }
    let mut out = Vec::with_capacity(6);
    for (idx, &(fwd, _, up)) in CUBE_FACE_BASES.iter().enumerate() {
        let cam = Camera {
            eye: position,
            target: position + fwd,
            up,
            fov_y_deg: 90.0,
            near,
            far,
        };
        cam.validate().map_err(|e| {
            render_err(format!(
                "reflection probe cube face {idx} camera invalid: {}",
                e.message
            ))
        })?;
        out.push(cam);
    }
    out.try_into()
        .map_err(|_| render_err("failed to construct 6 cube face cameras"))
}

/// Converts a non-negative `f32` linear radiance value to IEEE-754 binary16 (`f16`) bits
/// with round-to-nearest-even.
///
/// Negative, `-0.0`, and `NaN` inputs canonicalize to `+0.0` (`0x0000`); values above
/// `65504.0` (including `+Inf`) clamp to `+65504.0` (`0x7BFF`).
#[must_use]
pub fn f32_to_f16_nonneg_bits(v: f32) -> u16 {
    if !v.is_finite() {
        return if v.is_nan() || v.is_sign_negative() {
            0x0000
        } else {
            0x7BFF
        };
    }
    if v <= 0.0 {
        return 0x0000;
    }
    let bits = v.to_bits();
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;
    if exp == 0 {
        return 0x0000;
    }
    let unbiased = exp - 127;
    if unbiased > 15 {
        return 0x7BFF;
    }
    if unbiased < -14 {
        let shift = (-14 - unbiased) + 13;
        if shift > 24 {
            return 0x0000;
        }
        let full_mant = mant | 0x0080_0000;
        let half_bit = 1u32 << (shift - 1);
        let rem_mask = (1u32 << shift) - 1;
        let rem = full_mant & rem_mask;
        let mut sub = full_mant >> shift;
        if rem > half_bit || (rem == half_bit && (sub & 1) != 0) {
            sub += 1;
        }
        return sub as u16;
    }
    let f16_exp = (unbiased + 15) as u32;
    let rem = mant & 0x1FFF;
    let mut f16_mant = mant >> 13;
    if rem > 0x1000 || (rem == 0x1000 && (f16_mant & 1) != 0) {
        f16_mant += 1;
        if f16_mant == 0x0400 {
            let next_exp = f16_exp + 1;
            if next_exp >= 31 {
                return 0x7BFF;
            }
            return (next_exp as u16) << 10;
        }
    }
    ((f16_exp as u16) << 10) | (f16_mant as u16)
}

/// Decodes IEEE-754 binary16 (`f16`) bits to exact `f32`.
#[must_use]
pub fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exp = u32::from((bits >> 10) & 0x1F);
    let mant = u32::from(bits & 0x03FF);
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        // Subnormal f16: value = (-1)^sign * mant * 2^-24.
        let mut m = mant;
        let mut e = 127u32 - 14u32;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03FF;
        return f32::from_bits(sign | (e << 23) | (m << 13));
    }
    if exp == 0x1F {
        if mant == 0 {
            return f32::from_bits(sign | 0x7F80_0000);
        }
        return f32::from_bits(sign | 0x7FC0_0000 | (mant << 13));
    }
    let f32_exp = exp + (127 - 15);
    f32::from_bits(sign | (f32_exp << 23) | (mant << 13))
}

/// Encodes a 3D world direction onto `+Y`-up octahedral UV coordinates in `[0.0, 1.0]^2`
/// (Cigolle et al., *JCGT* 2014).
#[must_use]
pub fn octahedral_encode(dir: Vec3) -> [f32; 2] {
    let l1 = dir.x.abs() + dir.y.abs() + dir.z.abs();
    if !l1.is_finite() || l1 <= 1e-12 {
        return [0.5, 0.5];
    }
    let mut ox = dir.x / l1;
    let mut oz = dir.z / l1;
    if dir.y < 0.0 {
        let sx = if ox >= 0.0 { 1.0 } else { -1.0 };
        let sz = if oz >= 0.0 { 1.0 } else { -1.0 };
        let nx = (1.0 - oz.abs()) * sx;
        let nz = (1.0 - ox.abs()) * sz;
        ox = nx;
        oz = nz;
    }
    [
        dmath::clamp(ox * 0.5 + 0.5, 0.0, 1.0),
        dmath::clamp(oz * 0.5 + 0.5, 0.0, 1.0),
    ]
}

/// Decodes `+Y`-up octahedral UV coordinates in `[0.0, 1.0]^2` back to a unit 3D direction.
#[must_use]
pub fn octahedral_decode(uv: [f32; 2]) -> Vec3 {
    let u = if uv[0].is_finite() {
        dmath::clamp(uv[0], 0.0, 1.0)
    } else {
        0.5
    };
    let v = if uv[1].is_finite() {
        dmath::clamp(uv[1], 0.0, 1.0)
    } else {
        0.5
    };
    let ox = u * 2.0 - 1.0;
    let oz = v * 2.0 - 1.0;
    let y = 1.0 - ox.abs() - oz.abs();
    let (x, z) = if y < 0.0 {
        let sx = if ox >= 0.0 { 1.0 } else { -1.0 };
        let sz = if oz >= 0.0 { 1.0 } else { -1.0 };
        ((1.0 - oz.abs()) * sx, (1.0 - ox.abs()) * sz)
    } else {
        (ox, oz)
    };
    let len = (x * x + y * y + z * z).sqrt();
    if len.is_finite() && len > 1e-12 {
        Vec3::new(x / len, y / len, z / len)
    } else {
        Vec3::Y
    }
}

/// Seamlessly wraps out-of-bounds octahedral texel coordinates `(ix, iy)` across all four
/// edges and all four `-Y`-pole corners of a `size × size` octahedral mip.
#[must_use]
pub fn octahedral_wrap_texel(mut ix: i32, mut iy: i32, size: u32) -> (u32, u32) {
    let last = (size as i32).saturating_sub(1).max(0);
    if ix < 0 {
        ix = 0;
        iy = last - iy;
    } else if ix > last {
        ix = last;
        iy = last - iy;
    }
    if iy < 0 {
        iy = 0;
        ix = last - ix;
    } else if iy > last {
        iy = last;
        ix = last - ix;
    }
    (ix.clamp(0, last) as u32, iy.clamp(0, last) as u32)
}

#[inline]
fn sanitize_radiance(rgb: [f32; 3]) -> [f32; 3] {
    let clean = |v: f32| {
        if !v.is_finite() {
            if v.is_nan() || v.is_sign_negative() {
                0.0
            } else {
                F16_MAX
            }
        } else {
            dmath::clamp(v, 0.0, F16_MAX)
        }
    };
    [clean(rgb[0]), clean(rgb[1]), clean(rgb[2])]
}

#[inline]
fn duff_tangent_basis(n: Vec3) -> (Vec3, Vec3) {
    // Branchless orthonormal basis (Duff et al., JCGT 2017; see THIRD_PARTY.md).
    let sign = if n.z >= 0.0 { 1.0 } else { -1.0 };
    let a = -1.0 / (sign + n.z);
    let b = n.x * n.y * a;
    let t1 = Vec3::new(1.0 + sign * n.x * n.x * a, sign * b, -sign * n.x);
    let t2 = Vec3::new(b, sign + n.y * n.y * a, -n.y);
    (t1, t2)
}

#[inline]
fn radical_inverse_vdc(bits: u32) -> f32 {
    (bits.reverse_bits() as f32) * 2.328_306_4e-10
}

fn mip_chain_byte_len(base_size: u32, mip_levels: u32) -> Result<usize, Error> {
    if !base_size.is_power_of_two()
        || !(MIN_REFLECTION_PROBE_SIZE..=MAX_REFLECTION_PROBE_SIZE).contains(&base_size)
    {
        return Err(render_err(format!(
            "reflection probe base_size={base_size} must be a power of 2 in {MIN_REFLECTION_PROBE_SIZE}..={MAX_REFLECTION_PROBE_SIZE}"
        )));
    }
    if !(1..=MAX_REFLECTION_PROBE_MIPS).contains(&mip_levels) {
        return Err(render_err(format!(
            "reflection probe mip_levels={mip_levels} must be in 1..={MAX_REFLECTION_PROBE_MIPS}"
        )));
    }
    let min_dim = base_size >> (mip_levels - 1);
    if min_dim < MIN_REFLECTION_PROBE_MIP_SIZE {
        return Err(render_err(format!(
            "reflection probe base_size={base_size} with mip_levels={mip_levels} yields smallest mip {min_dim} < {MIN_REFLECTION_PROBE_MIP_SIZE}"
        )));
    }
    let mut total = 0usize;
    for mip in 0..mip_levels {
        let dim = (base_size >> mip) as usize;
        let level_bytes = dim
            .checked_mul(dim)
            .and_then(|n| n.checked_mul(8))
            .ok_or_else(|| render_err("reflection probe byte size overflow"))?;
        total = total
            .checked_add(level_bytes)
            .ok_or_else(|| render_err("reflection probe total byte size overflow"))?;
    }
    if total > MAX_REFLECTION_PROBE_BYTES {
        return Err(render_err(format!(
            "reflection probe payload ({total} bytes) exceeds MAX_REFLECTION_PROBE_BYTES ({MAX_REFLECTION_PROBE_BYTES})"
        )));
    }
    Ok(total)
}

fn sample_cube_faces_linear(face_size: u32, faces: &[&[[f32; 3]]; 6], dir: Vec3) -> [f32; 3] {
    let ax = dir.x.abs();
    let ay = dir.y.abs();
    let az = dir.z.abs();
    let face = if ax >= ay && ax >= az {
        if dir.x >= 0.0 { 0 } else { 1 }
    } else if ay >= ax && ay >= az {
        if dir.y >= 0.0 { 2 } else { 3 }
    } else if dir.z >= 0.0 {
        4
    } else {
        5
    };
    let (fwd, right_s, up_u) = CUBE_FACE_BASES[face];
    let denom = dmath::max(fwd.dot(dir), 1e-12);
    let ndc_x = right_s.dot(dir) / denom;
    let ndc_y = up_u.dot(dir) / denom;
    let u = dmath::clamp(ndc_x * 0.5 + 0.5, 0.0, 1.0);
    let v = dmath::clamp(0.5 - ndc_y * 0.5, 0.0, 1.0);

    let n = face_size as i32;
    let last = n - 1;
    let fx = u * (face_size as f32) - 0.5;
    let fy = v * (face_size as f32) - 0.5;
    let x0 = fx.floor() as i32;
    let y0 = fy.floor() as i32;
    let tx = dmath::clamp(fx - (x0 as f32), 0.0, 1.0);
    let ty = dmath::clamp(fy - (y0 as f32), 0.0, 1.0);

    let px0 = x0.clamp(0, last) as usize;
    let px1 = (x0 + 1).clamp(0, last) as usize;
    let py0 = y0.clamp(0, last) as usize;
    let py1 = (y0 + 1).clamp(0, last) as usize;
    let stride = face_size as usize;
    let pixels = faces[face];
    let s00 = sanitize_radiance(pixels[py0 * stride + px0]);
    let s10 = sanitize_radiance(pixels[py0 * stride + px1]);
    let s01 = sanitize_radiance(pixels[py1 * stride + px0]);
    let s11 = sanitize_radiance(pixels[py1 * stride + px1]);
    let mut out = [0.0f32; 3];
    for c in 0..3 {
        let top = s00[c] + (s10[c] - s00[c]) * tx;
        let bot = s01[c] + (s11[c] - s01[c]) * tx;
        out[c] = top + (bot - top) * ty;
    }
    out
}

fn sample_oct_grid_bilinear(grid: &[[f32; 3]], dim: u32, uv: [f32; 2]) -> [f32; 3] {
    let fdim = dim as f32;
    let fx = dmath::clamp(uv[0], 0.0, 1.0) * fdim - 0.5;
    let fy = dmath::clamp(uv[1], 0.0, 1.0) * fdim - 0.5;
    let x0 = fx.floor() as i32;
    let y0 = fy.floor() as i32;
    let tx = dmath::clamp(fx - (x0 as f32), 0.0, 1.0);
    let ty = dmath::clamp(fy - (y0 as f32), 0.0, 1.0);
    let (p00x, p00y) = octahedral_wrap_texel(x0, y0, dim);
    let (p10x, p10y) = octahedral_wrap_texel(x0 + 1, y0, dim);
    let (p01x, p01y) = octahedral_wrap_texel(x0, y0 + 1, dim);
    let (p11x, p11y) = octahedral_wrap_texel(x0 + 1, y0 + 1, dim);
    let stride = dim as usize;
    let s00 = grid[p00y as usize * stride + p00x as usize];
    let s10 = grid[p10y as usize * stride + p10x as usize];
    let s01 = grid[p01y as usize * stride + p01x as usize];
    let s11 = grid[p11y as usize * stride + p11x as usize];
    let mut out = [0.0f32; 3];
    for c in 0..3 {
        let top = s00[c] + (s10[c] - s00[c]) * tx;
        let bot = s01[c] + (s11[c] - s01[c]) * tx;
        out[c] = top + (bot - top) * ty;
    }
    out
}

fn build_box_pyramid(base_size: u32, mip0: Vec<[f32; 3]>) -> Vec<(u32, Vec<[f32; 3]>)> {
    let mut levels = vec![(base_size, mip0)];
    let mut dim = base_size;
    while dim > 1 {
        let next_dim = dim >> 1;
        let prev = &levels.last().expect("box pyramid non-empty").1;
        let prev_stride = dim as usize;
        let mut next = Vec::with_capacity((next_dim as usize) * (next_dim as usize));
        for y in 0..next_dim as usize {
            let py = y * 2;
            for x in 0..next_dim as usize {
                let px = x * 2;
                let a = prev[py * prev_stride + px];
                let b = prev[py * prev_stride + px + 1];
                let c = prev[(py + 1) * prev_stride + px];
                let d = prev[(py + 1) * prev_stride + px + 1];
                next.push([
                    (a[0] + b[0] + c[0] + d[0]) * 0.25,
                    (a[1] + b[1] + c[1] + d[1]) * 0.25,
                    (a[2] + b[2] + c[2] + d[2]) * 0.25,
                ]);
            }
        }
        levels.push((next_dim, next));
        dim = next_dim;
    }
    levels
}

fn sample_box_pyramid_trilinear(
    pyramid: &[(u32, Vec<[f32; 3]>)],
    uv: [f32; 2],
    lod: f32,
) -> [f32; 3] {
    let max_idx = pyramid.len() - 1;
    let clamped = dmath::clamp(lod, 0.0, max_idx as f32);
    let m0 = (clamped.floor() as usize).min(max_idx);
    let t = dmath::clamp(clamped - (m0 as f32), 0.0, 1.0);
    let (d0, ref g0) = pyramid[m0];
    let c0 = sample_oct_grid_bilinear(g0, d0, uv);
    if t <= 1e-4 || m0 >= max_idx {
        return c0;
    }
    let (d1, ref g1) = pyramid[m0 + 1];
    let c1 = sample_oct_grid_bilinear(g1, d1, uv);
    [
        c0[0] + (c1[0] - c0[0]) * t,
        c0[1] + (c1[1] - c0[1]) * t,
        c0[2] + (c1[2] - c0[2]) * t,
    ]
}

fn push_rgba16f_grid(dst: &mut Vec<u8>, grid: &[[f32; 3]]) {
    const ONE_F16: [u8; 2] = 0x3C00_u16.to_le_bytes();
    for &rgb in grid {
        dst.extend_from_slice(&f32_to_f16_nonneg_bits(rgb[0]).to_le_bytes());
        dst.extend_from_slice(&f32_to_f16_nonneg_bits(rgb[1]).to_le_bytes());
        dst.extend_from_slice(&f32_to_f16_nonneg_bits(rgb[2]).to_le_bytes());
        dst.extend_from_slice(&ONE_F16);
    }
}

fn prefilter_from_mip0(
    base_size: u32,
    mip_levels: u32,
    mip0: Vec<[f32; 3]>,
) -> Result<ReflectionProbeData, Error> {
    let total_bytes = mip_chain_byte_len(base_size, mip_levels)?;
    let mut bytes = Vec::with_capacity(total_bytes);
    push_rgba16f_grid(&mut bytes, &mip0);

    if mip_levels > 1 {
        let pyramid = build_box_pyramid(base_size, mip0);
        let max_box_mip = (pyramid.len() - 1) as f32;
        let omega_t = (4.0 * PI) / ((base_size as f32) * (base_size as f32));
        let max_out_mip = (mip_levels - 1) as f32;

        for mip in 1..mip_levels {
            let dim = base_size >> mip;
            let t = (mip as f32) / max_out_mip;
            let roughness = 0.04 + 0.96 * t;
            let alpha = dmath::max(roughness * roughness, 0.0016);
            let a2 = alpha * alpha;

            // Precompute Hammersley GGX tangent-space half-vectors and FIS mip levels once per mip.
            let mut samples = [(0.0f32, 0.0f32, 1.0f32, 0.0f32); GGX_PREFILTER_SAMPLES];
            for (i, slot) in samples.iter_mut().enumerate() {
                let u1 = ((i as f32) + 0.5) / (GGX_PREFILTER_SAMPLES as f32);
                let u2 = radical_inverse_vdc(i as u32);
                let cos_theta = ((1.0 - u1) / dmath::max(1.0 + (a2 - 1.0) * u1, 1e-6)).sqrt();
                let sin_theta = dmath::max(1.0 - cos_theta * cos_theta, 0.0).sqrt();
                let (sin_phi, cos_phi) = dmath::sin_cos(2.0 * PI * u2);
                let denom = cos_theta * cos_theta * (a2 - 1.0) + 1.0;
                let d_ggx = a2 / dmath::max(PI * denom * denom, 1e-6);
                let pdf_l = d_ggx * 0.25;
                let omega_s = 1.0 / ((GGX_PREFILTER_SAMPLES as f32) * pdf_l + 1e-6);
                let src_lod = dmath::clamp(
                    0.5 * dmath::log2(dmath::max(omega_s / omega_t, 1.0)),
                    0.0,
                    max_box_mip,
                );
                *slot = (sin_theta * cos_phi, sin_theta * sin_phi, cos_theta, src_lod);
            }

            let inv_dim = 1.0 / (dim as f32);
            let mut mip_grid = Vec::with_capacity((dim as usize) * (dim as usize));
            for y in 0..dim {
                let v = ((y as f32) + 0.5) * inv_dim;
                for x in 0..dim {
                    let u = ((x as f32) + 0.5) * inv_dim;
                    let n = octahedral_decode([u, v]);
                    let (t1, t2) = duff_tangent_basis(n);
                    let mut acc = [0.0f32; 3];
                    let mut w_sum = 0.0f32;
                    for &(hx, hy, hz, src_lod) in &samples {
                        let h = t1 * hx + t2 * hy + n * hz;
                        let l = h * (2.0 * hz) - n;
                        let ndl = l.dot(n);
                        if ndl > 0.0 {
                            let l_uv = octahedral_encode(l);
                            let sample = sample_box_pyramid_trilinear(&pyramid, l_uv, src_lod);
                            acc[0] += sample[0] * ndl;
                            acc[1] += sample[1] * ndl;
                            acc[2] += sample[2] * ndl;
                            w_sum += ndl;
                        }
                    }
                    let rgb = if w_sum > 1e-6 {
                        let inv_w = 1.0 / w_sum;
                        [acc[0] * inv_w, acc[1] * inv_w, acc[2] * inv_w]
                    } else {
                        sample_box_pyramid_trilinear(&pyramid, [u, v], max_box_mip)
                    };
                    mip_grid.push(sanitize_radiance(rgb));
                }
            }
            push_rgba16f_grid(&mut bytes, &mip_grid);
        }
    }

    debug_assert_eq!(bytes.len(), total_bytes);
    ReflectionProbeData::from_rgba16f_mips(base_size, mip_levels, bytes)
}

/// Immutable, content-hashed 2D `+Y`-up octahedral HDR reflection probe mip chain
/// stored as tightly packed little-endian `Rgba16Float` bytes (`base_size` power of 2
/// in `16..=256`, `mip_levels` in `1..=6`, smallest mip `>= 4`).
///
/// Cloning shares pixel storage (`Arc<[u8]>`). Neither `Frame::validate` nor
/// `Frame::ir_hash` re-scans the texels once constructed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReflectionProbeData {
    base_size: u32,
    mip_levels: u32,
    rgba16f: Arc<[u8]>,
    content_hash: [u64; 2],
}

impl ReflectionProbeData {
    /// Validates and wraps tightly packed concatenated `Rgba16Float` mip levels (`mip 0..mip_levels`).
    ///
    /// Rejects non-finite (`NaN`/`±Inf`) or strictly negative `f16` channels and canonicalizes
    /// `-0.0` (`0x8000`) to `+0.0` (`0x0000`) so content hashes are canonical across architectures.
    pub fn from_rgba16f_mips(
        base_size: u32,
        mip_levels: u32,
        rgba16f: impl AsRef<[u8]> + Into<Arc<[u8]>>,
    ) -> Result<Self, Error> {
        let expected_bytes = mip_chain_byte_len(base_size, mip_levels)?;
        let borrowed = rgba16f.as_ref();
        if borrowed.len() != expected_bytes {
            return Err(render_err(format!(
                "reflection probe {base_size}x{base_size} ({mip_levels} mips) requires {expected_bytes} tightly packed Rgba16Float bytes, got {}",
                borrowed.len()
            )));
        }
        let mut owned: Arc<[u8]> = rgba16f.into();
        if owned.len() != expected_bytes {
            return Err(render_err(format!(
                "reflection probe {base_size}x{base_size} ({mip_levels} mips) requires {expected_bytes} tightly packed Rgba16Float bytes, got {}",
                owned.len()
            )));
        }
        let mut has_neg_zero = false;
        for (lane_idx, &pair) in owned.as_chunks::<2>().0.iter().enumerate() {
            let bits = u16::from_le_bytes(pair);
            let exp = (bits >> 10) & 0x1F;
            if exp == 0x1F {
                return Err(render_err(format!(
                    "reflection probe contains non-finite f16 value (0x{bits:04x}) at half-float lane {lane_idx}"
                )));
            }
            if (bits & 0x8000) != 0 {
                if bits == 0x8000 {
                    has_neg_zero = true;
                } else {
                    return Err(render_err(format!(
                        "reflection probe contains negative f16 value (0x{bits:04x}) at half-float lane {lane_idx}"
                    )));
                }
            }
        }
        if has_neg_zero {
            let mut canonical = owned.to_vec();
            for pair in canonical.as_chunks_mut::<2>().0 {
                if u16::from_le_bytes(*pair) == 0x8000 {
                    *pair = [0, 0];
                }
            }
            owned = canonical.into();
        }

        let mut a = Fnv1a64::new();
        let mut b = Fnv1a64::from_seed(0x8422_2325_cbf2_9ce4);
        a.write_u32(base_size);
        a.write_u32(mip_levels);
        a.write_bytes(&owned);
        b.write_u32(base_size);
        b.write_u32(mip_levels);
        b.write_bytes(&owned);
        Ok(Self {
            base_size,
            mip_levels,
            rgba16f: owned,
            content_hash: [a.finish(), b.finish()],
        })
    }

    /// Deterministically bakes a `+Y`-up octahedral HDR probe and its GGX roughness mip chain
    /// on the CPU from an analytic linear radiance callback `env_fn(unit_dir) -> [r, g, b]`.
    pub fn from_linear_env_fn(
        base_size: u32,
        mip_levels: u32,
        mut env_fn: impl FnMut(Vec3) -> [f32; 3],
    ) -> Result<Self, Error> {
        let _ = mip_chain_byte_len(base_size, mip_levels)?;
        let inv_dim = 1.0 / (base_size as f32);
        let mut mip0 = Vec::with_capacity((base_size as usize) * (base_size as usize));
        for y in 0..base_size {
            let v = ((y as f32) + 0.5) * inv_dim;
            for x in 0..base_size {
                let u = ((x as f32) + 0.5) * inv_dim;
                let dir = octahedral_decode([u, v]);
                mip0.push(sanitize_radiance(env_fn(dir)));
            }
        }
        prefilter_from_mip0(base_size, mip_levels, mip0)
    }

    /// Deterministically projects 6 square linear-HDR cube faces (`+X, -X, +Y, -Y, +Z, -Z`
    /// matching [`CUBE_FACE_BASES`] and [`cube_face_cameras`]) onto a `+Y`-up octahedral map
    /// and prefilters its GGX roughness mip chain on the CPU.
    pub fn from_cube_faces_linear(
        face_size: u32,
        faces: &[&[[f32; 3]]; 6],
        base_size: u32,
        mip_levels: u32,
    ) -> Result<Self, Error> {
        if !(1..=MAX_CPU_CUBE_FACE_SIZE).contains(&face_size) {
            return Err(render_err(format!(
                "cube face_size={face_size} must be in 1..={MAX_CPU_CUBE_FACE_SIZE}"
            )));
        }
        let expected_pixels = (face_size as usize)
            .checked_mul(face_size as usize)
            .ok_or_else(|| render_err("cube face pixel count overflow"))?;
        for (idx, face) in faces.iter().enumerate() {
            if face.len() != expected_pixels {
                return Err(render_err(format!(
                    "cube face {idx} requires {expected_pixels} pixels ({face_size}x{face_size}), got {}",
                    face.len()
                )));
            }
        }
        Self::from_linear_env_fn(base_size, mip_levels, |dir| {
            sample_cube_faces_linear(face_size, faces, dir)
        })
    }

    /// Base mip-0 dimension in texels (`16..=256`, power of 2).
    #[inline]
    pub fn base_size(&self) -> u32 {
        self.base_size
    }

    /// Number of stored GGX roughness mip levels (`1..=6`).
    #[inline]
    pub fn mip_levels(&self) -> u32 {
        self.mip_levels
    }

    /// Raw tightly packed little-endian `Rgba16Float` bytes across all stored mip levels.
    #[inline]
    pub fn rgba16f(&self) -> &[u8] {
        &self.rgba16f
    }

    /// Total byte length of [`Self::rgba16f`].
    #[inline]
    pub fn byte_size(&self) -> usize {
        self.rgba16f.len()
    }

    /// 128-bit FNV-1a content hash over `(base_size, mip_levels, rgba16f)`.
    #[inline]
    pub fn content_hash(&self) -> [u64; 2] {
        self.content_hash
    }

    /// Returns `(mip_dim, bytes)` for mip level `mip`, or `None` if `mip >= self.mip_levels()`.
    pub fn mip_slice(&self, mip: u32) -> Option<(u32, &[u8])> {
        if mip >= self.mip_levels {
            return None;
        }
        let mut offset = 0usize;
        for m in 0..mip {
            let d = (self.base_size >> m) as usize;
            offset += d * d * 8;
        }
        let dim = self.base_size >> mip;
        let len = (dim as usize) * (dim as usize) * 8;
        Some((dim, &self.rgba16f[offset..offset + len]))
    }

    /// CPU reference trilinear octahedral fetch matching `shader.wgsl`'s
    /// `sample_reflection_probe(dir, roughness)`.
    #[must_use]
    pub fn sample_linear(&self, dir: Vec3, roughness: f32) -> [f32; 3] {
        let uv = octahedral_encode(dir);
        if self.mip_levels <= 1 {
            return self.sample_mip_bilinear(uv, 0);
        }
        let max_mip = self.mip_levels - 1;
        let r_norm = dmath::clamp((roughness - 0.04) / 0.96, 0.0, 1.0);
        let lod = r_norm * (max_mip as f32);
        let mip0 = (lod.floor() as u32).min(max_mip);
        let t = dmath::clamp(lod - (mip0 as f32), 0.0, 1.0);
        let c0 = self.sample_mip_bilinear(uv, mip0);
        if t <= 1e-4 || mip0 >= max_mip {
            return c0;
        }
        let c1 = self.sample_mip_bilinear(uv, mip0 + 1);
        [
            c0[0] + (c1[0] - c0[0]) * t,
            c0[1] + (c1[1] - c0[1]) * t,
            c0[2] + (c1[2] - c0[2]) * t,
        ]
    }

    fn sample_mip_bilinear(&self, uv: [f32; 2], mip: u32) -> [f32; 3] {
        let Some((dim, bytes)) = self.mip_slice(mip) else {
            return [0.0; 3];
        };
        let fdim = dim as f32;
        let fx = dmath::clamp(uv[0], 0.0, 1.0) * fdim - 0.5;
        let fy = dmath::clamp(uv[1], 0.0, 1.0) * fdim - 0.5;
        let x0 = fx.floor() as i32;
        let y0 = fy.floor() as i32;
        let tx = dmath::clamp(fx - (x0 as f32), 0.0, 1.0);
        let ty = dmath::clamp(fy - (y0 as f32), 0.0, 1.0);
        let read = |ix: i32, iy: i32| -> [f32; 3] {
            let (wx, wy) = octahedral_wrap_texel(ix, iy, dim);
            let off = ((wy as usize) * (dim as usize) + (wx as usize)) * 8;
            let r = f16_bits_to_f32(u16::from_le_bytes([bytes[off], bytes[off + 1]]));
            let g = f16_bits_to_f32(u16::from_le_bytes([bytes[off + 2], bytes[off + 3]]));
            let b = f16_bits_to_f32(u16::from_le_bytes([bytes[off + 4], bytes[off + 5]]));
            [r, g, b]
        };
        let s00 = read(x0, y0);
        let s10 = read(x0 + 1, y0);
        let s01 = read(x0, y0 + 1);
        let s11 = read(x0 + 1, y0 + 1);
        let mut out = [0.0f32; 3];
        for c in 0..3 {
            let top = s00[c] + (s10[c] - s00[c]) * tx;
            let bot = s01[c] + (s11[c] - s01[c]) * tx;
            out[c] = top + (bot - top) * ty;
        }
        out
    }
}

impl Serialize for ReflectionProbeData {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeStruct;
        let mut st = s.serialize_struct("ReflectionProbeData", 3)?;
        st.serialize_field("base_size", &self.base_size)?;
        st.serialize_field("mip_levels", &self.mip_levels)?;
        st.serialize_field("rgba16f", self.rgba16f())?;
        st.end()
    }
}

impl<'de> Deserialize<'de> for ReflectionProbeData {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(rename = "ReflectionProbeData", deny_unknown_fields)]
        struct Wire {
            base_size: u32,
            mip_levels: u32,
            #[serde(deserialize_with = "bounded_rgba16f")]
            rgba16f: Vec<u8>,
        }
        let w = Wire::deserialize(d)?;
        Self::from_rgba16f_mips(w.base_size, w.mip_levels, w.rgba16f)
            .map_err(serde::de::Error::custom)
    }
}

fn bounded_rgba16f<'de, D: serde::Deserializer<'de>>(d: D) -> Result<Vec<u8>, D::Error> {
    struct Bytes;
    impl<'de> serde::de::Visitor<'de> for Bytes {
        type Value = Vec<u8>;
        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("tightly packed Rgba16Float reflection probe mip bytes")
        }
        fn visit_seq<A: serde::de::SeqAccess<'de>>(
            self,
            mut seq: A,
        ) -> Result<Self::Value, A::Error> {
            let mut bytes = Vec::new();
            while let Some(b) = seq.next_element()? {
                if bytes.len() == MAX_REFLECTION_PROBE_BYTES {
                    return Err(serde::de::Error::custom(
                        "reflection probe exceeds MAX_REFLECTION_PROBE_BYTES",
                    ));
                }
                bytes.push(b);
            }
            Ok(bytes)
        }
    }
    d.deserialize_seq(Bytes)
}

#[inline]
const fn default_reflection_probe_intensity() -> f32 {
    1.0
}

/// Per-frame stateless configuration binding an immutable baked [`ReflectionProbeData`]
/// for local specular IBL with optional box-projected parallax correction.
///
/// Setting `intensity == 0.0` cleanly disables probe sampling (falling back to the analytic
/// sky IBL with zero probe fetches).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReflectionProbeConfig {
    /// World-space capture origin of the baked probe (used for box-projected parallax).
    #[serde(with = "crate::mesh::serde_vec3")]
    pub position: Vec3,
    /// Optional world-space room AABB for Lagarde (2012) parallax-corrected reflections.
    /// Fragments outside `box_bounds` cleanly fall back to unprojected probe directions.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub box_bounds: Option<Aabb>,
    /// Linear radiance multiplier in `0.0..=MAX_REFLECTION_PROBE_INTENSITY` (default `1.0`).
    /// Setting `0.0` disables probe sampling and falls back to analytic sky specular IBL.
    #[serde(default = "default_reflection_probe_intensity")]
    pub intensity: f32,
    /// Immutable, content-hashed `+Y`-up octahedral HDR probe asset.
    pub data: ReflectionProbeData,
}

impl ReflectionProbeConfig {
    /// Creates a reflection probe bound at `position` with default `intensity = 1.0` and
    /// unbounded (direction-only) reflections.
    #[must_use]
    pub fn new(position: Vec3, data: ReflectionProbeData) -> Self {
        Self {
            position,
            box_bounds: None,
            intensity: default_reflection_probe_intensity(),
            data,
        }
    }

    /// Enables box-projected parallax correction inside `bounds` (must enclose `position`).
    #[must_use]
    pub fn with_box_bounds(mut self, bounds: Aabb) -> Self {
        self.box_bounds = Some(bounds);
        self
    }

    /// Sets the linear radiance multiplier (`0.0..=MAX_REFLECTION_PROBE_INTENSITY`).
    #[must_use]
    pub fn with_intensity(mut self, intensity: f32) -> Self {
        self.intensity = intensity;
        self
    }

    /// Validates probe position, intensity, and optional box-projection bounds.
    pub fn validate(&self) -> Result<(), Error> {
        if !vec3_finite(self.position) {
            return Err(render_err(
                "reflection_probe.position contains non-finite coordinates",
            ));
        }
        if !self.intensity.is_finite()
            || !(0.0..=MAX_REFLECTION_PROBE_INTENSITY).contains(&self.intensity)
        {
            return Err(render_err(format!(
                "reflection_probe.intensity = {} must be finite and in 0.0..={MAX_REFLECTION_PROBE_INTENSITY}",
                self.intensity
            )));
        }
        if let Some(bounds) = self.box_bounds {
            if !aabb_finite(bounds) {
                return Err(render_err(
                    "reflection_probe.box_bounds contains non-finite coordinates",
                ));
            }
            let extent = bounds.max - bounds.min;
            if !vec3_finite(extent) || extent.x < 1e-4 || extent.y < 1e-4 || extent.z < 1e-4 {
                return Err(render_err(format!(
                    "reflection_probe.box_bounds must have finite positive extents >= 1e-4 on all axes (got min={:?}, max={:?})",
                    bounds.min, bounds.max
                )));
            }
            if self.position.x < bounds.min.x
                || self.position.x > bounds.max.x
                || self.position.y < bounds.min.y
                || self.position.y > bounds.max.y
                || self.position.z < bounds.min.z
                || self.position.z > bounds.max.z
            {
                return Err(render_err(format!(
                    "reflection_probe.position {:?} must lie within box_bounds min={:?}..=max={:?}",
                    self.position, bounds.min, bounds.max
                )));
            }
        }
        let _ = mip_chain_byte_len(self.data.base_size(), self.data.mip_levels())?;
        Ok(())
    }
}

/// Caller-owned specification for baking a [`ReflectionProbeData`] from a [`super::Frame`]
/// via `Renderer::bake_reflection_probe`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReflectionProbeBakeSpec {
    /// World-space capture origin of the 6 cube-face cameras.
    #[serde(with = "crate::mesh::serde_vec3")]
    pub position: Vec3,
    /// Near clip plane in world meters (`> 0.0`, default `0.05`).
    pub near: f32,
    /// Far clip plane in world meters (`> near`, default `100.0`).
    pub far: f32,
    /// Square resolution of each temporary cube face render (`16..=512`, default `128`).
    pub face_size: u32,
    /// Output octahedral mip-0 resolution (`16..=256`, power of 2, default `128`).
    pub probe_size: u32,
    /// Output GGX roughness mip count (`1..=6`, smallest mip `>= 4`, default `5`).
    pub mip_levels: u32,
    /// Instance IDs omitted during probe capture (e.g., curved metallic hero meshes at
    /// `position` so they do not occlude their own surrounding room; capped at
    /// [`super::MAX_INSTANCES`]).
    #[serde(
        default,
        skip_serializing_if = "Vec::is_empty",
        deserialize_with = "bounded_exclude_ids"
    )]
    pub exclude_ids: Vec<u64>,
}

fn bounded_exclude_ids<'de, D: serde::Deserializer<'de>>(d: D) -> Result<Vec<u64>, D::Error> {
    struct Ids;
    impl<'de> serde::de::Visitor<'de> for Ids {
        type Value = Vec<u64>;
        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("a bounded list of excluded instance IDs")
        }
        fn visit_seq<A: serde::de::SeqAccess<'de>>(
            self,
            mut seq: A,
        ) -> Result<Self::Value, A::Error> {
            let mut ids = Vec::new();
            while let Some(id) = seq.next_element()? {
                if ids.len() == super::MAX_INSTANCES {
                    return Err(serde::de::Error::custom(format!(
                        "reflection probe exclude_ids exceed MAX_INSTANCES ({})",
                        super::MAX_INSTANCES
                    )));
                }
                ids.push(id);
            }
            Ok(ids)
        }
    }
    d.deserialize_seq(Ids)
}

impl ReflectionProbeBakeSpec {
    /// Creates a bake spec at `position` (`near = 0.05`, `far = 100.0`, `face_size = 128`,
    /// `probe_size = 128`, `mip_levels = 5`).
    #[must_use]
    pub fn new(position: Vec3) -> Self {
        Self {
            position,
            near: 0.05,
            far: 100.0,
            face_size: 128,
            probe_size: 128,
            mip_levels: 5,
            exclude_ids: Vec::new(),
        }
    }

    /// Sets the cube-face near and far clip planes (`0.0 < near < far`).
    #[must_use]
    pub fn with_clip(mut self, near: f32, far: f32) -> Self {
        self.near = near;
        self.far = far;
        self
    }

    /// Sets the temporary cube-face render resolution (`16..=512`).
    #[must_use]
    pub fn with_face_size(mut self, face_size: u32) -> Self {
        self.face_size = face_size;
        self
    }

    /// Sets the output octahedral mip-0 resolution (`16..=256`, power of 2).
    #[must_use]
    pub fn with_probe_size(mut self, probe_size: u32) -> Self {
        self.probe_size = probe_size;
        self
    }

    /// Sets the output GGX roughness mip level count (`1..=6`, smallest mip `>= 4`).
    #[must_use]
    pub fn with_mip_levels(mut self, mip_levels: u32) -> Self {
        self.mip_levels = mip_levels;
        self
    }

    /// Excludes instances whose `Instance::id` appears in `exclude_ids` during probe capture.
    #[must_use]
    pub fn with_exclude_ids(mut self, exclude_ids: impl Into<Vec<u64>>) -> Self {
        self.exclude_ids = exclude_ids.into();
        self
    }

    /// Validates capture geometry, face resolution, exclude list bound, and output probe layout.
    pub fn validate(&self) -> Result<(), Error> {
        if !(MIN_REFLECTION_PROBE_FACE_SIZE..=MAX_REFLECTION_PROBE_FACE_SIZE)
            .contains(&self.face_size)
        {
            return Err(render_err(format!(
                "reflection probe bake face_size={} must be in {MIN_REFLECTION_PROBE_FACE_SIZE}..={MAX_REFLECTION_PROBE_FACE_SIZE}",
                self.face_size
            )));
        }
        if self.exclude_ids.len() > super::MAX_INSTANCES {
            return Err(render_err(format!(
                "reflection probe bake exclude_ids length {} exceeds MAX_INSTANCES ({})",
                self.exclude_ids.len(),
                super::MAX_INSTANCES
            )));
        }
        let _ = mip_chain_byte_len(self.probe_size, self.mip_levels)?;
        let _ = cube_face_cameras(self.position, self.near, self.far)?;
        Ok(())
    }
}
