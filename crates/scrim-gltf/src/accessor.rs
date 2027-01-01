//! Checked glTF 2.0 §3.6.2 & §3.11 accessor decoding (scalar, vector, matrix,
//! skin joints/weights, and triangle indices).

use scrim_core::Error;
use scrim_math::bits::canonical_f32;
use scrim_math::dmath::max_f64;

use crate::schema::{AccessorDoc, GltfRoot};
use crate::{MAX_INDICES, MAX_VERTICES, asset_err};

pub(crate) const COMP_I8: u32 = 5120;
pub(crate) const COMP_U8: u32 = 5121;
pub(crate) const COMP_I16: u32 = 5122;
pub(crate) const COMP_U16: u32 = 5123;
pub(crate) const COMP_U32: u32 = 5125;
pub(crate) const COMP_F32: u32 = 5126;

#[derive(Clone, Copy)]
struct AccessorLayout<'a> {
    data: &'a [u8],
    count: usize,
    stride: usize,
    component_type: u32,
    normalized: bool,
    comp_size: usize,
}

fn component_size(component_type: u32) -> Result<usize, Error> {
    match component_type {
        COMP_I8 | COMP_U8 => Ok(1),
        COMP_I16 | COMP_U16 => Ok(2),
        COMP_U32 | COMP_F32 => Ok(4),
        other => Err(asset_err(format!(
            "unsupported glTF accessor componentType {other}"
        ))),
    }
}

fn type_components(accessor_type: &str) -> Result<usize, Error> {
    match accessor_type {
        "SCALAR" => Ok(1),
        "VEC2" => Ok(2),
        "VEC3" => Ok(3),
        "VEC4" => Ok(4),
        "MAT4" => Ok(16),
        other => Err(asset_err(format!(
            "unsupported glTF accessor type `{other}`"
        ))),
    }
}

fn resolve_accessor<'a>(
    doc: &GltfRoot,
    buffers: &'a [Vec<u8>],
    accessor_idx: usize,
    expected_type: &str,
    max_count: usize,
    require_4byte_stride: bool,
) -> Result<AccessorLayout<'a>, Error> {
    let acc: &AccessorDoc = doc.accessors.get(accessor_idx).ok_or_else(|| {
        asset_err(format!(
            "accessor index {accessor_idx} out of bounds for {} accessors",
            doc.accessors.len()
        ))
    })?;
    if acc.sparse.is_some() {
        return Err(asset_err(format!(
            "accessor[{accessor_idx}] uses sparse overrides which are not supported"
        )));
    }
    if acc.accessor_type != expected_type {
        return Err(asset_err(format!(
            "accessor[{accessor_idx}] has type `{}` (expected `{expected_type}`)",
            acc.accessor_type
        )));
    }
    if acc.count == 0 || acc.count > max_count {
        return Err(asset_err(format!(
            "accessor[{accessor_idx}] count {} must be in 1..={max_count}",
            acc.count
        )));
    }
    let bv_idx = acc.buffer_view.ok_or_else(|| {
        asset_err(format!(
            "accessor[{accessor_idx}] is missing required bufferView"
        ))
    })?;
    let bv = doc.buffer_views.get(bv_idx).ok_or_else(|| {
        asset_err(format!(
            "accessor[{accessor_idx}] bufferView {bv_idx} out of bounds for {} bufferViews",
            doc.buffer_views.len()
        ))
    })?;
    let buf = buffers.get(bv.buffer).ok_or_else(|| {
        asset_err(format!(
            "bufferView[{bv_idx}] buffer {} out of bounds for {} buffers",
            bv.buffer,
            buffers.len()
        ))
    })?;
    let bv_end = bv
        .byte_offset
        .checked_add(bv.byte_length)
        .ok_or_else(|| asset_err(format!("bufferView[{bv_idx}] offset+length overflow")))?;
    if bv_end > buf.len() {
        return Err(asset_err(format!(
            "bufferView[{bv_idx}] range {}..{bv_end} exceeds buffer[{}] length {}",
            bv.byte_offset,
            bv.buffer,
            buf.len()
        )));
    }

    let components = type_components(expected_type)?;
    let comp_size = component_size(acc.component_type)?;
    let elem_bytes = components
        .checked_mul(comp_size)
        .ok_or_else(|| asset_err("accessor element byte size overflow"))?;

    let stride = match bv.byte_stride {
        Some(s) => {
            if s < elem_bytes || s > 255 {
                return Err(asset_err(format!(
                    "bufferView[{bv_idx}] byteStride {s} must be in {elem_bytes}..=255"
                )));
            }
            if !s.is_multiple_of(comp_size) {
                return Err(asset_err(format!(
                    "bufferView[{bv_idx}] byteStride {s} is not aligned to component size {comp_size}"
                )));
            }
            if require_4byte_stride && !s.is_multiple_of(4) {
                return Err(asset_err(format!(
                    "bufferView[{bv_idx}] vertex byteStride {s} must be a multiple of 4"
                )));
            }
            s
        }
        None => elem_bytes,
    };

    let start = bv
        .byte_offset
        .checked_add(acc.byte_offset)
        .ok_or_else(|| asset_err(format!("accessor[{accessor_idx}] byte offset overflow")))?;
    if !start.is_multiple_of(comp_size) {
        return Err(asset_err(format!(
            "accessor[{accessor_idx}] offset {start} is not aligned to component size {comp_size}"
        )));
    }
    let span = (acc.count - 1)
        .checked_mul(stride)
        .and_then(|s| s.checked_add(elem_bytes))
        .ok_or_else(|| asset_err(format!("accessor[{accessor_idx}] byte span overflow")))?;
    let acc_end_in_bv = acc
        .byte_offset
        .checked_add(span)
        .ok_or_else(|| asset_err(format!("accessor[{accessor_idx}] end offset overflow")))?;
    if acc_end_in_bv > bv.byte_length {
        return Err(asset_err(format!(
            "accessor[{accessor_idx}] span {}..{acc_end_in_bv} exceeds bufferView[{bv_idx}] byteLength {}",
            acc.byte_offset, bv.byte_length
        )));
    }

    Ok(AccessorLayout {
        data: &buf[start..start + span],
        count: acc.count,
        stride,
        component_type: acc.component_type,
        normalized: acc.normalized,
        comp_size,
    })
}

#[inline]
fn read_component_f32(
    layout: AccessorLayout<'_>,
    elem_offset: usize,
    comp_idx: usize,
) -> Result<f32, Error> {
    let off = elem_offset + comp_idx * layout.comp_size;
    let b = layout.data;
    let val = match (layout.component_type, layout.normalized) {
        (COMP_F32, false) => f32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]]),
        (COMP_F32, true) => {
            return Err(asset_err("FLOAT accessor must not set normalized=true"));
        }
        (COMP_I8, true) => max_f64((b[off] as i8) as f64 / 127.0, -1.0) as f32,
        (COMP_I8, false) => (b[off] as i8) as f32,
        (COMP_U8, true) => (b[off] as f64 / 255.0) as f32,
        (COMP_U8, false) => b[off] as f32,
        (COMP_I16, true) => {
            let v = i16::from_le_bytes([b[off], b[off + 1]]);
            max_f64(v as f64 / 32767.0, -1.0) as f32
        }
        (COMP_I16, false) => i16::from_le_bytes([b[off], b[off + 1]]) as f32,
        (COMP_U16, true) => {
            let v = u16::from_le_bytes([b[off], b[off + 1]]);
            (v as f64 / 65535.0) as f32
        }
        (COMP_U16, false) => u16::from_le_bytes([b[off], b[off + 1]]) as f32,
        (COMP_U32, true) => {
            let v = u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]]);
            (v as f64 / 4_294_967_295.0) as f32
        }
        (COMP_U32, false) => {
            u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]]) as f32
        }
        (other, _) => {
            return Err(asset_err(format!("unsupported componentType {other}")));
        }
    };
    if !val.is_finite() {
        return Err(asset_err(
            "glTF accessor contains non-finite floating-point value",
        ));
    }
    Ok(canonical_f32(val))
}

#[allow(dead_code)]
fn resolve_scalar_f32<'a>(
    doc: &GltfRoot,
    buffers: &'a [Vec<u8>],
    accessor_idx: usize,
    max_count: usize,
) -> Result<AccessorLayout<'a>, Error> {
    let layout = resolve_accessor(doc, buffers, accessor_idx, "SCALAR", max_count, false)?;
    if layout.component_type != COMP_F32 || layout.normalized {
        return Err(asset_err(format!(
            "SCALAR float accessor[{accessor_idx}] must have non-normalized componentType FLOAT (5126)"
        )));
    }
    Ok(layout)
}

#[allow(dead_code)]
pub(crate) fn validate_scalar_f32_layout(
    doc: &GltfRoot,
    buffers: &[Vec<u8>],
    accessor_idx: usize,
    max_count: usize,
) -> Result<usize, Error> {
    resolve_scalar_f32(doc, buffers, accessor_idx, max_count).map(|l| l.count)
}

#[allow(dead_code)]
pub(crate) fn read_scalars_f32(
    doc: &GltfRoot,
    buffers: &[Vec<u8>],
    accessor_idx: usize,
    max_count: usize,
) -> Result<Vec<f32>, Error> {
    let layout = resolve_scalar_f32(doc, buffers, accessor_idx, max_count)?;
    let mut out = Vec::with_capacity(layout.count);
    for i in 0..layout.count {
        out.push(read_component_f32(layout, i * layout.stride, 0)?);
    }
    Ok(out)
}

#[allow(dead_code)]
pub(crate) fn read_vec2_f32(
    doc: &GltfRoot,
    buffers: &[Vec<u8>],
    accessor_idx: usize,
    max_count: usize,
    vertex_attr: bool,
) -> Result<Vec<[f32; 2]>, Error> {
    let layout = resolve_accessor(doc, buffers, accessor_idx, "VEC2", max_count, vertex_attr)?;
    match (layout.component_type, layout.normalized) {
        (COMP_F32, false) | (COMP_U8, true) | (COMP_U16, true) => {}
        (ct, norm) => {
            return Err(asset_err(format!(
                "VEC2 accessor[{accessor_idx}] unsupported (componentType={ct}, normalized={norm}); expected FLOAT or normalized U8/U16"
            )));
        }
    }
    let mut out = Vec::with_capacity(layout.count);
    for i in 0..layout.count {
        let base = i * layout.stride;
        out.push([
            read_component_f32(layout, base, 0)?,
            read_component_f32(layout, base, 1)?,
        ]);
    }
    Ok(out)
}

#[allow(dead_code)]
fn resolve_vec3_f32<'a>(
    doc: &GltfRoot,
    buffers: &'a [Vec<u8>],
    accessor_idx: usize,
    max_count: usize,
    vertex_attr: bool,
) -> Result<AccessorLayout<'a>, Error> {
    let layout = resolve_accessor(doc, buffers, accessor_idx, "VEC3", max_count, vertex_attr)?;
    if layout.component_type != COMP_F32 || layout.normalized {
        return Err(asset_err(format!(
            "VEC3 accessor[{accessor_idx}] must have non-normalized componentType FLOAT (5126)"
        )));
    }
    Ok(layout)
}

#[allow(dead_code)]
pub(crate) fn validate_vec3_f32_layout(
    doc: &GltfRoot,
    buffers: &[Vec<u8>],
    accessor_idx: usize,
    max_count: usize,
    vertex_attr: bool,
) -> Result<usize, Error> {
    resolve_vec3_f32(doc, buffers, accessor_idx, max_count, vertex_attr).map(|l| l.count)
}

#[allow(dead_code)]
pub(crate) fn read_vec3_f32(
    doc: &GltfRoot,
    buffers: &[Vec<u8>],
    accessor_idx: usize,
    max_count: usize,
    vertex_attr: bool,
) -> Result<Vec<[f32; 3]>, Error> {
    let layout = resolve_vec3_f32(doc, buffers, accessor_idx, max_count, vertex_attr)?;
    let mut out = Vec::with_capacity(layout.count);
    for i in 0..layout.count {
        let base = i * layout.stride;
        out.push([
            read_component_f32(layout, base, 0)?,
            read_component_f32(layout, base, 1)?,
            read_component_f32(layout, base, 2)?,
        ]);
    }
    Ok(out)
}

#[allow(dead_code)]
fn resolve_vec4_f32<'a>(
    doc: &GltfRoot,
    buffers: &'a [Vec<u8>],
    accessor_idx: usize,
    max_count: usize,
    vertex_attr: bool,
) -> Result<AccessorLayout<'a>, Error> {
    let layout = resolve_accessor(doc, buffers, accessor_idx, "VEC4", max_count, vertex_attr)?;
    match (layout.component_type, layout.normalized) {
        (COMP_F32, false)
        | (COMP_I8, true)
        | (COMP_U8, true)
        | (COMP_I16, true)
        | (COMP_U16, true) => {}
        (ct, norm) => {
            return Err(asset_err(format!(
                "VEC4 accessor[{accessor_idx}] unsupported (componentType={ct}, normalized={norm}); expected FLOAT or normalized I8/U8/I16/U16"
            )));
        }
    }
    Ok(layout)
}

#[allow(dead_code)]
pub(crate) fn validate_vec4_f32_layout(
    doc: &GltfRoot,
    buffers: &[Vec<u8>],
    accessor_idx: usize,
    max_count: usize,
    vertex_attr: bool,
) -> Result<usize, Error> {
    resolve_vec4_f32(doc, buffers, accessor_idx, max_count, vertex_attr).map(|l| l.count)
}

#[allow(dead_code)]
pub(crate) fn read_vec4_f32(
    doc: &GltfRoot,
    buffers: &[Vec<u8>],
    accessor_idx: usize,
    max_count: usize,
    vertex_attr: bool,
) -> Result<Vec<[f32; 4]>, Error> {
    let layout = resolve_vec4_f32(doc, buffers, accessor_idx, max_count, vertex_attr)?;
    let mut out = Vec::with_capacity(layout.count);
    for i in 0..layout.count {
        let base = i * layout.stride;
        out.push([
            read_component_f32(layout, base, 0)?,
            read_component_f32(layout, base, 1)?,
            read_component_f32(layout, base, 2)?,
            read_component_f32(layout, base, 3)?,
        ]);
    }
    Ok(out)
}

pub(crate) fn read_mat4_f32(
    doc: &GltfRoot,
    buffers: &[Vec<u8>],
    accessor_idx: usize,
    max_count: usize,
) -> Result<Vec<[f32; 16]>, Error> {
    let layout = resolve_accessor(doc, buffers, accessor_idx, "MAT4", max_count, false)?;
    if layout.component_type != COMP_F32 {
        return Err(asset_err(format!(
            "MAT4 accessor[{accessor_idx}] must have componentType FLOAT (5126)"
        )));
    }
    let mut out = Vec::with_capacity(layout.count);
    for i in 0..layout.count {
        let base = i * layout.stride;
        let mut m = [0.0_f32; 16];
        for (c, dst) in m.iter_mut().enumerate() {
            *dst = read_component_f32(layout, base, c)?;
        }
        out.push(m);
    }
    Ok(out)
}

#[allow(dead_code)]
pub(crate) fn read_indices(
    doc: &GltfRoot,
    buffers: &[Vec<u8>],
    accessor_idx: usize,
    vertex_count: usize,
) -> Result<Vec<u32>, Error> {
    let layout = resolve_accessor(doc, buffers, accessor_idx, "SCALAR", MAX_INDICES, false)?;
    if layout.normalized {
        return Err(asset_err(format!(
            "index accessor[{accessor_idx}] must not set normalized=true"
        )));
    }
    if layout.stride != layout.comp_size {
        return Err(asset_err(format!(
            "index accessor[{accessor_idx}] must be tightly packed (stride {} != {})",
            layout.stride, layout.comp_size
        )));
    }
    let mut out = Vec::with_capacity(layout.count);
    let b = layout.data;
    for i in 0..layout.count {
        let off = i * layout.stride;
        let (idx, restart_sentinel) = match layout.component_type {
            COMP_U8 => (b[off] as u32, u8::MAX as u32),
            COMP_U16 => (
                u16::from_le_bytes([b[off], b[off + 1]]) as u32,
                u16::MAX as u32,
            ),
            COMP_U32 => (
                u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]]),
                u32::MAX,
            ),
            other => {
                return Err(asset_err(format!(
                    "index accessor[{accessor_idx}] unsupported componentType {other} (expected U8/U16/U32)"
                )));
            }
        };
        if idx == restart_sentinel {
            return Err(asset_err(format!(
                "index accessor[{accessor_idx}][{i}] = {idx} uses reserved primitive-restart value"
            )));
        }
        if (idx as usize) >= vertex_count {
            return Err(asset_err(format!(
                "index accessor[{accessor_idx}][{i}] = {idx} out of bounds for {vertex_count} vertices"
            )));
        }
        out.push(idx);
    }
    Ok(out)
}

#[allow(dead_code)]
pub(crate) fn read_joints_u16x4(
    doc: &GltfRoot,
    buffers: &[Vec<u8>],
    accessor_idx: usize,
) -> Result<Vec<[u16; 4]>, Error> {
    let layout = resolve_accessor(doc, buffers, accessor_idx, "VEC4", MAX_VERTICES, true)?;
    if layout.normalized {
        return Err(asset_err(format!(
            "JOINTS accessor[{accessor_idx}] must not set normalized=true"
        )));
    }
    let mut out = Vec::with_capacity(layout.count);
    let b = layout.data;
    for i in 0..layout.count {
        let base = i * layout.stride;
        let joints = match layout.component_type {
            COMP_U8 => [
                b[base] as u16,
                b[base + 1] as u16,
                b[base + 2] as u16,
                b[base + 3] as u16,
            ],
            COMP_U16 => [
                u16::from_le_bytes([b[base], b[base + 1]]),
                u16::from_le_bytes([b[base + 2], b[base + 3]]),
                u16::from_le_bytes([b[base + 4], b[base + 5]]),
                u16::from_le_bytes([b[base + 6], b[base + 7]]),
            ],
            other => {
                return Err(asset_err(format!(
                    "JOINTS accessor[{accessor_idx}] unsupported componentType {other} (expected U8 or U16)"
                )));
            }
        };
        out.push(joints);
    }
    Ok(out)
}

#[allow(dead_code)]
pub(crate) fn read_weights_f32x4(
    doc: &GltfRoot,
    buffers: &[Vec<u8>],
    accessor_idx: usize,
) -> Result<Vec<[f32; 4]>, Error> {
    let layout = resolve_accessor(doc, buffers, accessor_idx, "VEC4", MAX_VERTICES, true)?;
    match (layout.component_type, layout.normalized) {
        (COMP_F32, false) | (COMP_U8, true) | (COMP_U16, true) => {}
        (ct, norm) => {
            return Err(asset_err(format!(
                "WEIGHTS accessor[{accessor_idx}] unsupported (componentType={ct}, normalized={norm}); expected FLOAT or normalized U8/U16"
            )));
        }
    }
    let mut out = Vec::with_capacity(layout.count);
    for i in 0..layout.count {
        let base = i * layout.stride;
        out.push([
            read_component_f32(layout, base, 0)?,
            read_component_f32(layout, base, 1)?,
            read_component_f32(layout, base, 2)?,
            read_component_f32(layout, base, 3)?,
        ]);
    }
    Ok(out)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct TangentRunKey {
    buffer: usize,
    component_type: u32,
    stride: usize,
    phase: usize,
}

type ElementRun = (usize, usize);

/// Cached validated quantized `TANGENT` regions across a single glTF asset:
/// - `validated_runs` stores sorted, disjoint/non-adjacent validated element-index runs
///   `[k_start, k_end)` per `(buffer_idx, component_type, stride, abs_start % stride)` so
///   duplicate or staggered/overlapping accessors skip already-validated ranges in O(log R).
/// - `validated_slots` tracks every 4-byte-aligned element slot already decoded per
///   `(buffer_idx, component_type)` so overlapping accessors with different strides decode
///   each buffer slot at most once.
#[derive(Default)]
pub(crate) struct ValidatedTangentCache {
    validated_runs: std::collections::BTreeMap<TangentRunKey, Vec<ElementRun>>,
    validated_slots: std::collections::BTreeMap<(usize, u32), Vec<u64>>,
}

impl ValidatedTangentCache {
    /// Merges `[start, end)` into a sorted list of disjoint, non-adjacent half-open runs.
    fn merge_run(runs: &mut Vec<ElementRun>, start: usize, end: usize) {
        if start >= end {
            return;
        }
        let first = runs.partition_point(|&(_, r_end)| r_end < start);
        let mut merged_start = start;
        let mut merged_end = end;
        let mut last = first;
        while last < runs.len() && runs[last].0 <= merged_end {
            if runs[last].0 < merged_start {
                merged_start = runs[last].0;
            }
            if runs[last].1 > merged_end {
                merged_end = runs[last].1;
            }
            last += 1;
        }
        runs.splice(first..last, std::iter::once((merged_start, merged_end)));
    }
}

/// Validates structural buffer layout of a core `POSITION` accessor (`VEC3`, unnormalized
/// `FLOAT (5126)`, non-sparse, in-bounds `bufferView`, 4-byte-aligned stride) without
/// allocating a vertex vector, so feature-disabled builds (`--no-default-features`) enforce
/// the same structural `POSITION` contract as `render` builds.
pub(crate) fn validate_position_accessor_layout(
    doc: &GltfRoot,
    buffers: &[Vec<u8>],
    accessor_idx: usize,
) -> Result<usize, Error> {
    let layout = resolve_accessor(doc, buffers, accessor_idx, "VEC3", MAX_VERTICES, true)?;
    if layout.component_type != COMP_F32 || layout.normalized {
        return Err(asset_err(format!(
            "POSITION accessor[{accessor_idx}] must have non-normalized componentType FLOAT (5126)"
        )));
    }
    Ok(layout.count)
}

/// Validates a `KHR_mesh_quantization` `TANGENT` accessor (`VEC4`, `normalized = true`,
/// `BYTE (5120)` or `SHORT (5122)`):
/// - Enforces glTF 2.0 `KHR_mesh_quantization` 4-byte alignment on `bufferView.byteOffset`,
///   `accessor.byteOffset`, and `bufferView.byteStride`.
/// - Skips previously validated contiguous element runs in O(log R) and decodes each
///   remaining 4-byte-aligned buffer slot at most once per `(buffer, component_type)` using
///   glTF 2.0 §3.11 signed-normalized decoding, checking finite non-zero XYZ (`len^2 > 1e-12`)
///   plus exact normalized handedness `w` (`(|w| - 1.0).abs() <= 1e-5`, matching
///   `{-128, -127, 127}` for `BYTE` and `{-32768, -32767, 32767}` for `SHORT`).
///
/// Returns the validated vertex count on success.
pub(crate) fn validate_quantized_tangent_accessor(
    doc: &GltfRoot,
    buffers: &[Vec<u8>],
    accessor_idx: usize,
    prim_label: &str,
    cache: &mut ValidatedTangentCache,
) -> Result<usize, Error> {
    let layout = resolve_accessor(doc, buffers, accessor_idx, "VEC4", MAX_VERTICES, true)?;
    match (layout.component_type, layout.normalized) {
        (COMP_I8, true) | (COMP_I16, true) => {}
        (ct, norm) => {
            return Err(asset_err(format!(
                "{prim_label} quantized TANGENT accessor[{accessor_idx}] unsupported (componentType={ct}, normalized={norm}); expected normalized BYTE (5120) or SHORT (5122)"
            )));
        }
    }

    // Per glTF 2.0 `KHR_mesh_quantization` §"Accessor Alignment", every vertex attribute
    // element must be aligned to 4-byte boundaries: both `bufferView.byteOffset` and
    // `accessor.byteOffset` (in addition to `byteStride`, checked in `resolve_accessor`)
    // must be multiples of 4.
    let acc = &doc.accessors[accessor_idx];
    let bv_idx = acc.buffer_view.ok_or_else(|| {
        asset_err(format!(
            "{prim_label} quantized TANGENT accessor[{accessor_idx}] is missing required bufferView"
        ))
    })?;
    let bv = &doc.buffer_views[bv_idx];
    if !bv.byte_offset.is_multiple_of(4) {
        return Err(asset_err(format!(
            "{prim_label} quantized TANGENT accessor[{accessor_idx}] bufferView[{bv_idx}] byteOffset {} is not 4-byte aligned (required by KHR_mesh_quantization)",
            bv.byte_offset
        )));
    }
    if !acc.byte_offset.is_multiple_of(4) {
        return Err(asset_err(format!(
            "{prim_label} quantized TANGENT accessor[{accessor_idx}] byteOffset {} is not 4-byte aligned (required by KHR_mesh_quantization)",
            acc.byte_offset
        )));
    }

    let abs_start = bv.byte_offset + acc.byte_offset;
    let phase = abs_start % layout.stride;
    let k_start = abs_start / layout.stride;
    let k_end = k_start + layout.count;
    let run_key = TangentRunKey {
        buffer: bv.buffer,
        component_type: layout.component_type,
        stride: layout.stride,
        phase,
    };

    // Collect only the uncovered sub-ranges within `[k_start, k_end)`.
    let mut uncovered: Vec<(usize, usize)> = Vec::new();
    let mut cursor = k_start;
    if let Some(runs) = cache.validated_runs.get(&run_key) {
        let mut idx = runs.partition_point(|&(_, r_end)| r_end <= cursor);
        while idx < runs.len() && cursor < k_end {
            let (r_start, r_end) = runs[idx];
            if r_start >= k_end {
                break;
            }
            if cursor < r_start {
                uncovered.push((cursor, r_start));
            }
            if r_end > cursor {
                cursor = r_end;
            }
            idx += 1;
        }
    }
    if cursor < k_end {
        uncovered.push((cursor, k_end));
    }

    if !uncovered.is_empty() {
        let total_slots = buffers[bv.buffer].len() / 4;
        let word_count = total_slots.div_ceil(64);
        let slot_bits = cache
            .validated_slots
            .entry((bv.buffer, layout.component_type))
            .or_insert_with(|| vec![0u64; word_count]);

        for (seg_start, seg_end) in uncovered {
            for k in seg_start..seg_end {
                let vi = k - k_start;
                let base = vi * layout.stride;
                let slot = (abs_start + base) / 4;
                let word_idx = slot >> 6;
                let bit_mask = 1u64 << (slot & 63);
                if (slot_bits[word_idx] & bit_mask) != 0 {
                    continue;
                }
                let x = read_component_f32(layout, base, 0)? as f64;
                let y = read_component_f32(layout, base, 1)? as f64;
                let z = read_component_f32(layout, base, 2)? as f64;
                let w = read_component_f32(layout, base, 3)? as f64;
                let len_sq = (x * x + y * y) + z * z;
                if !len_sq.is_finite() || len_sq <= 1.0e-12 {
                    return Err(asset_err(format!(
                        "{prim_label} quantized TANGENT[{vi}] has degenerate/zero-length XYZ vector"
                    )));
                }
                if !w.is_finite() || (w.abs() - 1.0).abs() > 1.0e-5 {
                    return Err(asset_err(format!(
                        "{prim_label} quantized TANGENT[{vi}] has invalid handedness w={w} (expected +1.0 or -1.0)"
                    )));
                }
                slot_bits[word_idx] |= bit_mask;
            }
        }

        let runs = cache.validated_runs.entry(run_key).or_default();
        ValidatedTangentCache::merge_run(runs, k_start, k_end);
    }

    Ok(layout.count)
}
