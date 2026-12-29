//! glTF 2.0 static & skinned mesh extraction, PBR material mapping, and bounded
//! PNG texture decoding (`#[cfg(feature = "render")]`).

use std::collections::{BTreeMap, BTreeSet};
use std::io::Cursor;

use scrim_core::Error;
use scrim_math::bits::canonical_f32;
use scrim_math::dmath::clamp;
use scrim_render_ir::{
    Material, MeshData, SkinInfluenceData, TextureColorSpace, TextureData, Vertex,
    compress_best_four,
};

use crate::accessor::{
    read_indices, read_joints_u16x4, read_vec2_f32, read_vec3_f32, read_weights_f32x4,
};
use crate::container::{decode_data_uri, validate_relative_uri};
use crate::node_dag::disambiguate_name;
use crate::schema::{GltfRoot, MaterialDoc};
use crate::{
    GltfImportConfig, GltfNodeInfo, GltfPrimitiveAsset, GltfSkinAsset,
    MAX_DECOMPRESSED_IMAGE_BYTES, MAX_TEXTURES, MAX_VERTICES, asset_err,
};

const MODE_TRIANGLES: u32 = 4;
const MAX_UV_MAGNITUDE: f32 = 1_048_576.0;
const PNG_SIGNATURE: [u8; 8] = [137, 80, 78, 71, 13, 10, 26, 10];

#[inline]
fn c0(x: f32) -> f32 {
    canonical_f32(x)
}

/// Decodes raw PNG bytes into tightly-packed RGBA8 pixels with strict dimension and
/// decompression-bomb byte bounds. Rejects non-PNG formats (JPEG/WebP/KTX2) cleanly.
fn decode_png_rgba8(
    bytes: &[u8],
    max_dim: u32,
    max_decompressed_bytes: usize,
) -> Result<(u32, u32, Vec<u8>), Error> {
    if bytes.len() < PNG_SIGNATURE.len() || bytes[..8] != PNG_SIGNATURE {
        return Err(asset_err(
            "unsupported image payload (only `image/png` with valid PNG signature is supported)",
        ));
    }
    let limits = png::Limits {
        bytes: max_decompressed_bytes,
    };
    let mut decoder = png::Decoder::new_with_limits(Cursor::new(bytes), limits);
    decoder.set_transformations(
        png::Transformations::EXPAND | png::Transformations::STRIP_16 | png::Transformations::ALPHA,
    );
    let mut reader = decoder
        .read_info()
        .map_err(|e| asset_err(format!("PNG decode header failed: {e}")))?;
    let header = reader.info();
    let width = header.width;
    let height = header.height;
    if width == 0 || height == 0 || width > max_dim || height > max_dim {
        return Err(asset_err(format!(
            "PNG dimensions {width}x{height} must be in 1..={max_dim}"
        )));
    }
    let rgba_bytes = (width as usize)
        .checked_mul(height as usize)
        .and_then(|n| n.checked_mul(4))
        .ok_or_else(|| asset_err("PNG RGBA8 byte count overflow"))?;
    if rgba_bytes > max_decompressed_bytes {
        return Err(asset_err(format!(
            "PNG RGBA8 byte count {rgba_bytes} exceeds MAX_DECOMPRESSED_IMAGE_BYTES={max_decompressed_bytes}"
        )));
    }

    let out_size = reader
        .output_buffer_size()
        .ok_or_else(|| asset_err("PNG output buffer size overflow"))?;
    if out_size > max_decompressed_bytes {
        return Err(asset_err(format!(
            "PNG output buffer size {out_size} exceeds limit {max_decompressed_bytes}"
        )));
    }
    let mut buf = vec![0u8; out_size];
    let info = reader
        .next_frame(&mut buf)
        .map_err(|e| asset_err(format!("PNG decode frame failed: {e}")))?;
    if info.width != width || info.height != height {
        return Err(asset_err(format!(
            "PNG frame dimensions {}x{} do not match header {width}x{height}",
            info.width, info.height
        )));
    }
    if info.bit_depth != png::BitDepth::Eight {
        return Err(asset_err(format!(
            "unexpected decoded PNG bit depth {:?}",
            info.bit_depth
        )));
    }
    let raw = &buf[..info.buffer_size()];
    let pixel_count = (width as usize) * (height as usize);
    let rgba = match info.color_type {
        png::ColorType::Rgba => {
            if raw.len() != pixel_count * 4 {
                return Err(asset_err("truncated RGBA PNG frame buffer"));
            }
            raw.to_vec()
        }
        png::ColorType::Rgb => {
            if raw.len() != pixel_count * 3 {
                return Err(asset_err("truncated RGB PNG frame buffer"));
            }
            let mut out = Vec::with_capacity(pixel_count * 4);
            for px in raw.as_chunks::<3>().0 {
                out.extend_from_slice(&[px[0], px[1], px[2], 255]);
            }
            out
        }
        png::ColorType::Grayscale => {
            if raw.len() != pixel_count {
                return Err(asset_err("truncated grayscale PNG frame buffer"));
            }
            let mut out = Vec::with_capacity(pixel_count * 4);
            for &g in raw {
                out.extend_from_slice(&[g, g, g, 255]);
            }
            out
        }
        png::ColorType::GrayscaleAlpha => {
            if raw.len() != pixel_count * 2 {
                return Err(asset_err("truncated grayscale-alpha PNG frame buffer"));
            }
            let mut out = Vec::with_capacity(pixel_count * 4);
            for px in raw.as_chunks::<2>().0 {
                out.extend_from_slice(&[px[0], px[0], px[0], px[1]]);
            }
            out
        }
        other => {
            return Err(asset_err(format!(
                "unsupported decoded PNG color type {other:?}"
            )));
        }
    };
    Ok((width, height, rgba))
}

struct DecodedImage {
    width: u32,
    height: u32,
    rgba: Vec<u8>,
}

fn decode_all_images(
    doc: &GltfRoot,
    buffers: &[Vec<u8>],
    external: &BTreeMap<String, Vec<u8>>,
    config: &GltfImportConfig,
    remaining_asset_bytes: u64,
) -> Result<Vec<DecodedImage>, Error> {
    let mut out = Vec::with_capacity(doc.images.len());
    let mut total_decoded_bytes = 0usize;
    let mut total_uri_image_bytes = 0u64;

    for (ii, img) in doc.images.iter().enumerate() {
        if let Some(ref mime) = img.mime_type
            && mime != "image/png"
        {
            return Err(asset_err(format!(
                "glTF image[{ii}] mimeType `{mime}` is unsupported (only `image/png` is supported)"
            )));
        }

        let raw_bytes: Vec<u8> = match (img.buffer_view, img.uri.as_deref()) {
            (Some(bv_idx), None) => {
                let bv = doc.buffer_views.get(bv_idx).ok_or_else(|| {
                    asset_err(format!(
                        "glTF image[{ii}] bufferView {bv_idx} out of bounds"
                    ))
                })?;
                let buf = buffers.get(bv.buffer).ok_or_else(|| {
                    asset_err(format!(
                        "glTF image[{ii}] bufferView[{bv_idx}] buffer {} out of bounds",
                        bv.buffer
                    ))
                })?;
                let end = bv
                    .byte_offset
                    .checked_add(bv.byte_length)
                    .ok_or_else(|| asset_err("image bufferView range overflow"))?;
                if end > buf.len() {
                    return Err(asset_err(format!(
                        "glTF image[{ii}] bufferView[{bv_idx}] exceeds buffer length"
                    )));
                }
                buf[bv.byte_offset..end].to_vec()
            }
            (None, Some(uri)) if uri.starts_with("data:") => {
                let remaining =
                    remaining_asset_bytes.saturating_sub(total_uri_image_bytes) as usize;
                let (meta, bytes) = decode_data_uri(uri, remaining)?;
                total_uri_image_bytes = total_uri_image_bytes
                    .checked_add(bytes.len() as u64)
                    .ok_or_else(|| asset_err("image data: URI byte total overflow"))?;
                if total_uri_image_bytes > remaining_asset_bytes {
                    return Err(asset_err(format!(
                        "total glTF asset bytes (JSON + buffers + image URIs) exceeds max_bytes={}",
                        config.max_bytes
                    )));
                }
                if !meta.is_empty() && meta != "image/png" {
                    return Err(asset_err(format!(
                        "glTF image[{ii}] data URI media type `{meta}` is unsupported (only `image/png` is supported)"
                    )));
                }
                bytes
            }
            (None, Some(uri)) => {
                validate_relative_uri(uri)?;
                let ext = external.get(uri).ok_or_else(|| {
                    asset_err(format!(
                        "glTF image[{ii}] references missing external URI `{uri}`"
                    ))
                })?;
                total_uri_image_bytes = total_uri_image_bytes
                    .checked_add(ext.len() as u64)
                    .ok_or_else(|| asset_err("external image byte total overflow"))?;
                if total_uri_image_bytes > remaining_asset_bytes {
                    return Err(asset_err(format!(
                        "total glTF asset bytes (JSON + buffers + external images) exceeds max_bytes={}",
                        config.max_bytes
                    )));
                }
                ext.clone()
            }
            (Some(_), Some(_)) => {
                return Err(asset_err(format!(
                    "glTF image[{ii}] must not specify both bufferView and uri"
                )));
            }
            (None, None) => {
                return Err(asset_err(format!(
                    "glTF image[{ii}] must specify either bufferView or uri"
                )));
            }
        };

        let remaining_decompressed =
            MAX_DECOMPRESSED_IMAGE_BYTES.saturating_sub(total_decoded_bytes);
        if remaining_decompressed == 0 {
            return Err(asset_err(format!(
                "total decoded texture bytes exceeds MAX_DECOMPRESSED_IMAGE_BYTES={MAX_DECOMPRESSED_IMAGE_BYTES}"
            )));
        }
        let (width, height, rgba) =
            decode_png_rgba8(&raw_bytes, config.max_image_dim, remaining_decompressed)?;
        total_decoded_bytes = total_decoded_bytes
            .checked_add(rgba.len())
            .ok_or_else(|| asset_err("decoded texture memory overflow"))?;
        if total_decoded_bytes > MAX_DECOMPRESSED_IMAGE_BYTES {
            return Err(asset_err(format!(
                "total decoded texture bytes ({total_decoded_bytes}) exceeds MAX_DECOMPRESSED_IMAGE_BYTES={MAX_DECOMPRESSED_IMAGE_BYTES}"
            )));
        }
        out.push(DecodedImage {
            width,
            height,
            rgba,
        });
    }
    Ok(out)
}

#[derive(Clone, Copy)]
struct TextureSlotRequest {
    tex_idx: usize,
    tex_coord: usize,
    color_space: TextureColorSpace,
    strip_alpha_opaque: bool,
}

/// Resolves a glTF texture index to a deterministic `TextureData` key in `textures`,
/// deduplicating by `(image_index, color_space, opaque_strip_alpha)` so the same image
/// used across different channels or alpha modes never collides.
fn bind_texture_slot(
    doc: &GltfRoot,
    decoded_images: &[DecodedImage],
    textures_out: &mut BTreeMap<u64, TextureData>,
    total_bound_bytes: &mut usize,
    req: TextureSlotRequest,
    config: &GltfImportConfig,
) -> Result<u64, Error> {
    if req.tex_coord != 0 && !config.allow_nonzero_texcoord {
        return Err(asset_err(format!(
            "glTF texture[{}] uses texCoord={} (only TEXCOORD_0 is supported unless allow_nonzero_texcoord=true)",
            req.tex_idx, req.tex_coord
        )));
    }
    let tex = doc.textures.get(req.tex_idx).ok_or_else(|| {
        asset_err(format!(
            "glTF texture index {} out of bounds for {} textures",
            req.tex_idx,
            doc.textures.len()
        ))
    })?;
    let img_idx = tex.source.ok_or_else(|| {
        asset_err(format!(
            "glTF texture[{}] is missing `source` image index",
            req.tex_idx
        ))
    })?;
    let img = decoded_images.get(img_idx).ok_or_else(|| {
        asset_err(format!(
            "glTF texture[{}] source image {img_idx} out of bounds for {} images",
            req.tex_idx,
            decoded_images.len()
        ))
    })?;

    let variant: u64 = match (req.color_space, req.strip_alpha_opaque) {
        (TextureColorSpace::Srgb, false) => 0,
        (TextureColorSpace::Srgb, true) => 1,
        (TextureColorSpace::Linear, false) => 2,
        (TextureColorSpace::Linear, true) => 3,
    };
    let key = 1u64 + (img_idx as u64) * 4 + variant;
    if !textures_out.contains_key(&key) {
        if textures_out.len() >= MAX_TEXTURES {
            return Err(asset_err(format!(
                "bound texture variant count exceeds MAX_TEXTURES={MAX_TEXTURES}"
            )));
        }
        let next_bound = total_bound_bytes
            .checked_add(img.rgba.len())
            .ok_or_else(|| asset_err("bound texture memory overflow"))?;
        if next_bound > MAX_DECOMPRESSED_IMAGE_BYTES {
            return Err(asset_err(format!(
                "bound texture variant bytes ({next_bound}) exceeds MAX_DECOMPRESSED_IMAGE_BYTES={MAX_DECOMPRESSED_IMAGE_BYTES}"
            )));
        }
        let rgba = if req.strip_alpha_opaque {
            let mut stripped = img.rgba.clone();
            for px in stripped.as_chunks_mut::<4>().0 {
                px[3] = 255;
            }
            stripped
        } else {
            img.rgba.clone()
        };
        let td = match req.color_space {
            TextureColorSpace::Srgb => TextureData::from_rgba_srgb(img.width, img.height, rgba),
            TextureColorSpace::Linear => TextureData::from_rgba_linear(img.width, img.height, rgba),
        }
        .map_err(|e| {
            asset_err(format!(
                "TextureData build failed for image[{img_idx}]: {e}"
            ))
        })?;
        *total_bound_bytes = next_bound;
        textures_out.insert(key, td);
    }
    Ok(key)
}

/// Converts a glTF 2.0 PBR material to `scrim_render::Material`.
///
/// Finite `baseColorFactor`, `metallicFactor`, `roughnessFactor`, and `emissiveFactor`
/// scalars are clamped to Scrim's valid `Material` ranges (roughness floor `0.04`), while
/// `alphaCutoff` (`[0, 1]`) and `normalTexture.scale` (`[0, 4]`) fail loudly with `E-ASSET`
/// when out of range.
fn convert_material(
    doc: &GltfRoot,
    mat_doc: &MaterialDoc,
    mat_idx: usize,
    decoded_images: &[DecodedImage],
    textures_out: &mut BTreeMap<u64, TextureData>,
    total_bound_bytes: &mut usize,
    config: &GltfImportConfig,
) -> Result<Material, Error> {
    let pbr = mat_doc.pbr_metallic_roughness.as_ref();
    let base = pbr.and_then(|p| p.base_color_factor).unwrap_or([1.0; 4]);
    let metallic = pbr.and_then(|p| p.metallic_factor).unwrap_or(1.0);
    let roughness = pbr.and_then(|p| p.roughness_factor).unwrap_or(1.0);
    let emissive = mat_doc.emissive_factor.unwrap_or([0.0; 3]);

    for &v in base
        .iter()
        .chain(emissive.iter())
        .chain([&metallic, &roughness])
    {
        if !v.is_finite() {
            return Err(asset_err(format!(
                "glTF material[{mat_idx}] contains non-finite PBR scalar"
            )));
        }
    }

    let alpha_mode = mat_doc.alpha_mode.as_deref().unwrap_or("OPAQUE");
    let (alpha, alpha_cutoff, strip_alpha_opaque) = match alpha_mode {
        "OPAQUE" => (1.0_f32, None, true),
        "MASK" => {
            let cutoff = mat_doc.alpha_cutoff.unwrap_or(0.5);
            if !cutoff.is_finite() || !(0.0..=1.0).contains(&cutoff) {
                return Err(asset_err(format!(
                    "glTF material[{mat_idx}] alphaCutoff={cutoff} must be finite in [0.0, 1.0]"
                )));
            }
            (clamp(base[3], 0.0, 1.0), Some(c0(cutoff)), false)
        }
        "BLEND" => (clamp(base[3], 0.0, 1.0), None, false),
        other => {
            return Err(asset_err(format!(
                "glTF material[{mat_idx}] unsupported alphaMode `{other}` (expected OPAQUE, MASK, or BLEND)"
            )));
        }
    };

    let mut mat = Material::matte(
        c0(clamp(base[0], 0.0, 1.0)),
        c0(clamp(base[1], 0.0, 1.0)),
        c0(clamp(base[2], 0.0, 1.0)),
        c0(clamp(roughness, 0.04, 1.0)),
    );
    mat.albedo[3] = c0(alpha);
    mat.metallic = c0(clamp(metallic, 0.0, 1.0));
    mat.emissive = [
        c0(clamp(emissive[0], 0.0, 100.0)),
        c0(clamp(emissive[1], 0.0, 100.0)),
        c0(clamp(emissive[2], 0.0, 100.0)),
    ];
    if let Some(cutoff) = alpha_cutoff {
        mat = mat.with_alpha_cutoff(cutoff);
    }

    if let Some(bc_tex) = pbr.and_then(|p| p.base_color_texture.as_ref()) {
        let key = bind_texture_slot(
            doc,
            decoded_images,
            textures_out,
            total_bound_bytes,
            TextureSlotRequest {
                tex_idx: bc_tex.index,
                tex_coord: bc_tex.tex_coord,
                color_space: TextureColorSpace::Srgb,
                strip_alpha_opaque,
            },
            config,
        )?;
        mat = mat.with_base_color_texture(key, [1.0, 1.0], [0.0, 0.0]);
    }
    if let Some(mr_tex) = pbr.and_then(|p| p.metallic_roughness_texture.as_ref()) {
        let key = bind_texture_slot(
            doc,
            decoded_images,
            textures_out,
            total_bound_bytes,
            TextureSlotRequest {
                tex_idx: mr_tex.index,
                tex_coord: mr_tex.tex_coord,
                color_space: TextureColorSpace::Linear,
                strip_alpha_opaque: false,
            },
            config,
        )?;
        mat = mat.with_metallic_roughness_texture(key);
    }
    if let Some(ref norm_tex) = mat_doc.normal_texture {
        let scale = norm_tex.scale.unwrap_or(1.0);
        if !scale.is_finite() || !(0.0..=4.0).contains(&scale) {
            return Err(asset_err(format!(
                "glTF material[{mat_idx}] normalTexture.scale={scale} must be finite in [0.0, 4.0]"
            )));
        }
        let key = bind_texture_slot(
            doc,
            decoded_images,
            textures_out,
            total_bound_bytes,
            TextureSlotRequest {
                tex_idx: norm_tex.index,
                tex_coord: norm_tex.tex_coord,
                color_space: TextureColorSpace::Linear,
                strip_alpha_opaque: false,
            },
            config,
        )?;
        mat = mat.with_normal_texture(key, c0(scale));
    }
    if let Some(ref em_tex) = mat_doc.emissive_texture {
        let key = bind_texture_slot(
            doc,
            decoded_images,
            textures_out,
            total_bound_bytes,
            TextureSlotRequest {
                tex_idx: em_tex.index,
                tex_coord: em_tex.tex_coord,
                color_space: TextureColorSpace::Srgb,
                strip_alpha_opaque: false,
            },
            config,
        )?;
        mat = mat.with_emissive_texture(key, mat.emissive);
    }

    Ok(mat)
}

/// Deterministically computes area-weighted smooth vertex normals in `f64` from CCW
/// triangle winding, falling back to `[0.0, 1.0, 0.0]` for degenerate/unreferenced vertices.
fn compute_smooth_normals(positions: &[[f32; 3]], indices: &[u32]) -> Vec<[f32; 3]> {
    let mut accum = vec![[0.0_f64; 3]; positions.len()];
    for tri in indices.as_chunks::<3>().0 {
        let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        let p0 = positions[i0];
        let p1 = positions[i1];
        let p2 = positions[i2];
        let e1 = [
            (p1[0] - p0[0]) as f64,
            (p1[1] - p0[1]) as f64,
            (p1[2] - p0[2]) as f64,
        ];
        let e2 = [
            (p2[0] - p0[0]) as f64,
            (p2[1] - p0[1]) as f64,
            (p2[2] - p0[2]) as f64,
        ];
        let cx = [
            e1[1] * e2[2] - e1[2] * e2[1],
            e1[2] * e2[0] - e1[0] * e2[2],
            e1[0] * e2[1] - e1[1] * e2[0],
        ];
        for idx in [i0, i1, i2] {
            accum[idx][0] += cx[0];
            accum[idx][1] += cx[1];
            accum[idx][2] += cx[2];
        }
    }
    accum
        .into_iter()
        .map(|n| {
            let l2 = (n[0] * n[0] + n[1] * n[1]) + n[2] * n[2];
            if l2 > 1.0e-24 && l2.is_finite() {
                let inv = 1.0 / l2.sqrt();
                [
                    c0((n[0] * inv) as f32),
                    c0((n[1] * inv) as f32),
                    c0((n[2] * inv) as f32),
                ]
            } else {
                [0.0, 1.0, 0.0]
            }
        })
        .collect()
}

pub(crate) type GeometryImportOutput = (
    Vec<Material>,
    BTreeMap<u64, TextureData>,
    Vec<GltfPrimitiveAsset>,
);

/// Extracts all materials, decoded PNG textures, and validated static/skinned primitives.
pub(crate) fn build_geometry_and_materials(
    doc: &GltfRoot,
    buffers: &[Vec<u8>],
    external: &BTreeMap<String, Vec<u8>>,
    nodes: &[GltfNodeInfo],
    skins: &[GltfSkinAsset],
    config: &GltfImportConfig,
    remaining_asset_bytes: u64,
) -> Result<GeometryImportOutput, Error> {
    let decoded_images = decode_all_images(doc, buffers, external, config, remaining_asset_bytes)?;
    let mut textures_out = BTreeMap::new();
    let mut total_bound_bytes = 0usize;
    let mut materials_out = Vec::with_capacity(doc.materials.len());
    for (mi, mat_doc) in doc.materials.iter().enumerate() {
        materials_out.push(convert_material(
            doc,
            mat_doc,
            mi,
            &decoded_images,
            &mut textures_out,
            &mut total_bound_bytes,
            config,
        )?);
    }
    // Free raw decoded PNG staging buffers immediately before mesh & skin allocations.
    drop(decoded_images);

    // Map each mesh_index to the skin attached by referencing nodes (deterministic ascending scan).
    let mut mesh_skin: BTreeMap<usize, usize> = BTreeMap::new();
    for node in nodes {
        if let (Some(m), Some(s)) = (node.mesh, node.skin) {
            if let Some(&prev) = mesh_skin.get(&m)
                && prev != s
            {
                return Err(asset_err(format!(
                    "glTF mesh[{m}] is bound to multiple distinct skins ({prev} and {s})"
                )));
            }
            mesh_skin.insert(m, s);
        }
    }

    let mut used_prim_names = BTreeSet::new();
    let mut primitives_out = Vec::new();
    for (mi, mesh_doc) in doc.meshes.iter().enumerate() {
        let mesh_base_name = mesh_doc
            .name
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .unwrap_or_else(|| format!("mesh_{mi}"));

        for (pi, prim) in mesh_doc.primitives.iter().enumerate() {
            let mode = prim.mode.unwrap_or(MODE_TRIANGLES);
            if mode != MODE_TRIANGLES {
                return Err(asset_err(format!(
                    "glTF mesh[{mi}].primitives[{pi}] mode {mode} is unsupported (only TRIANGLES=4 is supported)"
                )));
            }
            let pos_acc = *prim.attributes.get("POSITION").ok_or_else(|| {
                asset_err(format!(
                    "glTF mesh[{mi}].primitives[{pi}] is missing required POSITION attribute"
                ))
            })?;
            let positions = read_vec3_f32(doc, buffers, pos_acc, MAX_VERTICES, true)?;
            let v_count = positions.len();

            let indices = match prim.indices {
                Some(idx_acc) => {
                    let idxs = read_indices(doc, buffers, idx_acc, v_count)?;
                    if !idxs.len().is_multiple_of(3) {
                        return Err(asset_err(format!(
                            "glTF mesh[{mi}].primitives[{pi}] index count {} is not a multiple of 3",
                            idxs.len()
                        )));
                    }
                    idxs
                }
                None => {
                    if !v_count.is_multiple_of(3) {
                        return Err(asset_err(format!(
                            "glTF mesh[{mi}].primitives[{pi}] non-indexed vertex count {v_count} is not a multiple of 3"
                        )));
                    }
                    (0..v_count as u32).collect()
                }
            };

            let normals = match prim.attributes.get("NORMAL") {
                Some(&n_acc) => {
                    let raw = read_vec3_f32(doc, buffers, n_acc, MAX_VERTICES, true)?;
                    if raw.len() != v_count {
                        return Err(asset_err(format!(
                            "glTF mesh[{mi}].primitives[{pi}] NORMAL count {} != POSITION count {v_count}",
                            raw.len()
                        )));
                    }
                    let mut out = Vec::with_capacity(v_count);
                    for (vi, n) in raw.into_iter().enumerate() {
                        let l2 = (n[0] as f64) * (n[0] as f64)
                            + (n[1] as f64) * (n[1] as f64)
                            + (n[2] as f64) * (n[2] as f64);
                        if !l2.is_finite() || l2 <= 1.0e-12 {
                            return Err(asset_err(format!(
                                "glTF mesh[{mi}].primitives[{pi}] NORMAL[{vi}] is degenerate/zero-length"
                            )));
                        }
                        let inv = 1.0 / l2.sqrt();
                        out.push([
                            c0((n[0] as f64 * inv) as f32),
                            c0((n[1] as f64 * inv) as f32),
                            c0((n[2] as f64 * inv) as f32),
                        ]);
                    }
                    out
                }
                None => compute_smooth_normals(&positions, &indices),
            };

            let uvs = match prim.attributes.get("TEXCOORD_0") {
                Some(&uv_acc) => {
                    let raw = read_vec2_f32(doc, buffers, uv_acc, MAX_VERTICES, true)?;
                    if raw.len() != v_count {
                        return Err(asset_err(format!(
                            "glTF mesh[{mi}].primitives[{pi}] TEXCOORD_0 count {} != POSITION count {v_count}",
                            raw.len()
                        )));
                    }
                    for (vi, uv) in raw.iter().enumerate() {
                        if uv[0].abs() > MAX_UV_MAGNITUDE || uv[1].abs() > MAX_UV_MAGNITUDE {
                            return Err(asset_err(format!(
                                "glTF mesh[{mi}].primitives[{pi}] TEXCOORD_0[{vi}] = {uv:?} exceeds MAX_UV_MAGNITUDE={MAX_UV_MAGNITUDE}"
                            )));
                        }
                    }
                    raw
                }
                None => vec![[0.0, 0.0]; v_count],
            };

            let mut vertices = Vec::with_capacity(v_count);
            for i in 0..v_count {
                vertices.push(Vertex::new(positions[i], normals[i], uvs[i]));
            }
            let mesh_data = MeshData { vertices, indices };
            mesh_data
                .validate(&format!("glTF mesh[{mi}].primitives[{pi}]"))
                .map_err(|e| {
                    asset_err(format!(
                        "glTF mesh[{mi}].primitives[{pi}] MeshData validation failed: {e}"
                    ))
                })?;

            let material = match prim.material {
                Some(mat_idx) => *materials_out.get(mat_idx).ok_or_else(|| {
                    asset_err(format!(
                        "glTF mesh[{mi}].primitives[{pi}] material {mat_idx} out of bounds for {} materials",
                        materials_out.len()
                    ))
                })?,
                None => Material::default(),
            };

            // Optional skinning attributes (JOINTS_0/WEIGHTS_0 + optional JOINTS_1/WEIGHTS_1).
            let has_j0 = prim.attributes.get("JOINTS_0").copied();
            let has_w0 = prim.attributes.get("WEIGHTS_0").copied();
            let has_j1 = prim.attributes.get("JOINTS_1").copied();
            let has_w1 = prim.attributes.get("WEIGHTS_1").copied();

            let (skin_index, skin_influences, raw_joints_remapped) = match (has_j0, has_w0) {
                (Some(j0_acc), Some(w0_acc)) => {
                    let s_idx = *mesh_skin.get(&mi).ok_or_else(|| {
                        asset_err(format!(
                            "glTF mesh[{mi}].primitives[{pi}] has JOINTS_0/WEIGHTS_0 but no referencing node binds a skin"
                        ))
                    })?;
                    let skin = &skins[s_idx];
                    let j0 = read_joints_u16x4(doc, buffers, j0_acc)?;
                    let w0 = read_weights_f32x4(doc, buffers, w0_acc)?;
                    if j0.len() != v_count || w0.len() != v_count {
                        return Err(asset_err(format!(
                            "glTF mesh[{mi}].primitives[{pi}] JOINTS_0/WEIGHTS_0 length mismatch"
                        )));
                    }

                    let second_set = match (has_j1, has_w1) {
                        (Some(j1_acc), Some(w1_acc)) => {
                            let j1 = read_joints_u16x4(doc, buffers, j1_acc)?;
                            let w1 = read_weights_f32x4(doc, buffers, w1_acc)?;
                            if j1.len() != v_count || w1.len() != v_count {
                                return Err(asset_err(format!(
                                    "glTF mesh[{mi}].primitives[{pi}] JOINTS_1/WEIGHTS_1 length mismatch"
                                )));
                            }
                            Some((j1, w1))
                        }
                        (None, None) => None,
                        _ => {
                            return Err(asset_err(format!(
                                "glTF mesh[{mi}].primitives[{pi}] must provide JOINTS_1 and WEIGHTS_1 together"
                            )));
                        }
                    };

                    let palette_len = skin.joint_nodes.len();
                    let raw_joint_count = skin.gltf_joint_to_bone.len();
                    let mut influences = Vec::with_capacity(v_count);
                    let mut pairs = Vec::with_capacity(8);

                    for vi in 0..v_count {
                        pairs.clear();
                        for lane in 0..4 {
                            let rj = j0[vi][lane] as usize;
                            let rw = w0[vi][lane];
                            if rw < 0.0 || !rw.is_finite() {
                                return Err(asset_err(format!(
                                    "glTF mesh[{mi}].primitives[{pi}] WEIGHTS_0[{vi}][{lane}]={rw} must be finite and >= 0"
                                )));
                            }
                            if rj >= raw_joint_count {
                                return Err(asset_err(format!(
                                    "glTF mesh[{mi}].primitives[{pi}] JOINTS_0[{vi}][{lane}]={rj} out of bounds for skin[{s_idx}] ({raw_joint_count} joints)"
                                )));
                            }
                            let mapped_bone = skin.gltf_joint_to_bone[rj];
                            pairs.push((mapped_bone, rw));
                        }
                        if let Some((ref j1, ref w1)) = second_set {
                            for lane in 0..4 {
                                let rj = j1[vi][lane] as usize;
                                let rw = w1[vi][lane];
                                if rw < 0.0 || !rw.is_finite() {
                                    return Err(asset_err(format!(
                                        "glTF mesh[{mi}].primitives[{pi}] WEIGHTS_1[{vi}][{lane}]={rw} must be finite and >= 0"
                                    )));
                                }
                                if rj >= raw_joint_count {
                                    return Err(asset_err(format!(
                                        "glTF mesh[{mi}].primitives[{pi}] JOINTS_1[{vi}][{lane}]={rj} out of bounds for skin[{s_idx}] ({raw_joint_count} joints)"
                                    )));
                                }
                                let mapped_bone = skin.gltf_joint_to_bone[rj];
                                pairs.push((mapped_bone, rw));
                            }
                        }
                        let inf = compress_best_four(&pairs, None, palette_len).map_err(|e| {
                            asset_err(format!(
                                "glTF mesh[{mi}].primitives[{pi}] skin compression failed at vertex {vi}: {e}"
                            ))
                        })?;
                        influences.push(inf);
                    }

                    let inf_data = SkinInfluenceData::new(influences).map_err(|e| {
                        asset_err(format!(
                            "glTF mesh[{mi}].primitives[{pi}] SkinInfluenceData validation failed: {e}"
                        ))
                    })?;
                    (Some(s_idx), Some(inf_data), true)
                }
                (None, None) => {
                    if has_j1.is_some() || has_w1.is_some() {
                        return Err(asset_err(format!(
                            "glTF mesh[{mi}].primitives[{pi}] specifies JOINTS_1/WEIGHTS_1 without JOINTS_0/WEIGHTS_0"
                        )));
                    }
                    if let Some(&s_idx) = mesh_skin.get(&mi) {
                        return Err(asset_err(format!(
                            "glTF mesh[{mi}].primitives[{pi}] is bound to skin[{s_idx}] but lacks required JOINTS_0/WEIGHTS_0 attributes"
                        )));
                    }
                    (None, None, false)
                }
                _ => {
                    return Err(asset_err(format!(
                        "glTF mesh[{mi}].primitives[{pi}] must provide JOINTS_0 and WEIGHTS_0 together"
                    )));
                }
            };

            let raw_prim_name = if mesh_doc.primitives.len() == 1 {
                mesh_base_name.clone()
            } else {
                format!("{mesh_base_name}_prim_{pi}")
            };
            let name = disambiguate_name(
                Some(&raw_prim_name),
                "prim",
                primitives_out.len(),
                &mut used_prim_names,
            );

            primitives_out.push(GltfPrimitiveAsset {
                mesh_index: mi,
                primitive_index: pi,
                name,
                mesh: mesh_data,
                material_index: prim.material,
                material,
                skin_index,
                skin_influences,
                raw_joints_remapped,
            });
        }
    }

    Ok((materials_out, textures_out, primitives_out))
}
