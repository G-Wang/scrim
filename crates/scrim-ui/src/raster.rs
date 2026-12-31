//! Deterministic, zero-allocation software RGBA8 rasterizer for [`UiDisplayList`]
//! and pure-Rust PNG encoder/decoder/atomic file writer (`png = "0.18"`).

use scrim_core::Error;
use scrim_math::dmath;
#[cfg(not(target_arch = "wasm32"))]
use std::fs::{File, OpenOptions};
use std::io::Cursor;
#[cfg(not(target_arch = "wasm32"))]
use std::io::Write;
use std::path::Path;

use crate::display::{QuadKind, UiDisplayList, UiQuad};
use crate::font::{BUILTIN_FONT_HASH, BUILTIN_FONT_REVISION, GlyphAtlas};
use crate::font5x7::{ASCII_FIRST, GLYPH_H, GLYPH_W, glyph_5x7, glyph_pixel};
use crate::tree::{UiAssets, UiRect};
use crate::ui_err;

/// Maximum raster width or height (pixels).
pub const MAX_RASTER_DIM: u32 = 4096;
/// Maximum PNG decode output memory (`64 MiB`).
pub const MAX_PNG_DECODE_BYTES: usize = 64 * 1024 * 1024;
/// Maximum PNG input file length (`32 MiB`).
pub const MAX_PNG_INPUT_BYTES: usize = 32 * 1024 * 1024;

/// Counters returned by [`rasterize_rgba8`] and [`rasterize_rgba8_with_font`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct UiRasterStats {
    pub batches_drawn: u32,
    pub quads_drawn: u32,
    pub pixels_shaded: u64,
}

/// Owned RGBA8 image buffer with pure-Rust PNG encode/decode and atomic disk write.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UiImage {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

impl UiImage {
    /// Allocates a new RGBA8 image filled with `clear`.
    pub fn new_filled(width: u32, height: u32, clear: [u8; 4]) -> Result<Self, Error> {
        let len = checked_rgba_len(width, height)?;
        let mut rgba = vec![0u8; len];
        for px in rgba.as_chunks_mut::<4>().0 {
            *px = clear;
        }
        Ok(Self {
            width,
            height,
            rgba,
        })
    }

    /// Rasterizes `dl` (built with the default 5×7 font) into a fresh [`UiImage`].
    pub fn from_display_list(
        dl: &UiDisplayList,
        width: u32,
        height: u32,
        clear: [u8; 4],
        assets: &UiAssets,
    ) -> Result<Self, Error> {
        Self::from_display_list_with_font(dl, width, height, clear, assets, None)
    }

    /// Rasterizes `dl` into a fresh [`UiImage`] using `glyph_atlas` (`None` for the built-in 5×7
    /// font, or `Some(&atlas)` matching `dl.font_revision` / `dl.font_hash`).
    pub fn from_display_list_with_font(
        dl: &UiDisplayList,
        width: u32,
        height: u32,
        clear: [u8; 4],
        assets: &UiAssets,
        glyph_atlas: Option<&GlyphAtlas>,
    ) -> Result<Self, Error> {
        let mut img = Self::new_filled(width, height, clear)?;
        rasterize_rgba8_with_font(dl, width, height, clear, assets, glyph_atlas, &mut img.rgba)?;
        Ok(img)
    }

    /// Encodes `self` as a deterministic non-interlaced RGBA8 PNG byte vector.
    pub fn encode_png(&self) -> Result<Vec<u8>, Error> {
        encode_png(self.width, self.height, &self.rgba)
    }

    /// Decodes a PNG byte slice into an RGBA8 [`UiImage`] with strict DoS limits.
    pub fn decode_png(bytes: &[u8]) -> Result<Self, Error> {
        decode_png(bytes)
    }

    /// Atomically writes `self` as PNG to `path` (rejecting symlinks and directory targets).
    /// On `wasm32`, returns an `E-UI` error.
    pub fn write_png(&self, path: &Path) -> Result<(), Error> {
        write_png(path, self.width, self.height, &self.rgba)
    }
}

fn checked_rgba_len(width: u32, height: u32) -> Result<usize, Error> {
    if width == 0 || height == 0 || width > MAX_RASTER_DIM || height > MAX_RASTER_DIM {
        return Err(ui_err(format!(
            "raster dimensions {width}x{height} out of range 1..={MAX_RASTER_DIM}"
        )));
    }
    (width as usize)
        .checked_mul(height as usize)
        .and_then(|px| px.checked_mul(4))
        .ok_or_else(|| ui_err("raster buffer size overflow"))
}

/// Straight-alpha `src_over` pixel blend in exact deterministic integer arithmetic.
#[inline]
pub fn src_over_rgba8(dst: [u8; 4], src: [u8; 4]) -> [u8; 4] {
    let sa = src[3] as u32;
    if sa == 0 {
        return dst;
    }
    if sa == 255 {
        return src;
    }
    let da = dst[3] as u32;
    let inv_sa = 255 - sa;
    let out_a = sa + ((da * inv_sa + 127) / 255);
    if out_a == 0 {
        return [0, 0, 0, 0];
    }
    let blend = |sc: u8, dc: u8| -> u8 {
        let num = (sc as u32) * sa * 255 + (dc as u32) * da * inv_sa;
        let denom = out_a * 255;
        ((num + denom / 2) / denom).min(255) as u8
    };
    [
        blend(src[0], dst[0]),
        blend(src[1], dst[1]),
        blend(src[2], dst[2]),
        out_a.min(255) as u8,
    ]
}

/// Rasterizes `dl` (built with the default 5×7 font) into caller-supplied `out_rgba`
/// (`width * height * 4` bytes) with **zero heap allocations**.
///
/// Fails loudly with `E-UI` if `dl` was painted with an authored [`GlyphAtlas`]
/// (`dl.font_revision != 0 || dl.font_hash != 0`); call [`rasterize_rgba8_with_font`]
/// or `UiEngine::rasterize_rgba8` in that case.
pub fn rasterize_rgba8(
    dl: &UiDisplayList,
    width: u32,
    height: u32,
    clear: [u8; 4],
    assets: &UiAssets,
    out_rgba: &mut [u8],
) -> Result<UiRasterStats, Error> {
    rasterize_rgba8_with_font(dl, width, height, clear, assets, None, out_rgba)
}

/// Rasterizes `dl` into caller-supplied `out_rgba` (`width * height * 4` bytes)
/// using `glyph_atlas` (`None` for the built-in 5×7 font, or `Some(&atlas)` matching
/// `dl.font_revision` and `dl.font_hash`) with **zero heap allocations**.
pub fn rasterize_rgba8_with_font(
    dl: &UiDisplayList,
    width: u32,
    height: u32,
    clear: [u8; 4],
    assets: &UiAssets,
    glyph_atlas: Option<&GlyphAtlas>,
    out_rgba: &mut [u8],
) -> Result<UiRasterStats, Error> {
    match glyph_atlas {
        None => {
            if dl.font_revision != BUILTIN_FONT_REVISION || dl.font_hash != BUILTIN_FONT_HASH {
                return Err(ui_err(format!(
                    "UiDisplayList requires authored GlyphAtlas (revision={}, hash={:016x}); call rasterize_rgba8_with_font(..., engine.glyph_atlas(), ...)",
                    dl.font_revision, dl.font_hash
                )));
            }
        }
        Some(atlas) => {
            if dl.font_revision != atlas.revision() || dl.font_hash != atlas.content_hash() {
                return Err(ui_err(format!(
                    "GlyphAtlas mismatch: display list expects (revision={}, hash={:016x}), got (revision={}, hash={:016x})",
                    dl.font_revision,
                    dl.font_hash,
                    atlas.revision(),
                    atlas.content_hash()
                )));
            }
        }
    }

    let expected = checked_rgba_len(width, height)?;
    if out_rgba.len() != expected {
        return Err(ui_err(format!(
            "out_rgba length {} != expected {expected} ({width}x{height}x4)",
            out_rgba.len()
        )));
    }

    for px in out_rgba.as_chunks_mut::<4>().0 {
        *px = clear;
    }

    let mut stats = UiRasterStats::default();
    let w_i = width as i32;
    let h_i = height as i32;

    for batch in &dl.batches {
        let q_start = batch.quad_start as usize;
        let q_end = q_start.saturating_add(batch.quad_count as usize);
        if q_end > dl.quads.len() {
            return Err(ui_err("UiBatch quad range out of bounds"));
        }
        let sc = clip_rect_i32(batch.scissor, w_i, h_i);
        if sc.2 <= sc.0 || sc.3 <= sc.1 {
            continue;
        }
        stats.batches_drawn = stats.batches_drawn.saturating_add(1);

        for quad in &dl.quads[q_start..q_end] {
            let shaded = draw_quad(
                batch.texture,
                quad,
                sc,
                width,
                assets,
                glyph_atlas,
                out_rgba,
            );
            stats.quads_drawn = stats.quads_drawn.saturating_add(1);
            stats.pixels_shaded = stats.pixels_shaded.saturating_add(shaded);
        }
    }

    Ok(stats)
}

#[inline]
fn clip_rect_i32(r: UiRect, w: i32, h: i32) -> (i32, i32, i32, i32) {
    let x0 = (r.x.floor() as i32).clamp(0, w);
    let y0 = (r.y.floor() as i32).clamp(0, h);
    let x1 = (r.right().ceil() as i32).clamp(0, w);
    let y1 = (r.bottom().ceil() as i32).clamp(0, h);
    (x0, y0, x1, y1)
}

#[inline]
fn write_pixel(out: &mut [u8], width: u32, x: i32, y: i32, src: [u8; 4]) {
    let off = ((y as usize) * (width as usize) + (x as usize)) * 4;
    let dst = [out[off], out[off + 1], out[off + 2], out[off + 3]];
    let blended = src_over_rgba8(dst, src);
    out[off..off + 4].copy_from_slice(&blended);
}

fn draw_quad(
    batch_texture: crate::display::TextureRef,
    q: &UiQuad,
    scissor: (i32, i32, i32, i32),
    width: u32,
    assets: &UiAssets,
    glyph_atlas: Option<&GlyphAtlas>,
    out: &mut [u8],
) -> u64 {
    if !q.rect.x.is_finite()
        || !q.rect.y.is_finite()
        || !q.rect.w.is_finite()
        || !q.rect.h.is_finite()
        || q.rect.is_empty()
    {
        return 0;
    }
    let qx0 = (q.rect.x.floor() as i32).max(scissor.0);
    let qy0 = (q.rect.y.floor() as i32).max(scissor.1);
    let qx1 = (q.rect.right().ceil() as i32).min(scissor.2);
    let qy1 = (q.rect.bottom().ceil() as i32).min(scissor.3);
    if qx1 <= qx0 || qy1 <= qy0 {
        return 0;
    }

    let mut shaded = 0u64;
    match q.kind {
        QuadKind::Rect => {
            let half_w = q.rect.w * 0.5;
            let half_h = q.rect.h * 0.5;
            let cx = q.rect.x + half_w;
            let cy = q.rect.y + half_h;
            let r = dmath::clamp(q.corner_radius, 0.0, dmath::min(half_w, half_h));
            let bw = dmath::max(0.0, q.border_width);

            for py in qy0..qy1 {
                let fy = (py as f32) + 0.5;
                let dy = (fy - cy).abs() - (half_h - r);
                for px in qx0..qx1 {
                    let fx = (px as f32) + 0.5;
                    let dx = (fx - cx).abs() - (half_w - r);
                    let dist = dmath::hypot(dmath::max(dx, 0.0), dmath::max(dy, 0.0))
                        + dmath::min(dmath::max(dx, dy), 0.0)
                        - r;
                    if dist <= 0.0 {
                        let col = if bw > 0.0 && q.border[3] > 0 && dist >= -bw {
                            q.border
                        } else {
                            q.fill
                        };
                        if col[3] > 0 {
                            write_pixel(out, width, px, py, col);
                            shaded += 1;
                        }
                    }
                }
            }
        }
        QuadKind::Glyph => {
            if batch_texture != crate::display::TextureRef::FontAtlas || q.fill[3] == 0 {
                return 0;
            }
            if let Some(atlas) = glyph_atlas {
                if !q.param0.is_finite()
                    || q.param0 < 0.0
                    || q.param0.fract() != 0.0
                    || q.param0 >= (atlas.glyphs().len() as f32)
                {
                    return 0;
                }
                let slot = q.param0 as usize;
                let Some(entry) = atlas.glyph_by_slot(slot) else {
                    return 0;
                };
                let [rx, ry, rw, rh] = entry.metrics.atlas_rect;
                if rw == 0 || rh == 0 {
                    return 0;
                }
                let aw = atlas.width() as usize;
                let abytes = atlas.bytes();
                let rect_x = f64::from(q.rect.x);
                let rect_y = f64::from(q.rect.y);
                let rect_w = f64::from(q.rect.w);
                let rect_h = f64::from(q.rect.h);
                let max_lx = (rw - 1) as f64;
                let max_ly = (rh - 1) as f64;
                let fill_a = q.fill[3] as u32;

                for py in qy0..qy1 {
                    let uy = (py as f64) + 0.5 - rect_y;
                    if uy < 0.0 || uy >= rect_h {
                        continue;
                    }
                    let ty = dmath::clamp_f64((uy / rect_h) * (rh as f64) - 0.5, 0.0, max_ly);
                    let y0 = ty.floor() as u32;
                    let y1 = (y0 + 1).min(rh - 1);
                    let fy_w = (((ty - (y0 as f64)) * 256.0 + 0.5).floor() as u32).min(256);
                    let wy0 = 256 - fy_w;
                    let wy1 = fy_w;
                    let row0 = ((ry + y0) as usize) * aw;
                    let row1 = ((ry + y1) as usize) * aw;

                    for px in qx0..qx1 {
                        let ux = (px as f64) + 0.5 - rect_x;
                        if ux < 0.0 || ux >= rect_w {
                            continue;
                        }
                        let tx = dmath::clamp_f64((ux / rect_w) * (rw as f64) - 0.5, 0.0, max_lx);
                        let x0 = tx.floor() as u32;
                        let x1 = (x0 + 1).min(rw - 1);
                        let fx_w = (((tx - (x0 as f64)) * 256.0 + 0.5).floor() as u32).min(256);
                        let wx0 = 256 - fx_w;
                        let wx1 = fx_w;

                        let c00 = abytes[row0 + ((rx + x0) as usize)] as u32;
                        let c10 = abytes[row0 + ((rx + x1) as usize)] as u32;
                        let c01 = abytes[row1 + ((rx + x0) as usize)] as u32;
                        let c11 = abytes[row1 + ((rx + x1) as usize)] as u32;

                        let top = c00 * wx0 + c10 * wx1;
                        let bot = c01 * wx0 + c11 * wx1;
                        let cov = (top * wy0 + bot * wy1 + 32_768) >> 16;
                        if cov == 0 {
                            continue;
                        }
                        let eff_a = ((cov * fill_a + 127) / 255) as u8;
                        if eff_a > 0 {
                            write_pixel(
                                out,
                                width,
                                px,
                                py,
                                [q.fill[0], q.fill[1], q.fill[2], eff_a],
                            );
                            shaded += 1;
                        }
                    }
                }
            } else {
                let ch_idx = (q.param0 as u32).min(94);
                let ch = char::from(ASCII_FIRST + (ch_idx as u8));
                let rows = glyph_5x7(ch);
                let inv_w = (GLYPH_W as f32) / dmath::max(q.rect.w, 1e-4);
                let inv_h = (GLYPH_H as f32) / dmath::max(q.rect.h, 1e-4);

                for py in qy0..qy1 {
                    let ly = (((py as f32) + 0.5 - q.rect.y) * inv_h).floor() as i32;
                    if ly < 0 || ly >= (GLYPH_H as i32) {
                        continue;
                    }
                    for px in qx0..qx1 {
                        let lx = (((px as f32) + 0.5 - q.rect.x) * inv_w).floor() as i32;
                        if lx < 0 || lx >= (GLYPH_W as i32) {
                            continue;
                        }
                        if glyph_pixel(rows, lx as u32, ly as u32) {
                            write_pixel(out, width, px, py, q.fill);
                            shaded += 1;
                        }
                    }
                }
            }
        }
        QuadKind::Image | QuadKind::Canvas => {
            let src_opt: Option<(u32, u32, &[u8])> = match (q.kind, batch_texture) {
                (QuadKind::Image, crate::display::TextureRef::Image(asset_id)) => assets
                    .images
                    .get(&asset_id)
                    .map(|b| (b.width, b.height, b.rgba.as_slice())),
                (QuadKind::Canvas, crate::display::TextureRef::Canvas(asset_id)) => assets
                    .canvases
                    .get(&asset_id)
                    .map(|b| (b.width, b.height, b.rgba.as_slice())),
                _ => None,
            };
            let Some((sw, sh, sbytes)) = src_opt else {
                return 0;
            };
            let inv_w = 1.0 / dmath::max(q.rect.w, 1e-4);
            let inv_h = 1.0 / dmath::max(q.rect.h, 1e-4);
            let (u0, v0, u1, v1) = if q.uv[0].is_finite()
                && q.uv[1].is_finite()
                && q.uv[2].is_finite()
                && q.uv[3].is_finite()
                && (q.uv[2] != q.uv[0] || q.uv[3] != q.uv[1])
            {
                (q.uv[0], q.uv[1], q.uv[2], q.uv[3])
            } else {
                (0.0, 0.0, 1.0, 1.0)
            };
            for py in qy0..qy1 {
                let tv = dmath::clamp(((py as f32) + 0.5 - q.rect.y) * inv_h, 0.0, 1.0);
                let v = dmath::clamp(v0 + (v1 - v0) * tv, 0.0, 0.999_999);
                let sy = ((v * (sh as f32)).floor() as u32).min(sh - 1);
                for px in qx0..qx1 {
                    let tu = dmath::clamp(((px as f32) + 0.5 - q.rect.x) * inv_w, 0.0, 1.0);
                    let u = dmath::clamp(u0 + (u1 - u0) * tu, 0.0, 0.999_999);
                    let sx = ((u * (sw as f32)).floor() as u32).min(sw - 1);
                    let off = ((sy as usize) * (sw as usize) + (sx as usize)) * 4;
                    let texel = [
                        ((sbytes[off] as u32 * q.fill[0] as u32 + 127) / 255) as u8,
                        ((sbytes[off + 1] as u32 * q.fill[1] as u32 + 127) / 255) as u8,
                        ((sbytes[off + 2] as u32 * q.fill[2] as u32 + 127) / 255) as u8,
                        ((sbytes[off + 3] as u32 * q.fill[3] as u32 + 127) / 255) as u8,
                    ];
                    if texel[3] > 0 {
                        write_pixel(out, width, px, py, texel);
                        shaded += 1;
                    }
                }
            }
        }
        QuadKind::RadialRing => {
            if q.fill[3] == 0 {
                return 0;
            }
            let cx = q.rect.center_x();
            let cy = q.rect.center_y();
            let outer_r = dmath::min(q.rect.w, q.rect.h) * 0.5;
            let inner_r = dmath::max(0.0, outer_r - dmath::max(1.0, q.param2));
            let sweep = q.param1;
            if !sweep.is_finite() || sweep <= 0.0 {
                return 0;
            }
            // O(1) f64 range reduction for arbitrary finite start angles (zero loops).
            let tau64 = core::f64::consts::TAU;
            let start64 = f64::from(q.param0);
            let start_norm = if start64.is_finite() {
                let r = start64 % tau64;
                if r < 0.0 { r + tau64 } else { r }
            } else {
                0.0
            };

            for py in qy0..qy1 {
                let dy = (py as f32) + 0.5 - cy;
                for px in qx0..qx1 {
                    let dx = (px as f32) + 0.5 - cx;
                    let dist = dmath::hypot(dx, dy);
                    if dist < inner_r || dist > outer_r {
                        continue;
                    }
                    // atan2 returns [-pi, pi] and start_norm is in [0, 2*pi),
                    // so diff lies in (-3*pi, pi]; at most two +tau64 adjustments wrap into [0, 2*pi).
                    let mut diff = f64::from(dmath::atan2(dy, dx)) - start_norm;
                    if diff < 0.0 {
                        diff += tau64;
                    }
                    if diff < 0.0 {
                        diff += tau64;
                    }
                    if diff >= tau64 {
                        diff -= tau64;
                    }
                    if (diff as f32) <= sweep {
                        write_pixel(out, width, px, py, q.fill);
                        shaded += 1;
                    }
                }
            }
        }
    }
    shaded
}

/// Encodes an RGBA8 buffer into deterministic PNG bytes.
pub fn encode_png(width: u32, height: u32, rgba: &[u8]) -> Result<Vec<u8>, Error> {
    let expected = checked_rgba_len(width, height)?;
    if rgba.len() != expected {
        return Err(ui_err(format!(
            "encode_png byte length {} != expected {expected}",
            rgba.len()
        )));
    }
    let mut out = Vec::new();
    {
        let mut encoder = png::Encoder::new(&mut out, width, height);
        encoder.set_color(png::ColorType::Rgba);
        encoder.set_depth(png::BitDepth::Eight);
        encoder.set_compression(png::Compression::Fast);
        let mut writer = encoder
            .write_header()
            .map_err(|e| ui_err(format!("PNG write_header failed: {e}")))?;
        writer
            .write_image_data(rgba)
            .map_err(|e| ui_err(format!("PNG write_image_data failed: {e}")))?;
    }
    Ok(out)
}

/// Decodes a PNG byte slice into an RGBA8 [`UiImage`] with strict DoS bounds.
pub fn decode_png(bytes: &[u8]) -> Result<UiImage, Error> {
    if bytes.is_empty() || bytes.len() > MAX_PNG_INPUT_BYTES {
        return Err(ui_err(format!(
            "PNG input length {} out of range 1..={MAX_PNG_INPUT_BYTES}",
            bytes.len()
        )));
    }
    let mut decoder = png::Decoder::new_with_limits(
        Cursor::new(bytes),
        png::Limits {
            bytes: MAX_PNG_DECODE_BYTES,
        },
    );
    decoder.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
    let mut reader = decoder
        .read_info()
        .map_err(|e| ui_err(format!("PNG decode failed: {e}")))?;
    let info = reader.info();
    let width = info.width;
    let height = info.height;
    let expected_len = checked_rgba_len(width, height)?;
    let out_size = reader
        .output_buffer_size()
        .ok_or_else(|| ui_err("PNG output buffer size overflow"))?;
    if out_size > MAX_PNG_DECODE_BYTES {
        return Err(ui_err(format!(
            "PNG decoded buffer size {out_size} exceeds limit ({MAX_PNG_DECODE_BYTES})"
        )));
    }
    let mut buf = vec![0u8; out_size];
    let frame_info = reader
        .next_frame(&mut buf)
        .map_err(|e| ui_err(format!("PNG next_frame failed: {e}")))?;
    let raw = &buf[..frame_info.buffer_size()];
    let rgba = match frame_info.color_type {
        png::ColorType::Rgba => {
            if raw.len() != expected_len {
                return Err(ui_err(format!(
                    "PNG RGBA decoded length {} != expected {expected_len}",
                    raw.len()
                )));
            }
            raw.to_vec()
        }
        png::ColorType::Rgb => {
            let mut out = Vec::with_capacity(expected_len);
            for px in raw.as_chunks::<3>().0 {
                out.extend_from_slice(&[px[0], px[1], px[2], 255]);
            }
            out
        }
        png::ColorType::Grayscale => {
            let mut out = Vec::with_capacity(expected_len);
            for &g in raw {
                out.extend_from_slice(&[g, g, g, 255]);
            }
            out
        }
        png::ColorType::GrayscaleAlpha => {
            let mut out = Vec::with_capacity(expected_len);
            for px in raw.as_chunks::<2>().0 {
                out.extend_from_slice(&[px[0], px[0], px[0], px[1]]);
            }
            out
        }
        other => {
            return Err(ui_err(format!(
                "unsupported decoded PNG color type {other:?}"
            )));
        }
    };
    if rgba.len() != expected_len {
        return Err(ui_err(format!(
            "PNG decoded length {} != expected {expected_len}",
            rgba.len()
        )));
    }
    Ok(UiImage {
        width,
        height,
        rgba,
    })
}

/// Atomically writes an RGBA8 PNG to `path` via a unique `O_EXCL` temp file + `sync_all` + `rename`,
/// rejecting symlink leaves and directory targets without rejecting OS-level temp symlinks
/// (such as `/var -> /private/var` on macOS). On `wasm32`, returns an `E-UI` error.
pub fn write_png(path: &Path, width: u32, height: u32, rgba: &[u8]) -> Result<(), Error> {
    #[cfg(target_arch = "wasm32")]
    {
        let _ = (path, width, height, rgba);
        Err(ui_err("write_png is unavailable on wasm32"))
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        if path.as_os_str().is_empty() {
            return Err(ui_err("write_png path must not be empty"));
        }
        let raw = path.as_os_str().as_encoded_bytes();
        if raw.ends_with(b"/") || raw.ends_with(b"\\") {
            return Err(ui_err(format!(
                "write_png target `{}` is a directory path",
                path.display()
            )));
        }
        if let Ok(meta) = std::fs::symlink_metadata(path) {
            if meta.file_type().is_symlink() {
                return Err(ui_err(format!(
                    "write_png refuses symlink target `{}`",
                    path.display()
                )));
            }
            if meta.is_dir() {
                return Err(ui_err(format!(
                    "write_png target `{}` is a directory",
                    path.display()
                )));
            }
        }

        let png_bytes = encode_png(width, height, rgba)?;
        let parent = match path.parent() {
            Some(p) if !p.as_os_str().is_empty() => p,
            _ => Path::new("."),
        };
        let file_name = path
            .file_name()
            .and_then(|s| s.to_str())
            .ok_or_else(|| ui_err(format!("invalid PNG filename `{}`", path.display())))?;

        let mut base = scrim_math::hash::Fnv1a64::new();
        base.write_u64(u64::from(std::process::id()));
        base.write_str(&format!("{:?}", std::thread::current().id()));
        base.write_str(file_name);
        let base_hash = base.finish();

        let safe_prefix = if file_name.len() <= 180 {
            file_name
        } else {
            "scrim-ui-png"
        };

        let mut created: Option<(std::path::PathBuf, File)> = None;
        for nonce in 0..128u64 {
            let mut h = scrim_math::hash::Fnv1a64::new();
            h.write_u64(base_hash);
            h.write_u64(nonce);
            let tmp_path = parent.join(format!(".{safe_prefix}.tmp.{:016x}", h.finish()));
            match OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&tmp_path)
            {
                Ok(f) => {
                    created = Some((tmp_path, f));
                    break;
                }
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => {
                    return Err(ui_err(format!(
                        "failed to create temp PNG `{}`: {e}",
                        tmp_path.display()
                    )));
                }
            }
        }
        let (tmp_path, mut file) =
            created.ok_or_else(|| ui_err("failed to allocate unique temp file for write_png"))?;

        let write_res = (|| -> Result<(), Error> {
            file.write_all(&png_bytes)
                .map_err(|e| ui_err(format!("PNG write failed: {e}")))?;
            file.sync_all()
                .map_err(|e| ui_err(format!("PNG sync failed: {e}")))?;
            Ok(())
        })();
        if let Err(e) = write_res {
            let _ = std::fs::remove_file(&tmp_path);
            return Err(e);
        }
        drop(file);

        if let Err(e) = std::fs::rename(&tmp_path, path) {
            let _ = std::fs::remove_file(&tmp_path);
            return Err(ui_err(format!(
                "failed to rename temp PNG into `{}`: {e}",
                path.display()
            )));
        }
        Ok(())
    }
}
