//! Deterministic 8-bit RGBA image buffer, PNG I/O, image metrics, diffs,
//! heatmaps, and labeled contact-sheet composition.
//!
//! Zero external font or C image-codec dependencies: PNG encoding/decoding uses
//! pure-Rust `png`, and contact-sheet captions use a clean-room built-in 5x7
//! ASCII pixel font so outputs are deterministic across platforms.

use crate::ir::render_err;
use scrim_core::Error;
use scrim_math::colour;
use scrim_math::dmath;
use scrim_math::hash::Fnv1a64;
use serde::{Deserialize, Serialize};
use std::fs::{self, OpenOptions};
use std::io::{Cursor, ErrorKind, Read, Write};
use std::path::Path;

/// Maximum supported image dimension in pixels (single frame or contact sheet).
pub const MAX_IMAGE_DIMENSION: u32 = 16_384;
/// Maximum uncompressed RGBA buffer size accepted when decoding PNGs (128 MiB).
pub const MAX_DECODE_BYTES: usize = 128 * 1024 * 1024;
/// Maximum PNG file size read from disk (64 MiB).
pub const MAX_PNG_FILE_BYTES: u64 = 64 * 1024 * 1024;

/// Tightly-packed row-major top-to-bottom 8-bit sRGB RGBA image.
///
/// Dimensions and RGBA buffer length are validated at construction and kept
/// invariant via read-only accessors.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RenderedImage {
    width: u32,
    height: u32,
    rgba: Vec<u8>,
}

/// Numerical luminance, color, blank-frame, and hash summary of a [`RenderedImage`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ImageMetrics {
    pub width: u32,
    pub height: u32,
    /// Mean Rec. 709 luma in `[0.0, 1.0]`.
    pub mean_luma: f64,
    /// Minimum pixel Rec. 709 luma in `[0.0, 1.0]`.
    pub min_luma: f64,
    /// Maximum pixel Rec. 709 luma in `[0.0, 1.0]`.
    pub max_luma: f64,
    /// Standard deviation of pixel Rec. 709 luma in `[0.0, 1.0]`.
    pub luma_std: f64,
    /// Mean normalized `[R, G, B]` channel values in `[0.0, 1.0]`.
    pub channel_means: [f64; 3],
    /// 64-bit FNV-1a hex digest of `(width, height, rgba)`.
    pub pixel_hash: String,
    /// True when the image is effectively flat/uniform (zero visual contrast).
    pub is_blank: bool,
}

/// Largest 8-connected cluster of pixels exceeding the diff tolerance.
///
/// Clean-room Rust design adapted from `worstContiguousRegion` in
/// `georgevibing/raysynapse` (`docs/engineering/motion-review.md`, MIT License,
/// Copyright (c) 2026 georgevibing and contributors, commit `c28623ab58b2402c139b2c2873ba525537c9f0d1`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiffRegion {
    /// Total differing pixels in this 8-connected component (`>= 1`).
    pub pixels: u64,
    /// Inclusive axis-aligned bounding box `[x0, y0, x1, y1]` in pixel coordinates.
    pub bbox: [u32; 4],
}

/// Quantitative comparison between two same-sized [`RenderedImage`] buffers.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ImageDiff {
    pub width: u32,
    pub height: u32,
    /// True when every single RGBA byte is bit-identical.
    pub exact_match: bool,
    /// Maximum absolute per-channel byte delta (`0..=255`).
    pub max_channel_diff: u8,
    /// Mean absolute error across all RGBA channels, normalized to `[0.0, 1.0]`.
    pub mean_abs_error: f64,
    /// Root mean square error across all RGBA channels, normalized to `[0.0, 1.0]`.
    pub rmse: f64,
    /// Peak Signal-to-Noise Ratio in dB, or `None` when `rmse == 0.0` (exact match).
    pub psnr_db: Option<f64>,
    /// Number of pixels where any channel differed by more than the tolerance.
    pub diff_pixels: u64,
    /// Fraction of pixels (`0.0..=1.0`) exceeding the channel tolerance.
    pub diff_fraction: f64,
    /// Largest 8-connected region of pixels exceeding the tolerance, or `None` when `diff_pixels == 0`.
    pub largest_diff_region: Option<DiffRegion>,
}

/// One labeled tile in a [`contact_sheet`].
#[derive(Clone, Debug)]
pub struct ContactTile<'a> {
    pub label: String,
    pub image: &'a RenderedImage,
}

impl RenderedImage {
    /// Constructs a validated [`RenderedImage`] from tightly-packed RGBA8 bytes.
    pub fn new(width: u32, height: u32, rgba: Vec<u8>) -> Result<Self, Error> {
        let expected = checked_rgba_len(width, height)?;
        if rgba.len() != expected {
            return Err(render_err(format!(
                "RGBA buffer length {} does not match {}x{}x4 ({expected})",
                rgba.len(),
                width,
                height
            )));
        }
        Ok(Self {
            width,
            height,
            rgba,
        })
    }

    /// Creates a solid-color RGBA8 image of size `width x height`.
    pub fn filled(width: u32, height: u32, color: [u8; 4]) -> Result<Self, Error> {
        let len = checked_rgba_len(width, height)?;
        let mut rgba = Vec::with_capacity(len);
        for _ in 0..(len / 4) {
            rgba.extend_from_slice(&color);
        }
        Ok(Self {
            width,
            height,
            rgba,
        })
    }

    /// Image width in pixels (`>= 1`).
    #[inline]
    pub fn width(&self) -> u32 {
        self.width
    }

    /// Image height in pixels (`>= 1`).
    #[inline]
    pub fn height(&self) -> u32 {
        self.height
    }

    /// Tightly-packed row-major RGBA8 pixel bytes (`width * height * 4`).
    #[inline]
    pub fn rgba(&self) -> &[u8] {
        &self.rgba
    }

    /// Consumes this image and returns its tightly-packed RGBA8 pixel buffer.
    #[inline]
    pub fn into_rgba(self) -> Vec<u8> {
        self.rgba
    }

    /// Returns the RGBA pixel at `(x, y)`, or `None` if out of bounds.
    #[inline]
    pub fn pixel(&self, x: u32, y: u32) -> Option<[u8; 4]> {
        if x >= self.width || y >= self.height {
            return None;
        }
        let off = ((y as usize) * (self.width as usize) + (x as usize)) * 4;
        Some([
            self.rgba[off],
            self.rgba[off + 1],
            self.rgba[off + 2],
            self.rgba[off + 3],
        ])
    }

    /// Sets the RGBA pixel at `(x, y)` (silently clipped if out of bounds).
    #[inline]
    pub fn set_pixel(&mut self, x: u32, y: u32, color: [u8; 4]) {
        if x >= self.width || y >= self.height {
            return;
        }
        let off = ((y as usize) * (self.width as usize) + (x as usize)) * 4;
        self.rgba[off..off + 4].copy_from_slice(&color);
    }

    /// Encodes this image into deterministic 8-bit RGBA PNG bytes.
    pub fn encode_png(&self) -> Result<Vec<u8>, Error> {
        let mut out = Vec::new();
        {
            let mut encoder = png::Encoder::new(&mut out, self.width, self.height);
            encoder.set_color(png::ColorType::Rgba);
            encoder.set_depth(png::BitDepth::Eight);
            encoder.set_compression(png::Compression::Fast);
            encoder.set_filter(png::Filter::Paeth);
            let mut writer = encoder
                .write_header()
                .map_err(|e| render_err(format!("PNG header encode failed: {e}")))?;
            writer
                .write_image_data(&self.rgba)
                .map_err(|e| render_err(format!("PNG image data encode failed: {e}")))?;
        }
        Ok(out)
    }

    /// Decodes PNG bytes into a tightly-packed 8-bit RGBA [`RenderedImage`].
    ///
    /// Enforces dimension and buffer limits before allocation so malformed or
    /// decompression-bomb inputs fail cleanly with `E-RENDER`.
    pub fn decode_png(bytes: &[u8]) -> Result<Self, Error> {
        let limits = png::Limits {
            bytes: MAX_DECODE_BYTES,
        };
        let mut decoder = png::Decoder::new_with_limits(Cursor::new(bytes), limits);
        decoder.set_transformations(
            png::Transformations::EXPAND
                | png::Transformations::STRIP_16
                | png::Transformations::ALPHA,
        );
        let mut reader = decoder
            .read_info()
            .map_err(|e| render_err(format!("PNG decode header failed: {e}")))?;
        let header = reader.info();
        let width = header.width;
        let height = header.height;
        checked_rgba_len(width, height)?;

        let out_size = reader
            .output_buffer_size()
            .ok_or_else(|| render_err("PNG output buffer size overflow"))?;
        if out_size > MAX_DECODE_BYTES {
            return Err(render_err(format!(
                "PNG decoded buffer size {out_size} exceeds limit {MAX_DECODE_BYTES}"
            )));
        }
        let mut buf = vec![0u8; out_size];
        let info = reader
            .next_frame(&mut buf)
            .map_err(|e| render_err(format!("PNG decode frame failed: {e}")))?;
        if info.width != width || info.height != height {
            return Err(render_err(format!(
                "PNG frame dimensions {}x{} do not match header {}x{}",
                info.width, info.height, width, height
            )));
        }
        if info.bit_depth != png::BitDepth::Eight {
            return Err(render_err(format!(
                "unexpected decoded PNG bit depth {:?}",
                info.bit_depth
            )));
        }
        let raw = &buf[..info.buffer_size()];
        let pixel_count = (width as usize) * (height as usize);
        let rgba = match info.color_type {
            png::ColorType::Rgba => {
                if raw.len() != pixel_count * 4 {
                    return Err(render_err("truncated RGBA PNG frame buffer"));
                }
                raw.to_vec()
            }
            png::ColorType::Rgb => {
                if raw.len() != pixel_count * 3 {
                    return Err(render_err("truncated RGB PNG frame buffer"));
                }
                let mut out = Vec::with_capacity(pixel_count * 4);
                for px in raw.as_chunks::<3>().0 {
                    out.extend_from_slice(&[px[0], px[1], px[2], 255]);
                }
                out
            }
            png::ColorType::Grayscale => {
                if raw.len() != pixel_count {
                    return Err(render_err("truncated grayscale PNG frame buffer"));
                }
                let mut out = Vec::with_capacity(pixel_count * 4);
                for &g in raw {
                    out.extend_from_slice(&[g, g, g, 255]);
                }
                out
            }
            png::ColorType::GrayscaleAlpha => {
                if raw.len() != pixel_count * 2 {
                    return Err(render_err("truncated grayscale-alpha PNG frame buffer"));
                }
                let mut out = Vec::with_capacity(pixel_count * 4);
                for px in raw.as_chunks::<2>().0 {
                    out.extend_from_slice(&[px[0], px[0], px[0], px[1]]);
                }
                out
            }
            other => {
                return Err(render_err(format!(
                    "unsupported decoded PNG color type {other:?}"
                )));
            }
        };
        Self::new(width, height, rgba)
    }

    /// Writes this image as a PNG file atomically (`O_EXCL` temp file + `sync_all` + `rename`).
    pub fn write_png(&self, path: &Path) -> Result<(), Error> {
        let bytes = self.encode_png()?;
        atomic_write(path, &bytes)
    }

    /// Reads and decodes a PNG file from `path` with an upfront size limit.
    pub fn read_png(path: &Path) -> Result<Self, Error> {
        let file = fs::File::open(path)
            .map_err(|e| render_err(format!("{}: open PNG: {e}", path.display())))?;
        let mut bytes = Vec::new();
        file.take(MAX_PNG_FILE_BYTES + 1)
            .read_to_end(&mut bytes)
            .map_err(|e| render_err(format!("{}: read PNG: {e}", path.display())))?;
        if (bytes.len() as u64) > MAX_PNG_FILE_BYTES {
            return Err(render_err(format!(
                "{}: PNG file exceeds maximum size of {MAX_PNG_FILE_BYTES} bytes",
                path.display()
            )));
        }
        Self::decode_png(&bytes)
            .map_err(|e| render_err(format!("{}: {}", path.display(), e.message)))
    }

    /// Computes deterministic luminance, channel means, blankness, and FNV-1a pixel hash.
    pub fn metrics(&self) -> ImageMetrics {
        let pixel_count = (self.width as usize) * (self.height as usize);
        let inv_n = 1.0 / (pixel_count as f64);
        let inv_255 = 1.0 / 255.0;

        let mut sum_r = 0.0_f64;
        let mut sum_g = 0.0_f64;
        let mut sum_b = 0.0_f64;
        let mut sum_y = 0.0_f64;
        let mut sum_y2 = 0.0_f64;
        let mut min_y = 1.0_f64;
        let mut max_y = 0.0_f64;

        for px in self.rgba.as_chunks::<4>().0 {
            let r = f64::from(px[0]) * inv_255;
            let g = f64::from(px[1]) * inv_255;
            let b = f64::from(px[2]) * inv_255;
            let y = colour::rec709([r, g, b]);
            sum_r += r;
            sum_g += g;
            sum_b += b;
            sum_y += y;
            sum_y2 += y * y;
            min_y = dmath::min_f64(min_y, y);
            max_y = dmath::max_f64(max_y, y);
        }

        let mean_luma = sum_y * inv_n;
        let variance = dmath::max_f64(0.0, sum_y2 * inv_n - mean_luma * mean_luma);
        let luma_std = variance.sqrt();
        let is_blank = luma_std < 1e-3 && (max_y - min_y) < 0.01;

        let mut h = Fnv1a64::new();
        h.write_str("scrim-rgba8-v1");
        h.write_u32(self.width);
        h.write_u32(self.height);
        h.write_bytes(&self.rgba);

        ImageMetrics {
            width: self.width,
            height: self.height,
            mean_luma,
            min_luma: min_y,
            max_luma: max_y,
            luma_std,
            channel_means: [sum_r * inv_n, sum_g * inv_n, sum_b * inv_n],
            pixel_hash: format!("{:016x}", h.finish()),
            is_blank,
        }
    }

    /// Computes a quantitative diff against `other` using exact channel tolerance (`0`).
    pub fn diff(&self, other: &Self) -> Result<ImageDiff, Error> {
        self.diff_with_tolerance(other, 0)
    }

    /// Computes a quantitative diff against `other`, counting a pixel as different
    /// when any RGBA channel differs by strictly more than `channel_tolerance`.
    pub fn diff_with_tolerance(
        &self,
        other: &Self,
        channel_tolerance: u8,
    ) -> Result<ImageDiff, Error> {
        if self.width != other.width || self.height != other.height {
            return Err(render_err(format!(
                "image dimensions mismatch: {}x{} vs {}x{}",
                self.width, self.height, other.width, other.height
            )));
        }
        let pixel_count = u64::from(self.width) * u64::from(self.height);
        let channel_count = pixel_count * 4;
        let mut max_diff = 0u8;
        let mut abs_sum = 0u64;
        let mut sq_sum = 0u64;
        let mut diff_pixels = 0u64;
        let mut exact_match = true;

        for (a, b) in self
            .rgba
            .as_chunks::<4>()
            .0
            .iter()
            .zip(other.rgba.as_chunks::<4>().0.iter())
        {
            let mut px_diff = false;
            for c in 0..4 {
                let d = a[c].abs_diff(b[c]);
                if d > 0 {
                    exact_match = false;
                }
                if d > max_diff {
                    max_diff = d;
                }
                if d > channel_tolerance {
                    px_diff = true;
                }
                let du = u64::from(d);
                abs_sum += du;
                sq_sum += du * du;
            }
            if px_diff {
                diff_pixels += 1;
            }
        }

        let mean_abs_error = (abs_sum as f64) / ((channel_count as f64) * 255.0);
        let mse = (sq_sum as f64) / ((channel_count as f64) * 255.0 * 255.0);
        let rmse = mse.sqrt();
        let psnr_db = if rmse == 0.0 {
            None
        } else {
            // Deterministic cross-arch log10 via scrim-math (`-20 * log10(rmse)`).
            let rmse_f32 = dmath::max(rmse as f32, f32::MIN_POSITIVE);
            Some(-20.0 * f64::from(dmath::log10(rmse_f32)))
        };

        let largest_diff_region = if diff_pixels == 0 {
            None
        } else {
            find_largest_8_connected_diff_region(
                self.width,
                self.height,
                &self.rgba,
                &other.rgba,
                channel_tolerance,
            )
        };

        Ok(ImageDiff {
            width: self.width,
            height: self.height,
            exact_match,
            max_channel_diff: max_diff,
            mean_abs_error,
            rmse,
            psnr_db,
            diff_pixels,
            diff_fraction: (diff_pixels as f64) / (pixel_count as f64),
            largest_diff_region,
        })
    }

    /// Generates an amplified visual diff heatmap between `self` and `other`.
    ///
    /// Matching pixels render as dim grayscale context; differing pixels glow
    /// bright magenta/red scaled by `amplify` (`1..=32`).
    pub fn diff_heatmap(&self, other: &Self, amplify: u8) -> Result<Self, Error> {
        if self.width != other.width || self.height != other.height {
            return Err(render_err(format!(
                "image dimensions mismatch for heatmap: {}x{} vs {}x{}",
                self.width, self.height, other.width, other.height
            )));
        }
        let scale = u16::from(amplify.clamp(1, 32));
        let mut rgba = Vec::with_capacity(self.rgba.len());
        for (a, b) in self
            .rgba
            .as_chunks::<4>()
            .0
            .iter()
            .zip(other.rgba.as_chunks::<4>().0.iter())
        {
            let dr = a[0].abs_diff(b[0]);
            let dg = a[1].abs_diff(b[1]);
            let db = a[2].abs_diff(b[2]);
            let da = a[3].abs_diff(b[3]);
            let max_d = dr.max(dg).max(db).max(da);
            if max_d == 0 {
                let gray = colour::y_of(a[0], a[1], a[2]) / 3;
                rgba.extend_from_slice(&[gray, gray, gray, 255]);
            } else {
                let mag = (u16::from(max_d) * scale).min(255) as u8;
                let blue = ((u16::from(max_d) * scale) / 2).min(180) as u8;
                rgba.extend_from_slice(&[mag.max(96), 24, blue, 255]);
            }
        }
        Self::new(self.width, self.height, rgba)
    }

    /// Stamps an ASCII text label onto this image using the built-in 5x7 bitmap font.
    pub fn stamp_label(
        &mut self,
        x: u32,
        y: u32,
        text: &str,
        fg: [u8; 4],
        bg: Option<[u8; 4]>,
        scale: u32,
    ) {
        let s = scale.clamp(1, 8);
        let char_w = 6 * s;
        let char_h = 7 * s;
        if let Some(bg_col) = bg {
            let pad_x = 2 * s;
            let pad_y = 2 * s;
            let box_w = (text.chars().count() as u32)
                .saturating_mul(char_w)
                .saturating_add(pad_x * 2);
            let box_h = char_h.saturating_add(pad_y * 2);
            self.fill_rect(x, y, box_w, box_h, bg_col);
            draw_text(
                self,
                x.saturating_add(pad_x),
                y.saturating_add(pad_y),
                text,
                fg,
                s,
            );
        } else {
            draw_text(self, x, y, text, fg, s);
        }
    }

    fn fill_rect(&mut self, x: u32, y: u32, w: u32, h: u32, color: [u8; 4]) {
        let x_end = x.saturating_add(w).min(self.width);
        let y_end = y.saturating_add(h).min(self.height);
        for py in y..y_end {
            for px in x..x_end {
                self.set_pixel(px, py, color);
            }
        }
    }

    fn blit(&mut self, dst_x: u32, dst_y: u32, src: &Self) {
        if dst_x >= self.width || dst_y >= self.height {
            return;
        }
        for sy in 0..src.height {
            let dy = dst_y + sy;
            if dy >= self.height {
                break;
            }
            let src_start = (sy as usize) * (src.width as usize) * 4;
            let copy_w = src.width.min(self.width - dst_x) as usize;
            let dst_start = ((dy as usize) * (self.width as usize) + (dst_x as usize)) * 4;
            self.rgba[dst_start..dst_start + copy_w * 4]
                .copy_from_slice(&src.rgba[src_start..src_start + copy_w * 4]);
        }
    }
}

/// Validates contact sheet grid parameters and returns the resulting `(width, height)`.
///
/// Fails loudly with `E-RENDER` if any dimension overflows or exceeds
/// [`MAX_IMAGE_DIMENSION`].
pub fn contact_sheet_dimensions(
    tile_count: usize,
    tile_w: u32,
    tile_h: u32,
    cols: u32,
    pad: u32,
) -> Result<(u32, u32), Error> {
    if tile_count == 0 {
        return Err(render_err("contact_sheet requires at least 1 tile"));
    }
    let tile_count_u32 = u32::try_from(tile_count)
        .map_err(|_| render_err("contact_sheet tile count exceeds u32::MAX"))?;
    if tile_w == 0 || tile_w > MAX_IMAGE_DIMENSION || tile_h == 0 || tile_h > MAX_IMAGE_DIMENSION {
        return Err(render_err(format!(
            "contact_sheet tile dimensions {tile_w}x{tile_h} must be in 1..={MAX_IMAGE_DIMENSION}"
        )));
    }
    if cols == 0 {
        return Err(render_err("contact_sheet `cols` must be >= 1"));
    }
    if pad > 64 {
        return Err(render_err(format!(
            "contact_sheet `pad` = {pad} must be <= 64"
        )));
    }
    let eff_cols = cols.min(tile_count_u32);
    let rows = tile_count_u32.div_ceil(eff_cols);
    let header_h = 16u32;
    let border = 1u32;
    let cell_w = tile_w
        .checked_add(border * 2)
        .ok_or_else(|| render_err("contact_sheet cell width overflow"))?;
    let cell_h = tile_h
        .checked_add(header_h + border * 2)
        .ok_or_else(|| render_err("contact_sheet cell height overflow"))?;
    let sheet_w = eff_cols
        .checked_mul(cell_w)
        .and_then(|v| v.checked_add(pad.checked_mul(eff_cols + 1)?))
        .ok_or_else(|| render_err("contact_sheet width overflow"))?;
    let sheet_h = rows
        .checked_mul(cell_h)
        .and_then(|v| v.checked_add(pad.checked_mul(rows + 1)?))
        .ok_or_else(|| render_err("contact_sheet height overflow"))?;
    if sheet_w > MAX_IMAGE_DIMENSION || sheet_h > MAX_IMAGE_DIMENSION {
        return Err(render_err(format!(
            "contact_sheet dimensions {sheet_w}x{sheet_h} exceed MAX_IMAGE_DIMENSION ({MAX_IMAGE_DIMENSION})"
        )));
    }
    let _ = checked_rgba_len(sheet_w, sheet_h)?;
    Ok((sheet_w, sheet_h))
}

/// Composes a grid contact sheet from same-sized labeled [`ContactTile`] frames.
///
/// Each tile gets a dark header caption strip rendered with the deterministic
/// built-in 5x7 ASCII bitmap font and a crisp 1px border.
pub fn contact_sheet(
    tiles: &[ContactTile<'_>],
    cols: u32,
    pad: u32,
) -> Result<RenderedImage, Error> {
    if tiles.is_empty() {
        return Err(render_err("contact_sheet requires at least 1 tile"));
    }
    let tile_w = tiles[0].image.width;
    let tile_h = tiles[0].image.height;
    for (i, t) in tiles.iter().enumerate().skip(1) {
        if t.image.width != tile_w || t.image.height != tile_h {
            return Err(render_err(format!(
                "contact_sheet tile[{i}] ({:?}) is {}x{}, expected {tile_w}x{tile_h}",
                t.label, t.image.width, t.image.height
            )));
        }
    }
    let (sheet_w, sheet_h) = contact_sheet_dimensions(tiles.len(), tile_w, tile_h, cols, pad)?;
    let eff_cols = cols.min(tiles.len() as u32);
    let header_h = 16u32;
    let border = 1u32;
    let cell_w = tile_w + border * 2;
    let cell_h = tile_h + header_h + border * 2;

    let mut sheet = RenderedImage::filled(sheet_w, sheet_h, [18, 22, 28, 255])?;
    let border_col = [56, 66, 82, 255];
    let header_bg = [28, 34, 44, 255];
    let text_fg = [232, 238, 246, 255];

    for (idx, tile) in tiles.iter().enumerate() {
        let col = (idx as u32) % eff_cols;
        let row = (idx as u32) / eff_cols;
        let ox = pad + col * (cell_w + pad);
        let oy = pad + row * (cell_h + pad);

        // Border frame
        sheet.fill_rect(ox, oy, cell_w, cell_h, border_col);
        // Header strip
        sheet.fill_rect(ox + border, oy + border, tile_w, header_h, header_bg);
        // Truncate label to fit inside header strip cleanly.
        let max_chars = ((tile_w.saturating_sub(8)) / 6) as usize;
        let caption: String = tile.label.chars().take(max_chars).collect();
        sheet.stamp_label(ox + border + 4, oy + border + 4, &caption, text_fg, None, 1);
        // Tile image
        sheet.blit(ox + border, oy + border + header_h, tile.image);
    }

    Ok(sheet)
}

fn checked_rgba_len(width: u32, height: u32) -> Result<usize, Error> {
    if width == 0 || width > MAX_IMAGE_DIMENSION {
        return Err(render_err(format!(
            "image width {width} must be in 1..={MAX_IMAGE_DIMENSION}"
        )));
    }
    if height == 0 || height > MAX_IMAGE_DIMENSION {
        return Err(render_err(format!(
            "image height {height} must be in 1..={MAX_IMAGE_DIMENSION}"
        )));
    }
    let len = (width as usize)
        .checked_mul(height as usize)
        .and_then(|px| px.checked_mul(4))
        .ok_or_else(|| render_err("image byte length overflow"))?;
    if len > MAX_DECODE_BYTES {
        return Err(render_err(format!(
            "image {width}x{height} ({len} bytes) exceeds limit {MAX_DECODE_BYTES}"
        )));
    }
    Ok(len)
}

fn atomic_write(path: &Path, bytes: &[u8]) -> Result<(), Error> {
    let raw = path.as_os_str().as_encoded_bytes();
    if path.is_dir() || raw.ends_with(b"/") || raw.ends_with(b"\\") {
        return Err(render_err(format!(
            "{}: target path is a directory",
            path.display()
        )));
    }
    let parent = match path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };
    if !parent.exists() {
        fs::create_dir_all(parent)
            .map_err(|e| render_err(format!("{}: create dir: {e}", parent.display())))?;
    }
    let file_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or_else(|| render_err(format!("{}: invalid output file name", path.display())))?;

    let mut base = Fnv1a64::new();
    base.write_u64(u64::from(std::process::id()));
    base.write_str(&format!("{:?}", std::thread::current().id()));
    base.write_str(file_name);
    let base_hash = base.finish();

    let safe_prefix: String = if file_name.len() <= 180 {
        file_name.to_string()
    } else {
        "scrim-png".to_string()
    };

    let mut created = None;
    for nonce in 0u64..128 {
        let mut h = Fnv1a64::new();
        h.write_u64(base_hash);
        h.write_u64(nonce);
        let tmp = parent.join(format!(".{safe_prefix}.tmp.{:016x}", h.finish()));
        match OpenOptions::new().write(true).create_new(true).open(&tmp) {
            Ok(file) => {
                created = Some((tmp, file));
                break;
            }
            Err(e) if e.kind() == ErrorKind::AlreadyExists => continue,
            Err(e) => {
                return Err(render_err(format!(
                    "{}: create temp file: {e}",
                    path.display()
                )));
            }
        }
    }
    let Some((tmp, mut file)) = created else {
        return Err(render_err(format!(
            "{}: failed to allocate unique temp file after 128 attempts",
            path.display()
        )));
    };
    if let Err(e) = file.write_all(bytes).and_then(|()| file.sync_all()) {
        drop(file);
        let _ = fs::remove_file(&tmp);
        return Err(render_err(format!("{}: write: {e}", path.display())));
    }
    drop(file);
    if let Err(e) = fs::rename(&tmp, path) {
        let _ = fs::remove_file(&tmp);
        return Err(render_err(format!("{}: rename: {e}", path.display())));
    }
    Ok(())
}

fn draw_text(img: &mut RenderedImage, x: u32, y: u32, text: &str, fg: [u8; 4], scale: u32) {
    let mut cx = x;
    for ch in text.chars() {
        let glyph = glyph_5x7(ch.to_ascii_uppercase());
        for (row, &bits) in glyph.iter().enumerate() {
            for col in 0..5u32 {
                if (bits & (1 << (4 - col))) != 0 {
                    let px = cx.saturating_add(col * scale);
                    let py = y.saturating_add((row as u32) * scale);
                    img.fill_rect(px, py, scale, scale, fg);
                }
            }
        }
        cx = cx.saturating_add(6 * scale);
    }
}

/// Clean-room 5x7 monochrome bitmap font (MSB = leftmost pixel, 5 bits per row).
const fn glyph_5x7(ch: char) -> [u8; 7] {
    match ch {
        ' ' => [0, 0, 0, 0, 0, 0, 0],
        '0' => [
            0b01110, 0b10001, 0b10011, 0b10101, 0b11001, 0b10001, 0b01110,
        ],
        '1' => [
            0b00100, 0b01100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110,
        ],
        '2' => [
            0b01110, 0b10001, 0b00001, 0b00110, 0b01000, 0b10000, 0b11111,
        ],
        '3' => [
            0b11110, 0b00001, 0b00001, 0b01110, 0b00001, 0b00001, 0b11110,
        ],
        '4' => [
            0b00010, 0b00110, 0b01010, 0b10010, 0b11111, 0b00010, 0b00010,
        ],
        '5' => [
            0b11111, 0b10000, 0b11110, 0b00001, 0b00001, 0b10001, 0b01110,
        ],
        '6' => [
            0b01110, 0b10000, 0b11110, 0b10001, 0b10001, 0b10001, 0b01110,
        ],
        '7' => [
            0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b01000, 0b01000,
        ],
        '8' => [
            0b01110, 0b10001, 0b10001, 0b01110, 0b10001, 0b10001, 0b01110,
        ],
        '9' => [
            0b01110, 0b10001, 0b10001, 0b01111, 0b00001, 0b00001, 0b01110,
        ],
        'A' => [
            0b01110, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001,
        ],
        'B' => [
            0b11110, 0b10001, 0b10001, 0b11110, 0b10001, 0b10001, 0b11110,
        ],
        'C' => [
            0b01110, 0b10001, 0b10000, 0b10000, 0b10000, 0b10001, 0b01110,
        ],
        'D' => [
            0b11100, 0b10010, 0b10001, 0b10001, 0b10001, 0b10010, 0b11100,
        ],
        'E' => [
            0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b11111,
        ],
        'F' => [
            0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b10000,
        ],
        'G' => [
            0b01110, 0b10001, 0b10000, 0b10111, 0b10001, 0b10001, 0b01110,
        ],
        'H' => [
            0b10001, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001,
        ],
        'I' => [
            0b01110, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110,
        ],
        'J' => [
            0b00111, 0b00010, 0b00010, 0b00010, 0b10010, 0b10010, 0b01100,
        ],
        'K' => [
            0b10001, 0b10010, 0b10100, 0b11000, 0b10100, 0b10010, 0b10001,
        ],
        'L' => [
            0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b11111,
        ],
        'M' => [
            0b10001, 0b11011, 0b10101, 0b10101, 0b10001, 0b10001, 0b10001,
        ],
        'N' => [
            0b10001, 0b11001, 0b10101, 0b10011, 0b10001, 0b10001, 0b10001,
        ],
        'O' => [
            0b01110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110,
        ],
        'P' => [
            0b11110, 0b10001, 0b10001, 0b11110, 0b10000, 0b10000, 0b10000,
        ],
        'Q' => [
            0b01110, 0b10001, 0b10001, 0b10001, 0b10101, 0b10010, 0b01101,
        ],
        'R' => [
            0b11110, 0b10001, 0b10001, 0b11110, 0b10100, 0b10010, 0b10001,
        ],
        'S' => [
            0b01111, 0b10000, 0b10000, 0b01110, 0b00001, 0b00001, 0b11110,
        ],
        'T' => [
            0b11111, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100,
        ],
        'U' => [
            0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110,
        ],
        'V' => [
            0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01010, 0b00100,
        ],
        'W' => [
            0b10001, 0b10001, 0b10001, 0b10101, 0b10101, 0b11011, 0b10001,
        ],
        'X' => [
            0b10001, 0b10001, 0b01010, 0b00100, 0b01010, 0b10001, 0b10001,
        ],
        'Y' => [
            0b10001, 0b10001, 0b01010, 0b00100, 0b00100, 0b00100, 0b00100,
        ],
        'Z' => [
            0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b10000, 0b11111,
        ],
        '-' => [
            0b00000, 0b00000, 0b00000, 0b11111, 0b00000, 0b00000, 0b00000,
        ],
        '_' => [
            0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b11111,
        ],
        '+' => [
            0b00000, 0b00100, 0b00100, 0b11111, 0b00100, 0b00100, 0b00000,
        ],
        '=' => [
            0b00000, 0b00000, 0b11111, 0b00000, 0b11111, 0b00000, 0b00000,
        ],
        '.' => [
            0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b01100, 0b01100,
        ],
        ',' => [
            0b00000, 0b00000, 0b00000, 0b00000, 0b00100, 0b00100, 0b01000,
        ],
        ':' => [
            0b00000, 0b00100, 0b00100, 0b00000, 0b00100, 0b00100, 0b00000,
        ],
        '/' => [
            0b00001, 0b00010, 0b00010, 0b00100, 0b01000, 0b01000, 0b10000,
        ],
        '#' => [
            0b01010, 0b01010, 0b11111, 0b01010, 0b11111, 0b01010, 0b01010,
        ],
        '%' => [
            0b11001, 0b11010, 0b00010, 0b00100, 0b01000, 0b01011, 0b10011,
        ],
        '(' => [
            0b00010, 0b00100, 0b01000, 0b01000, 0b01000, 0b00100, 0b00010,
        ],
        ')' => [
            0b01000, 0b00100, 0b00010, 0b00010, 0b00010, 0b00100, 0b01000,
        ],
        '[' => [
            0b01110, 0b01000, 0b01000, 0b01000, 0b01000, 0b01000, 0b01110,
        ],
        ']' => [
            0b01110, 0b00010, 0b00010, 0b00010, 0b00010, 0b00010, 0b01110,
        ],
        '!' => [
            0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00000, 0b00100,
        ],
        '?' => [
            0b01110, 0b10001, 0b00001, 0b00110, 0b00100, 0b00000, 0b00100,
        ],
        '*' => [
            0b00000, 0b10101, 0b01110, 0b11111, 0b01110, 0b10101, 0b00000,
        ],
        _ => [
            0b11111, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b11111,
        ],
    }
}

/// Stack-safe iterative 8-connected component scan over pixels exceeding `channel_tolerance`.
///
/// Ties between equal-sized components are broken deterministically in row-major `(y, x)` order.
fn find_largest_8_connected_diff_region(
    width: u32,
    height: u32,
    rgba_a: &[u8],
    rgba_b: &[u8],
    channel_tolerance: u8,
) -> Option<DiffRegion> {
    let w = width as usize;
    let h = height as usize;
    let total = w.checked_mul(h)?;
    if total == 0 {
        return None;
    }

    // 0 = matching, 1 = unvisited differing pixel, 2 = queued/visited differing pixel.
    let mut mask = vec![0u8; total];
    for (idx, (a, b)) in rgba_a
        .as_chunks::<4>()
        .0
        .iter()
        .zip(rgba_b.as_chunks::<4>().0.iter())
        .enumerate()
    {
        if a[0].abs_diff(b[0]) > channel_tolerance
            || a[1].abs_diff(b[1]) > channel_tolerance
            || a[2].abs_diff(b[2]) > channel_tolerance
            || a[3].abs_diff(b[3]) > channel_tolerance
        {
            mask[idx] = 1;
        }
    }

    const NEIGHBORS: [(i32, i32); 8] = [
        (-1, -1),
        (0, -1),
        (1, -1),
        (-1, 0),
        (1, 0),
        (-1, 1),
        (0, 1),
        (1, 1),
    ];

    let mut best: Option<DiffRegion> = None;
    let mut queue: Vec<u32> = Vec::new();
    let wi = width as i32;
    let hi = height as i32;

    for y in 0..h {
        let row_base = y * w;
        for x in 0..w {
            let start = row_base + x;
            if mask[start] != 1 {
                continue;
            }
            mask[start] = 2;
            queue.clear();
            queue.push(start as u32);

            let mut head = 0usize;
            let mut min_x = x as u32;
            let mut min_y = y as u32;
            let mut max_x = x as u32;
            let mut max_y = y as u32;

            while head < queue.len() {
                let cur = queue[head] as usize;
                head += 1;
                let cx = (cur % w) as u32;
                let cy = (cur / w) as u32;
                if cx < min_x {
                    min_x = cx;
                }
                if cy < min_y {
                    min_y = cy;
                }
                if cx > max_x {
                    max_x = cx;
                }
                if cy > max_y {
                    max_y = cy;
                }
                let cxi = cx as i32;
                let cyi = cy as i32;
                for (dx, dy) in NEIGHBORS {
                    let nx = cxi + dx;
                    let ny = cyi + dy;
                    if nx < 0 || ny < 0 || nx >= wi || ny >= hi {
                        continue;
                    }
                    let nidx = (ny as usize) * w + (nx as usize);
                    if mask[nidx] == 1 {
                        mask[nidx] = 2;
                        queue.push(nidx as u32);
                    }
                }
            }

            let region = DiffRegion {
                pixels: queue.len() as u64,
                bbox: [min_x, min_y, max_x, max_y],
            };
            // Strictly greater (`>`) breaks equal-size ties deterministically in row-major order.
            if best.is_none_or(|b| region.pixels > b.pixels) {
                best = Some(region);
            }
        }
    }

    best
}

#[cfg(test)]
mod largest_diff_region_tests {
    use super::*;

    fn set_px(rgba: &mut [u8], w: u32, x: u32, y: u32, px: [u8; 4]) {
        let i = ((y * w + x) as usize) * 4;
        rgba[i..i + 4].copy_from_slice(&px);
    }

    #[test]
    fn identical_images_return_none_region() {
        let a = RenderedImage::new(8, 8, vec![20u8; 8 * 8 * 4]).unwrap();
        let diff = a.diff(&a).unwrap();
        assert_eq!(diff.diff_pixels, 0);
        assert_eq!(diff.largest_diff_region, None);
    }

    #[test]
    fn single_pixel_and_diagonal_8_connectivity_and_row_major_tie_break() {
        let base = vec![10u8; 10 * 10 * 4];
        let a = RenderedImage::new(10, 10, base.clone()).unwrap();

        // Single pixel at (5, 7) -> inclusive bbox [5, 7, 5, 7].
        let mut b1 = base.clone();
        set_px(&mut b1, 10, 5, 7, [200, 10, 10, 10]);
        let d1 = a.diff(&RenderedImage::new(10, 10, b1).unwrap()).unwrap();
        assert_eq!(
            d1.largest_diff_region,
            Some(DiffRegion {
                pixels: 1,
                bbox: [5, 7, 5, 7],
            })
        );

        // Two diagonally touching pixels (1,1) and (2,2) form ONE 8-connected region of size 2.
        let mut b2 = base.clone();
        set_px(&mut b2, 10, 1, 1, [200, 10, 10, 10]);
        set_px(&mut b2, 10, 2, 2, [200, 10, 10, 10]);
        let d2 = a.diff(&RenderedImage::new(10, 10, b2).unwrap()).unwrap();
        assert_eq!(
            d2.largest_diff_region,
            Some(DiffRegion {
                pixels: 2,
                bbox: [1, 1, 2, 2],
            })
        );

        // Two disjoint equal-sized 2-pixel clusters: row-major winner is the earlier top-left one.
        let mut b3 = base;
        // Cluster B (later row y=6)
        set_px(&mut b3, 10, 1, 6, [200, 10, 10, 10]);
        set_px(&mut b3, 10, 2, 6, [200, 10, 10, 10]);
        // Cluster A (earlier row y=2)
        set_px(&mut b3, 10, 7, 2, [200, 10, 10, 10]);
        set_px(&mut b3, 10, 8, 2, [200, 10, 10, 10]);
        let d3 = a.diff(&RenderedImage::new(10, 10, b3).unwrap()).unwrap();
        assert_eq!(
            d3.largest_diff_region,
            Some(DiffRegion {
                pixels: 2,
                bbox: [7, 2, 8, 2],
            })
        );
    }

    #[test]
    fn tolerance_splits_weakly_bridged_region_and_large_solid_diff_is_stack_safe() {
        let mut base = vec![100u8; 8 * 8 * 4];
        let a = RenderedImage::new(8, 8, base.clone()).unwrap();
        // 5-pixel horizontal bar (x=1..=5, y=3) with middle bridge pixel x=3 having delta=2.
        set_px(&mut base, 8, 1, 3, [120, 100, 100, 100]);
        set_px(&mut base, 8, 2, 3, [120, 100, 100, 100]);
        set_px(&mut base, 8, 3, 3, [102, 100, 100, 100]); // delta 2 bridge
        set_px(&mut base, 8, 4, 3, [120, 100, 100, 100]);
        set_px(&mut base, 8, 5, 3, [120, 100, 100, 100]);
        let b = RenderedImage::new(8, 8, base).unwrap();

        let d0 = a.diff_with_tolerance(&b, 0).unwrap();
        assert_eq!(
            d0.largest_diff_region,
            Some(DiffRegion {
                pixels: 5,
                bbox: [1, 3, 5, 3],
            })
        );
        let d2 = a.diff_with_tolerance(&b, 2).unwrap();
        assert_eq!(d2.diff_pixels, 4);
        assert_eq!(
            d2.largest_diff_region,
            Some(DiffRegion {
                pixels: 2,
                bbox: [1, 3, 2, 3],
            })
        );

        // Large 512x512 solid diff verifies stack-safe iterative BFS (262,144 pixels).
        let big_a = RenderedImage::new(512, 512, vec![0u8; 512 * 512 * 4]).unwrap();
        let big_b = RenderedImage::new(512, 512, vec![255u8; 512 * 512 * 4]).unwrap();
        let d_big = big_a.diff(&big_b).unwrap();
        assert_eq!(
            d_big.largest_diff_region,
            Some(DiffRegion {
                pixels: 512 * 512,
                bbox: [0, 0, 511, 511],
            })
        );
    }

    #[test]
    fn boundary_dimensions_alpha_only_and_max_tolerance_255() {
        // 1x1 differing pixel
        let one_a = RenderedImage::new(1, 1, vec![0, 0, 0, 255]).unwrap();
        let one_b = RenderedImage::new(1, 1, vec![0, 0, 0, 200]).unwrap(); // alpha-only diff!
        let d_one = one_a.diff(&one_b).unwrap();
        assert_eq!(
            d_one.largest_diff_region,
            Some(DiffRegion {
                pixels: 1,
                bbox: [0, 0, 0, 0],
            })
        );
        // channel_tolerance = 255 -> diff_pixels == 0 -> None fast path even for 0 vs 255.
        let one_max = RenderedImage::new(1, 1, vec![255, 255, 255, 0]).unwrap();
        let d_255 = one_a.diff_with_tolerance(&one_max, 255).unwrap();
        assert_eq!(d_255.diff_pixels, 0);
        assert_eq!(d_255.largest_diff_region, None);

        // 1x5 vertical strip (gap at y=2 splits into 2-pixel top and 2-pixel bottom; tie-break picks top).
        let strip_a = RenderedImage::new(1, 5, vec![10u8; 5 * 4]).unwrap();
        let mut strip_b_px = vec![10u8; 5 * 4];
        for y in [0u32, 1, 3, 4] {
            set_px(&mut strip_b_px, 1, 0, y, [10, 10, 10, 99]); // alpha-only diff
        }
        let strip_b = RenderedImage::new(1, 5, strip_b_px).unwrap();
        let d_vert = strip_a.diff(&strip_b).unwrap();
        assert_eq!(
            d_vert.largest_diff_region,
            Some(DiffRegion {
                pixels: 2,
                bbox: [0, 0, 0, 1],
            })
        );

        // 5x1 horizontal strip (contiguous x=2..=4 -> 3 pixels).
        let row_a = RenderedImage::new(5, 1, vec![10u8; 5 * 4]).unwrap();
        let mut row_b_px = vec![10u8; 5 * 4];
        for x in [2u32, 3, 4] {
            set_px(&mut row_b_px, 5, x, 0, [50, 10, 10, 10]);
        }
        let row_b = RenderedImage::new(5, 1, row_b_px).unwrap();
        let d_horiz = row_a.diff(&row_b).unwrap();
        assert_eq!(
            d_horiz.largest_diff_region,
            Some(DiffRegion {
                pixels: 3,
                bbox: [2, 0, 4, 0],
            })
        );
    }
}
