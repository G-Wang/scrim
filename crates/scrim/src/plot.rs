//! Pure-Rust deterministic flight-recording inspector and PNG line-chart renderer
//! (`scrim plot`).
//!
//! Operates strictly on [`scrim_core::Recording`] files without GPU, font, or
//! platform-C dependencies, using `scrim_math::dmath` for all float clamping
//! and deterministic `png` encoding so repeated runs produce byte-identical
//! PNG output across Linux, macOS, and Windows.

use crate::errors::{io_err, replace_file, usage, validate_output_file_arg};
use scrim_core::{DecodeLimits, Error, Recording, Value};
use scrim_math::dmath::{clamp_f64, max_f64, min_f64};
use serde_json::{Map, json};
use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};

/// Default PNG plot width in pixels.
pub const DEFAULT_PLOT_WIDTH: u32 = 1024;
/// Default PNG plot height in pixels.
pub const DEFAULT_PLOT_HEIGHT: u32 = 512;
/// Minimum allowed PNG plot width in pixels.
pub const MIN_PLOT_WIDTH: u32 = 320;
/// Minimum allowed PNG plot height in pixels.
pub const MIN_PLOT_HEIGHT: u32 = 200;
/// Maximum allowed PNG plot dimension (width or height) in pixels.
pub const MAX_PLOT_DIM: u32 = 4096;
/// Maximum number of series rendered onto a single PNG chart.
pub const MAX_PLOT_SERIES: usize = 16;
/// Maximum `.rec` input file size accepted by [`load_recording_file`] (64 MiB).
pub const MAX_RECORD_FILE_BYTES: u64 = 64 * 1024 * 1024;

/// Options controlling `scrim plot`.
#[derive(Clone, Debug)]
pub struct PlotOpts {
    /// Selected channel names (`empty` means all channels in the recording).
    pub fields: Vec<String>,
    /// Emit per-channel statistical summaries in JSON output.
    pub stats: bool,
    /// Optional path to write a deterministic RGBA8 PNG line chart.
    pub png_out: Option<PathBuf>,
    /// Chart width in pixels (`320..=4096`).
    pub width: u32,
    /// Chart height in pixels (`200..=4096`).
    pub height: u32,
}

impl Default for PlotOpts {
    fn default() -> Self {
        Self {
            fields: Vec::new(),
            stats: false,
            png_out: None,
            width: DEFAULT_PLOT_WIDTH,
            height: DEFAULT_PLOT_HEIGHT,
        }
    }
}

/// Summary metrics produced while rendering a PNG chart.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PlotPngSummary {
    pub width: u32,
    pub height: u32,
    pub series: usize,
    pub non_finite_samples: u64,
    pub no_data: bool,
}

/// Reads and decodes a binary `.rec` file, rejecting symlinks, non-regular
/// files, oversized payloads (`> 64 MiB`), and malformed recordings.
pub fn load_recording_file(path: &Path) -> Result<Recording, Error> {
    use std::io::Read;

    let lmeta =
        fs::symlink_metadata(path).map_err(|e| io_err(format!("{}: {e}", path.display())))?;
    if lmeta.file_type().is_symlink() {
        return Err(io_err(format!(
            "{}: recording file must not be a symlink",
            path.display()
        )));
    }
    if !lmeta.file_type().is_file() {
        return Err(io_err(format!(
            "{}: recording path must be a regular file",
            path.display()
        )));
    }
    if lmeta.len() > MAX_RECORD_FILE_BYTES {
        return Err(io_err(format!(
            "{}: recording size {} bytes exceeds limit ({MAX_RECORD_FILE_BYTES} bytes)",
            path.display(),
            lmeta.len()
        )));
    }

    let file = fs::File::open(path).map_err(|e| io_err(format!("{}: {e}", path.display())))?;
    let fmeta = file
        .metadata()
        .map_err(|e| io_err(format!("{}: {e}", path.display())))?;
    if !fmeta.file_type().is_file() {
        return Err(io_err(format!(
            "{}: recording path must be a regular file",
            path.display()
        )));
    }
    if fmeta.len() > MAX_RECORD_FILE_BYTES {
        return Err(io_err(format!(
            "{}: recording size {} bytes exceeds limit ({MAX_RECORD_FILE_BYTES} bytes)",
            path.display(),
            fmeta.len()
        )));
    }

    let mut bytes = Vec::with_capacity(usize::try_from(fmeta.len()).unwrap_or(0).min(1024 * 1024));
    file.take(MAX_RECORD_FILE_BYTES.saturating_add(1))
        .read_to_end(&mut bytes)
        .map_err(|e| io_err(format!("{}: {e}", path.display())))?;
    if (bytes.len() as u64) > MAX_RECORD_FILE_BYTES {
        return Err(io_err(format!(
            "{}: recording size exceeds limit ({MAX_RECORD_FILE_BYTES} bytes)",
            path.display(),
        )));
    }
    Recording::from_bytes_with_limits(&bytes, DecodeLimits::default())
}

/// Resolves requested channel names against `rec.channels` in deterministic
/// order, rejecting empty/duplicate names (`E-USAGE`), unknown channels
/// (`E-PATH`), and excessive series counts (`E-USAGE`).
pub fn select_fields(
    rec: &Recording,
    requested: &[String],
    max_series: Option<usize>,
) -> Result<Vec<(usize, String)>, Error> {
    let selected: Vec<(usize, String)> = if requested.is_empty() {
        rec.channels
            .iter()
            .enumerate()
            .map(|(idx, name)| (idx, name.clone()))
            .collect()
    } else {
        let mut seen = BTreeSet::new();
        let mut out = Vec::with_capacity(requested.len());
        for raw in requested {
            let name = raw.trim();
            if name.is_empty() {
                return Err(usage("`--fields` entries must not be empty"));
            }
            if !seen.insert(name.to_string()) {
                return Err(usage(format!("duplicate channel `{name}` in `--fields`")));
            }
            let Some(idx) = rec.channels.iter().position(|c| c == name) else {
                return Err(Error::path(format!(
                    "no channel `{name}`; available channels: {:?}",
                    rec.channels
                )));
            };
            out.push((idx, name.to_string()));
        }
        out
    };

    if let Some(limit) = max_series
        && selected.len() > limit
    {
        return Err(usage(format!(
            "`plot --png` supports at most {limit} series, got {} (select a subset with `--fields a,b`)",
            selected.len()
        )));
    }
    Ok(selected)
}

/// Executes `scrim plot` end-to-end: validates options, loads `rec_path`,
/// computes optional `--stats` (defaulting to stats when neither `--stats` nor
/// `--png` is set), and optionally writes an atomic deterministic PNG chart.
pub fn run_plot(rec_path: &Path, opts: &PlotOpts) -> Result<Value, Error> {
    if !(MIN_PLOT_WIDTH..=MAX_PLOT_DIM).contains(&opts.width) {
        return Err(usage(format!(
            "`--width` must be in {MIN_PLOT_WIDTH}..={MAX_PLOT_DIM}, got {}",
            opts.width
        )));
    }
    if !(MIN_PLOT_HEIGHT..=MAX_PLOT_DIM).contains(&opts.height) {
        return Err(usage(format!(
            "`--height` must be in {MIN_PLOT_HEIGHT}..={MAX_PLOT_DIM}, got {}",
            opts.height
        )));
    }
    if let Some(png_path) = &opts.png_out {
        validate_output_file_arg(png_path, "--png")?;
    }

    let rec = load_recording_file(rec_path)?;
    let emit_stats = opts.stats || opts.png_out.is_none();
    let max_series = opts.png_out.is_some().then_some(MAX_PLOT_SERIES);
    let selected = select_fields(&rec, &opts.fields, max_series)?;

    let mut out = Map::new();
    out.insert("ok".into(), json!(true));
    out.insert("recording".into(), json!(rec_path.display().to_string()));
    out.insert("from_tick".into(), json!(rec.from_tick));
    out.insert("ticks".into(), json!(rec.ticks.len()));
    out.insert(
        "channels".into(),
        json!(selected.iter().map(|(_, n)| n.as_str()).collect::<Vec<_>>()),
    );

    if emit_stats {
        let mut stats = Vec::with_capacity(selected.len());
        for (_, name) in &selected {
            stats.push(rec.stats(name)?);
        }
        out.insert("stats".into(), Value::Array(stats));
    }

    if let Some(png_path) = &opts.png_out {
        let (png_bytes, summary) = render_plot_png(&rec, &selected, opts.width, opts.height)?;
        replace_file(png_path, &png_bytes)?;
        let mut png_meta = Map::new();
        png_meta.insert("path".into(), json!(png_path.display().to_string()));
        png_meta.insert("bytes".into(), json!(png_bytes.len()));
        png_meta.insert("width".into(), json!(summary.width));
        png_meta.insert("height".into(), json!(summary.height));
        png_meta.insert("series".into(), json!(summary.series));
        png_meta.insert(
            "non_finite_samples".into(),
            json!(summary.non_finite_samples),
        );
        if summary.no_data {
            png_meta.insert("no_data".into(), json!(true));
        }
        out.insert("png".into(), Value::Object(png_meta));
    }

    Ok(Value::Object(out))
}

// ---------------------------------------------------------------------------
// Deterministic RGBA8 line-chart renderer
// ---------------------------------------------------------------------------

pub(crate) const BG_COLOR: [u8; 4] = [0x14, 0x18, 0x1f, 0xff];
pub(crate) const PANE_COLOR: [u8; 4] = [0x1a, 0x20, 0x29, 0xff];
pub(crate) const GRID_COLOR: [u8; 4] = [0x26, 0x2e, 0x3a, 0xff];
pub(crate) const AXIS_COLOR: [u8; 4] = [0x8b, 0x94, 0x9e, 0xff];
pub(crate) const TEXT_COLOR: [u8; 4] = [0xe6, 0xed, 0xf3, 0xff];
pub(crate) const MUTED_TEXT_COLOR: [u8; 4] = [0x9b, 0xa5, 0xb1, 0xff];

/// Colorblind-safe Okabe-Ito-inspired palette (series 8..16 reuse with dashes).
pub(crate) const PALETTE: [[u8; 4]; 8] = [
    [0x56, 0xb4, 0xe9, 0xff], // sky blue
    [0xe6, 0x9f, 0x00, 0xff], // orange
    [0x00, 0x9e, 0x73, 0xff], // bluish green
    [0xf0, 0xe4, 0x42, 0xff], // yellow
    [0xcc, 0x79, 0xa7, 0xff], // reddish purple
    [0xd5, 0x5e, 0x00, 0xff], // vermillion
    [0x4c, 0x8d, 0xf6, 0xff], // bright blue
    [0xd0, 0xd7, 0xde, 0xff], // light neutral
];

pub(crate) struct Canvas {
    width: u32,
    height: u32,
    rgba: Vec<u8>,
}

impl Canvas {
    pub(crate) fn new(width: u32, height: u32, bg: [u8; 4]) -> Result<Self, Error> {
        let len = (width as usize)
            .checked_mul(height as usize)
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| {
                usage(format!(
                    "plot dimensions {width}x{height} overflow buffer size"
                ))
            })?;
        let mut rgba = vec![0u8; len];
        for px in rgba.as_chunks_mut::<4>().0 {
            *px = bg;
        }
        Ok(Self {
            width,
            height,
            rgba,
        })
    }

    #[inline]
    pub(crate) fn set_px(&mut self, x: i32, y: i32, color: [u8; 4]) {
        if x < 0 || y < 0 || x >= self.width as i32 || y >= self.height as i32 {
            return;
        }
        let off = ((y as usize) * (self.width as usize) + (x as usize)) * 4;
        self.rgba[off..off + 4].copy_from_slice(&color);
    }

    #[inline]
    fn blend_px(&mut self, x: i32, y: i32, color: [u8; 4], alpha_num: u16, alpha_den: u16) {
        if x < 0 || y < 0 || x >= self.width as i32 || y >= self.height as i32 || alpha_den == 0 {
            return;
        }
        let off = ((y as usize) * (self.width as usize) + (x as usize)) * 4;
        let inv = alpha_den.saturating_sub(alpha_num);
        for c in 0..3 {
            let fg = u16::from(color[c]);
            let bg = u16::from(self.rgba[off + c]);
            self.rgba[off + c] = ((fg * alpha_num + bg * inv) / alpha_den) as u8;
        }
        self.rgba[off + 3] = 0xff;
    }

    pub(crate) fn fill_rect(&mut self, x: i32, y: i32, w: i32, h: i32, color: [u8; 4]) {
        if w <= 0 || h <= 0 {
            return;
        }
        let x0 = x.max(0);
        let y0 = y.max(0);
        let x1 = x.saturating_add(w).min(self.width as i32);
        let y1 = y.saturating_add(h).min(self.height as i32);
        for py in y0..y1 {
            for px in x0..x1 {
                self.set_px(px, py, color);
            }
        }
    }

    pub(crate) fn draw_hline(&mut self, x0: i32, x1: i32, y: i32, color: [u8; 4]) {
        let lo = x0.min(x1);
        let hi = x0.max(x1);
        for x in lo..=hi {
            self.set_px(x, y, color);
        }
    }

    pub(crate) fn draw_vline(&mut self, x: i32, y0: i32, y1: i32, color: [u8; 4]) {
        let lo = y0.min(y1);
        let hi = y0.max(y1);
        for y in lo..=hi {
            self.set_px(x, y, color);
        }
    }

    fn draw_vline_tinted(&mut self, x: i32, y0: i32, y1: i32, color: [u8; 4]) {
        let lo = y0.min(y1);
        let hi = y0.max(y1);
        for y in lo..=hi {
            self.blend_px(x, y, color, 2, 7);
        }
    }

    /// Integer Bresenham line segment (optionally dashed for series >= 8).
    pub(crate) fn draw_line(
        &mut self,
        x0: i32,
        y0: i32,
        x1: i32,
        y1: i32,
        color: [u8; 4],
        dashed: bool,
    ) {
        let dx = (x1 - x0).abs();
        let dy = -(y1 - y0).abs();
        let sx = if x0 < x1 { 1 } else { -1 };
        let sy = if y0 < y1 { 1 } else { -1 };
        let mut err = dx + dy;
        let mut x = x0;
        let mut y = y0;
        let mut step: u32 = 0;
        loop {
            if !dashed || (step % 8) < 5 {
                self.set_px(x, y, color);
            }
            if x == x1 && y == y1 {
                break;
            }
            let e2 = 2 * err;
            if e2 >= dy {
                err += dy;
                x += sx;
            }
            if e2 <= dx {
                err += dx;
                y += sy;
            }
            step = step.wrapping_add(1);
        }
    }

    pub(crate) fn draw_marker(&mut self, cx: i32, cy: i32, color: [u8; 4]) {
        self.fill_rect(cx - 2, cy - 2, 5, 5, color);
    }

    pub(crate) fn draw_text(&mut self, x: i32, y: i32, text: &str, color: [u8; 4], scale: i32) {
        let mut cx = x;
        for ch in text.chars() {
            let glyph = glyph_5x7(ch.to_ascii_uppercase());
            for (row, &bits) in glyph.iter().enumerate() {
                for col in 0..5 {
                    if (bits & (1 << (4 - col))) != 0 {
                        self.fill_rect(
                            cx + col * scale,
                            y + (row as i32) * scale,
                            scale,
                            scale,
                            color,
                        );
                    }
                }
            }
            cx += 6 * scale;
        }
    }

    pub(crate) fn encode_png(&self) -> Result<Vec<u8>, Error> {
        let mut out = Vec::new();
        {
            let mut encoder = png::Encoder::new(&mut out, self.width, self.height);
            encoder.set_color(png::ColorType::Rgba);
            encoder.set_depth(png::BitDepth::Eight);
            encoder.set_compression(png::Compression::Fast);
            encoder.set_filter(png::Filter::Paeth);
            let mut writer = encoder
                .write_header()
                .map_err(|e| io_err(format!("plot PNG header encode failed: {e}")))?;
            writer
                .write_image_data(&self.rgba)
                .map_err(|e| io_err(format!("plot PNG image encode failed: {e}")))?;
        }
        Ok(out)
    }
}

#[derive(Clone, Copy)]
struct TickSummary {
    mean: f64,
    lo: f64,
    hi: f64,
    multi: bool,
}

fn summarize_tick(samples: &[f32], non_finite: &mut u64) -> Option<TickSummary> {
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    let mut sum = 0.0_f64;
    let mut count = 0_u64;
    for &raw in samples {
        if raw.is_finite() {
            let v = f64::from(raw);
            let clean = if v == 0.0 { 0.0 } else { v };
            lo = min_f64(lo, clean);
            hi = max_f64(hi, clean);
            sum += clean;
            count += 1;
        } else {
            *non_finite = non_finite.saturating_add(1);
        }
    }
    if count == 0 {
        None
    } else {
        Some(TickSummary {
            mean: sum / (count as f64),
            lo,
            hi,
            multi: count > 1,
        })
    }
}

/// Computes a deterministic "nice" axis tick interval in `{1, 2, 5} * 10^k`
/// using pure IEEE-754 multiply/divide (zero platform `log10`/`powi`).
pub(crate) fn nice_step(span: f64, target_ticks: u32) -> f64 {
    if !span.is_finite() || span <= 0.0 {
        return 1.0;
    }
    let rough = span / f64::from(target_ticks.max(1));
    if !rough.is_finite() || rough <= 0.0 {
        return 1.0;
    }
    let mut mag = 1.0_f64;
    while mag <= rough / 10.0 && mag < 1e307 {
        mag *= 10.0;
    }
    while mag > rough && mag > 1e-307 {
        mag /= 10.0;
    }
    let norm = rough / mag;
    let mult = if norm <= 1.0 {
        1.0
    } else if norm <= 2.0 {
        2.0
    } else if norm <= 5.0 {
        5.0
    } else {
        10.0
    };
    let step = mult * mag;
    if step.is_finite() && step > 0.0 {
        step
    } else {
        rough
    }
}

pub(crate) fn format_axis_num(v: f64, step: f64) -> String {
    let tol = max_f64(step.abs() * 1e-6, 1e-15);
    let clean = if v == 0.0 || v.abs() < tol { 0.0 } else { v };
    let abs = clean.abs();
    if abs == 0.0 {
        return "0".to_string();
    }
    if !(1e-3..1e5).contains(&abs) {
        return format!("{clean:.2e}");
    }
    let mut decimals: usize = 0;
    let mut unit = 1.0_f64;
    if step.is_finite() && step > 0.0 {
        while unit > step * 1.01 && decimals < 8 {
            unit /= 10.0;
            decimals += 1;
        }
    }
    if decimals == 0 && (clean - clean.round()).abs() < 1e-6 {
        format!("{:.0}", clean.round())
    } else {
        format!("{clean:.decimals$}")
    }
}

pub(crate) fn truncate_label(s: &str, max_chars: usize) -> String {
    if s.chars().count() <= max_chars {
        return s.to_string();
    }
    if max_chars <= 2 {
        return s.chars().take(max_chars).collect();
    }
    let take = max_chars - 2;
    let mut out: String = s.chars().take(take).collect();
    out.push_str("..");
    out
}

/// Computes `(plot_x0, plot_y0, plot_x1, plot_y1, legend_cols, drawn_legend_lines)`.
fn compute_plot_layout(
    width: u32,
    height: u32,
    series_count: usize,
) -> (i32, i32, i32, i32, usize, usize) {
    const MIN_PANE_HEIGHT: i32 = 96;
    let left_margin: i32 = 72;
    let right_margin: i32 = 18;
    let bottom_margin: i32 = 34;

    let max_cols = (((width as i32) - 24) / 76).clamp(1, 4) as usize;
    let legend_cols = if series_count <= 1 {
        1
    } else if width >= 720 && series_count <= 4 {
        2.min(max_cols)
    } else {
        series_count.min(max_cols)
    };
    let max_legend_lines =
        ((((height as i32) - bottom_margin - MIN_PANE_HEIGHT - 24).max(12)) / 12) as usize;
    let needed_lines = if series_count == 0 {
        1
    } else {
        series_count.div_ceil(legend_cols)
    };
    let drawn_legend_lines = needed_lines.min(max_legend_lines.max(1));
    let top_margin = 24 + (drawn_legend_lines as i32) * 12;

    let plot_x0 = left_margin;
    let plot_y0 = top_margin;
    let plot_x1 = (width as i32) - right_margin;
    let plot_y1 = (height as i32) - bottom_margin;
    (
        plot_x0,
        plot_y0,
        plot_x1,
        plot_y1,
        legend_cols,
        drawn_legend_lines,
    )
}

/// Renders selected channels from `rec` into deterministic RGBA8 PNG bytes.
pub fn render_plot_png(
    rec: &Recording,
    selected: &[(usize, String)],
    width: u32,
    height: u32,
) -> Result<(Vec<u8>, PlotPngSummary), Error> {
    if !(MIN_PLOT_WIDTH..=MAX_PLOT_DIM).contains(&width)
        || !(MIN_PLOT_HEIGHT..=MAX_PLOT_DIM).contains(&height)
    {
        return Err(usage(format!(
            "plot dimensions must be within {MIN_PLOT_WIDTH}..={MAX_PLOT_DIM} x {MIN_PLOT_HEIGHT}..={MAX_PLOT_DIM}, got {width}x{height}"
        )));
    }
    if selected.len() > MAX_PLOT_SERIES {
        return Err(usage(format!(
            "at most {MAX_PLOT_SERIES} series supported per chart, got {}",
            selected.len()
        )));
    }

    let mut canvas = Canvas::new(width, height, BG_COLOR)?;

    // Pre-summarize every series once so min/max, multi-sample flag, and non-finite counts match.
    let mut non_finite_samples = 0_u64;
    let mut series_data: Vec<(Vec<Option<TickSummary>>, bool)> = Vec::with_capacity(selected.len());
    let mut y_lo = f64::INFINITY;
    let mut y_hi = f64::NEG_INFINITY;
    let mut has_any_finite = false;

    for &(ch_idx, _) in selected {
        let mut pts = Vec::with_capacity(rec.ticks.len());
        let mut is_multi = false;
        for row in &rec.ticks {
            let s = row.get(ch_idx).map_or(&[][..], Vec::as_slice);
            let sum = summarize_tick(s, &mut non_finite_samples);
            if let Some(ts) = sum {
                has_any_finite = true;
                y_lo = min_f64(y_lo, ts.lo);
                y_hi = max_f64(y_hi, ts.hi);
                if ts.multi {
                    is_multi = true;
                }
            }
            pts.push(sum);
        }
        series_data.push((pts, is_multi));
    }

    // Compute guaranteed non-overlapping layout boxes.
    let (plot_x0, plot_y0, plot_x1, plot_y1, legend_cols, drawn_legend_lines) =
        compute_plot_layout(width, height, selected.len());
    let plot_w = (plot_x1 - plot_x0).max(1);
    let plot_h = (plot_y1 - plot_y0).max(1);

    // Header title.
    let header = if rec.ticks.is_empty() {
        format!("SCRIM PLOT  TICKS NONE (0)  SERIES {}", selected.len())
    } else {
        let end_tick = rec.from_tick.saturating_add((rec.ticks.len() - 1) as u64);
        format!(
            "SCRIM PLOT  TICKS {}..={} ({})  SERIES {}",
            rec.from_tick,
            end_tick,
            rec.ticks.len(),
            selected.len()
        )
    };
    canvas.draw_text(12, 8, &header, TEXT_COLOR, 1);

    // Legend entries strictly confined to `y < plot_y0` (overflow summarized in last slot).
    let max_slots = drawn_legend_lines * legend_cols;
    let overflow = selected.len() > max_slots;
    let visible_series = if overflow {
        max_slots.saturating_sub(1)
    } else {
        selected.len()
    };
    let col_w = ((width as i32) - 24) / (legend_cols as i32);
    let max_label_chars = ((col_w - 22).max(18) / 6) as usize;
    for (idx, (_, name)) in selected.iter().take(visible_series).enumerate() {
        let col = (idx % legend_cols) as i32;
        let row = (idx / legend_cols) as i32;
        let lx = 12 + col * col_w;
        let ly = 22 + row * 12;
        debug_assert!(ly + 7 < plot_y0);
        let color = PALETTE[idx % PALETTE.len()];
        let dashed = idx >= PALETTE.len();
        if dashed {
            canvas.draw_hline(lx, lx + 4, ly + 3, color);
            canvas.draw_hline(lx + 7, lx + 11, ly + 3, color);
        } else {
            canvas.fill_rect(lx, ly + 2, 12, 3, color);
        }
        let suffix = if series_data[idx].1 { " [MEAN]" } else { "" };
        let full = format!("{name}{suffix}");
        let label = truncate_label(&full, max_label_chars);
        canvas.draw_text(lx + 16, ly, &label, TEXT_COLOR, 1);
    }
    if overflow && max_slots > 0 {
        let hidden = selected.len() - visible_series;
        let slot = visible_series;
        let col = (slot % legend_cols) as i32;
        let row = (slot / legend_cols) as i32;
        let lx = 12 + col * col_w;
        let ly = 22 + row * 12;
        let more = truncate_label(&format!("+{hidden} MORE"), max_label_chars + 2);
        canvas.draw_text(lx, ly, &more, MUTED_TEXT_COLOR, 1);
    }

    canvas.fill_rect(plot_x0, plot_y0, plot_w, plot_h, PANE_COLOR);
    canvas.draw_hline(plot_x0, plot_x1, plot_y0, GRID_COLOR);
    canvas.draw_vline(plot_x1, plot_y0, plot_y1, GRID_COLOR);

    let no_data = !has_any_finite || rec.ticks.is_empty() || selected.is_empty();
    if no_data {
        // Draw frame axes and centered explicit NO DATA label (never an unexplained blank PNG).
        canvas.draw_vline(plot_x0, plot_y0, plot_y1, AXIS_COLOR);
        canvas.draw_hline(plot_x0, plot_x1, plot_y1, AXIS_COLOR);
        let msg = "NO DATA";
        let msg_w = (msg.len() as i32) * 12;
        let cx = plot_x0 + (plot_w - msg_w) / 2;
        let cy = plot_y0 + (plot_h - 14) / 2;
        canvas.draw_text(cx, cy, msg, MUTED_TEXT_COLOR, 2);
        let png = canvas.encode_png()?;
        return Ok((
            png,
            PlotPngSummary {
                width,
                height,
                series: selected.len(),
                non_finite_samples,
                no_data: true,
            },
        ));
    }

    // Pad Y range cleanly (including flat constant series, without collapsing tiny non-zero spans).
    let raw_span = y_hi - y_lo;
    let (axis_lo, axis_hi) = if raw_span == 0.0 || !raw_span.is_finite() {
        let pad = max_f64(y_lo.abs() * 0.1, 1.0);
        (y_lo - pad, y_hi + pad)
    } else {
        let pad = raw_span * 0.06;
        (y_lo - pad, y_hi + pad)
    };
    let y_span = if (axis_hi - axis_lo).is_finite() && (axis_hi - axis_lo) > 0.0 {
        axis_hi - axis_lo
    } else {
        1.0
    };

    // Y gridlines & labels.
    let y_step = nice_step(y_span, 5);
    let first_y_tick = (axis_lo / y_step).ceil() * y_step;
    let mut y_val = first_y_tick;
    let mut y_guard = 0_u32;
    while y_val <= axis_hi + y_step * 1e-6 && y_guard < 32 {
        let norm = clamp_f64((y_val - axis_lo) / y_span, 0.0, 1.0);
        let py = plot_y1 - ((norm * f64::from(plot_h - 1)).round() as i32);
        if py >= plot_y0 && py <= plot_y1 {
            canvas.draw_hline(plot_x0, plot_x1, py, GRID_COLOR);
            canvas.draw_hline(plot_x0 - 4, plot_x0, py, AXIS_COLOR);
            let lbl = format_axis_num(y_val, y_step);
            let lw = (lbl.len() as i32) * 6;
            canvas.draw_text((plot_x0 - 8 - lw).max(2), py - 3, &lbl, MUTED_TEXT_COLOR, 1);
        }
        y_val += y_step;
        y_guard += 1;
    }

    // X gridlines & tick labels (guarded against overlap for very large u64 tick numbers).
    let n_ticks = rec.ticks.len();
    let x_ticks_target = ((plot_w / 100).clamp(2, 8)) as usize;
    let x_labels: Vec<usize> = if n_ticks == 1 {
        vec![0]
    } else {
        let mut idxs = Vec::with_capacity(x_ticks_target + 1);
        for k in 0..=x_ticks_target {
            let idx = (k * (n_ticks - 1)) / x_ticks_target;
            if idxs.last().copied() != Some(idx) {
                idxs.push(idx);
            }
        }
        idxs
    };
    let mut prev_x_label_right: i32 = i32::MIN;
    for &idx in &x_labels {
        let px = if n_ticks == 1 {
            plot_x0 + plot_w / 2
        } else {
            plot_x0 + ((idx as i64 * i64::from(plot_w - 1)) / ((n_ticks - 1) as i64)) as i32
        };
        canvas.draw_vline(px, plot_y0, plot_y1, GRID_COLOR);
        canvas.draw_vline(px, plot_y1, plot_y1 + 4, AXIS_COLOR);
        let tick_num = rec.from_tick.saturating_add(idx as u64);
        let lbl = format!("T{tick_num}");
        let lw = (lbl.len() as i32) * 6;
        let max_lx = ((width as i32) - lw - 2).max(plot_x0);
        let lx = (px - lw / 2).clamp(plot_x0, max_lx);
        if lx >= prev_x_label_right.saturating_add(6) {
            canvas.draw_text(lx, plot_y1 + 8, &lbl, MUTED_TEXT_COLOR, 1);
            prev_x_label_right = lx.saturating_add(lw);
        }
    }

    let map_y = |v: f64| -> i32 {
        let norm = clamp_f64((v - axis_lo) / y_span, 0.0, 1.0);
        plot_y1 - ((norm * f64::from(plot_h - 1)).round() as i32)
    };

    // Plot each series (min/max envelope band first, then mean polyline / column envelope).
    for (s_idx, (pts, _)) in series_data.iter().enumerate() {
        let color = PALETTE[s_idx % PALETTE.len()];
        let dashed = s_idx >= PALETTE.len();

        if n_ticks == 1 {
            if let Some(ts) = pts[0] {
                let px = plot_x0 + plot_w / 2;
                if ts.multi {
                    canvas.draw_vline_tinted(px, map_y(ts.hi), map_y(ts.lo), color);
                }
                canvas.draw_marker(px, map_y(ts.mean), color);
            }
            continue;
        }

        if n_ticks > (plot_w as usize) {
            // Wide recording: deterministic per-pixel-column min/max envelope so spikes never alias away.
            let mut prev_col: Option<(i32, i32)> = None;
            for col in 0..plot_w {
                let t0 = ((col as u128) * (n_ticks as u128) / (plot_w as u128)) as usize;
                let t1 = ((((col + 1) as u128) * (n_ticks as u128)) / (plot_w as u128)) as usize;
                let end = t1.max(t0 + 1).min(n_ticks);
                let mut col_lo = f64::INFINITY;
                let mut col_hi = f64::NEG_INFINITY;
                let mut mean_sum = 0.0_f64;
                let mut mean_n = 0_u64;
                for ts in pts[t0..end].iter().flatten() {
                    col_lo = min_f64(col_lo, ts.lo);
                    col_hi = max_f64(col_hi, ts.hi);
                    mean_sum += ts.mean;
                    mean_n += 1;
                }
                if mean_n == 0 {
                    prev_col = None;
                    continue;
                }
                let px = plot_x0 + col;
                let py_lo = map_y(col_lo);
                let py_hi = map_y(col_hi);
                let py_mean = map_y(mean_sum / (mean_n as f64));
                canvas.draw_vline_tinted(px, py_hi, py_lo, color);
                if let Some((lx, ly)) = prev_col {
                    canvas.draw_line(lx, ly, px, py_mean, color, dashed);
                } else {
                    canvas.set_px(px, py_mean, color);
                }
                prev_col = Some((px, py_mean));
            }
        } else {
            // Standard resolution: tinted min/max envelope for multi-sample channels + exact segments.
            let mut prev: Option<(i32, i32)> = None;
            for (t_idx, maybe_ts) in pts.iter().enumerate() {
                let Some(ts) = maybe_ts else {
                    prev = None;
                    continue;
                };
                let px = plot_x0
                    + ((t_idx as i64 * i64::from(plot_w - 1)) / ((n_ticks - 1) as i64)) as i32;
                let py = map_y(ts.mean);
                if ts.multi {
                    canvas.draw_vline_tinted(px, map_y(ts.hi), map_y(ts.lo), color);
                }
                if let Some((lx, ly)) = prev {
                    canvas.draw_line(lx, ly, px, py, color, dashed);
                } else {
                    canvas.draw_marker(px, py, color);
                }
                prev = Some((px, py));
            }
        }
    }

    // Crisp left/bottom axes drawn on top.
    canvas.draw_vline(plot_x0, plot_y0, plot_y1, AXIS_COLOR);
    canvas.draw_hline(plot_x0, plot_x1, plot_y1, AXIS_COLOR);

    let png = canvas.encode_png()?;
    Ok((
        png,
        PlotPngSummary {
            width,
            height,
            series: selected.len(),
            non_finite_samples,
            no_data: false,
        },
    ))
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
        '*' => [
            0b00000, 0b10101, 0b01110, 0b11111, 0b01110, 0b10101, 0b00000,
        ],
        '?' => [
            0b01110, 0b10001, 0b00001, 0b00110, 0b00100, 0b00000, 0b00100,
        ],
        _ => [
            0b11111, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b11111,
        ],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn decode_png_dims(bytes: &[u8]) -> (u32, u32, Vec<u8>) {
        assert!(bytes.starts_with(b"\x89PNG\r\n\x1a\n"));
        let decoder = png::Decoder::new(std::io::Cursor::new(bytes));
        let mut reader = decoder.read_info().expect("valid PNG header");
        let info = reader.info();
        let (w, h) = (info.width, info.height);
        let mut buf = vec![0u8; reader.output_buffer_size().expect("png buf size")];
        let out = reader.next_frame(&mut buf).expect("valid PNG frame");
        buf.truncate(out.buffer_size());
        (w, h, buf)
    }

    fn pane_has_series_pixel(
        rgba: &[u8],
        width: u32,
        x_range: std::ops::Range<i32>,
        y_range: std::ops::Range<i32>,
    ) -> bool {
        let w = width as usize;
        for y in y_range {
            for x in x_range.clone() {
                let off = ((y as usize) * w + (x as usize)) * 4;
                let px = [rgba[off], rgba[off + 1], rgba[off + 2], rgba[off + 3]];
                if px != BG_COLOR && px != PANE_COLOR && px != GRID_COLOR && px != AXIS_COLOR {
                    return true;
                }
            }
        }
        false
    }

    #[test]
    fn render_plot_png_is_byte_identical_and_handles_edge_cases() {
        // 1. Multi-series + multi-sample + NaN gap + deterministic repeat.
        let mut rec = Recording::new(&["a".into(), "b".into()], 1);
        rec.ticks = vec![
            vec![vec![1.0], vec![0.0, 2.0]],
            vec![vec![f32::NAN], vec![1.0, 3.0]],
            vec![vec![3.0], vec![2.0, 4.0]],
            vec![vec![2.0], vec![f32::INFINITY, 2.0]],
        ];
        let sel = select_fields(&rec, &[], Some(MAX_PLOT_SERIES)).unwrap();
        let (png_a, sum_a) = render_plot_png(&rec, &sel, 640, 360).unwrap();
        let (png_b, sum_b) = render_plot_png(&rec, &sel, 640, 360).unwrap();
        assert_eq!(png_a, png_b);
        assert_eq!(sum_a, sum_b);
        assert_eq!(sum_a.non_finite_samples, 2);
        assert!(!sum_a.no_data);
        let (w, h, _) = decode_png_dims(&png_a);
        assert_eq!((w, h), (640, 360));

        // 2. Empty recording -> explicit NO DATA chart (non-blank).
        let empty = Recording::new(&["x".into()], 1);
        let sel_e = select_fields(&empty, &[], Some(MAX_PLOT_SERIES)).unwrap();
        let (png_e, sum_e) = render_plot_png(&empty, &sel_e, 320, 200).unwrap();
        assert!(sum_e.no_data);
        let (ew, eh, _) = decode_png_dims(&png_e);
        assert_eq!((ew, eh), (320, 200));

        // 3. All-NaN recording -> explicit NO DATA with exact non_finite_samples count.
        let mut all_nan = Recording::new(&["nan_ch".into()], 1);
        all_nan.ticks = vec![
            vec![vec![f32::NAN]],
            vec![vec![f32::INFINITY]],
            vec![vec![f32::NEG_INFINITY]],
            vec![vec![f32::NAN]],
        ];
        let sel_n = select_fields(&all_nan, &[], Some(MAX_PLOT_SERIES)).unwrap();
        let (png_n, sum_n) = render_plot_png(&all_nan, &sel_n, 320, 200).unwrap();
        assert!(sum_n.no_data);
        assert_eq!(sum_n.non_finite_samples, 4);
        assert_eq!(decode_png_dims(&png_n).0, 320);

        // 4. Zero-channel recording -> explicit NO DATA without panic.
        let zero_ch = Recording::new(&[], 1);
        let sel_z = select_fields(&zero_ch, &[], Some(MAX_PLOT_SERIES)).unwrap();
        let (png_z, sum_z) = render_plot_png(&zero_ch, &sel_z, 320, 200).unwrap();
        assert!(sum_z.no_data);
        assert_eq!(sum_z.series, 0);
        assert_eq!(decode_png_dims(&png_z).1, 200);

        // 5. Flat constant single-tick recording -> no div-by-zero.
        let mut one = Recording::new(&["flat".into()], 10);
        one.ticks = vec![vec![vec![42.0]]];
        let sel_o = select_fields(&one, &[], Some(MAX_PLOT_SERIES)).unwrap();
        let (png_o, sum_o) = render_plot_png(&one, &sel_o, 400, 240).unwrap();
        assert!(!sum_o.no_data);
        let (ow, oh, _) = decode_png_dims(&png_o);
        assert_eq!((ow, oh), (400, 240));

        // 6. Wide recording (ticks > width) preserves single-tick spike STRICTLY inside plot pane,
        //    verified against an all-zero negative control in the exact same interior sub-rect.
        let (px0, py0, px1, _py1, _, _) = compute_plot_layout(400, 240, 1);
        let mut wide = Recording::new(&["spike".into()], 1);
        wide.ticks = (0..2000)
            .map(|t| vec![vec![if t == 1000 { 100.0 } else { 0.0 }]])
            .collect();
        let sel_w = select_fields(&wide, &[], Some(MAX_PLOT_SERIES)).unwrap();
        let (png_w, sum_w) = render_plot_png(&wide, &sel_w, 400, 240).unwrap();
        assert!(!sum_w.no_data);
        let (_, _, rgba_w) = decode_png_dims(&png_w);

        let mut flat_zero = Recording::new(&["spike".into()], 1);
        flat_zero.ticks = vec![vec![vec![0.0]]; 2000];
        let (png_ctrl, _) = render_plot_png(&flat_zero, &sel_w, 400, 240).unwrap();
        let (_, _, rgba_ctrl) = decode_png_dims(&png_ctrl);

        assert!(
            pane_has_series_pixel(&rgba_w, 400, (px0 + 1)..px1, (py0 + 1)..(py0 + 25)),
            "wide recording spike must draw inside upper plot pane interior"
        );
        assert!(
            !pane_has_series_pixel(&rgba_ctrl, 400, (px0 + 1)..px1, (py0 + 1)..(py0 + 25)),
            "negative control all-zero recording must not light upper plot pane interior"
        );

        // 7. 16 series at minimum 320x200 keeps all legend rows above plot_y0 and draws dashed series 8..16.
        let ch16: Vec<String> = (0..16).map(|i| format!("series_{i}")).collect();
        let mut rec16 = Recording::new(&ch16, 1);
        rec16.ticks = (0..12)
            .map(|t| (0..16).map(|s| vec![(t + s) as f32]).collect())
            .collect();
        let sel16 = select_fields(&rec16, &[], Some(MAX_PLOT_SERIES)).unwrap();
        let (p16_x0, p16_y0, p16_x1, p16_y1, _, drawn_lines) = compute_plot_layout(320, 200, 16);
        assert!(22 + ((drawn_lines as i32) - 1) * 12 + 7 < p16_y0);
        assert!(p16_y1 - p16_y0 >= 96);
        let (png16, sum16) = render_plot_png(&rec16, &sel16, 320, 200).unwrap();
        assert_eq!(sum16.series, 16);
        let (_, _, rgba16) = decode_png_dims(&png16);
        assert!(pane_has_series_pixel(
            &rgba16,
            320,
            (p16_x0 + 1)..p16_x1,
            (p16_y0 + 1)..p16_y1
        ));

        // 8. Extreme [-f32::MAX, f32::MAX] range + from_tick near u64::MAX renders cleanly without panic.
        let mut ext = Recording::new(&["ext".into()], u64::MAX - 5);
        ext.ticks = vec![vec![vec![-f32::MAX]], vec![vec![0.0]], vec![vec![f32::MAX]]];
        let sel_ext = select_fields(&ext, &[], Some(MAX_PLOT_SERIES)).unwrap();
        let (png_ext, sum_ext) = render_plot_png(&ext, &sel_ext, 320, 200).unwrap();
        assert!(!sum_ext.no_data);
        assert_eq!(decode_png_dims(&png_ext).0, 320);
    }

    #[test]
    fn nice_step_and_format_axis_num_handle_extremes() {
        assert_eq!(format_axis_num(-0.0, 1.0), "0");
        assert_eq!(format_axis_num(0.0, 1.0), "0");
        // Fine-range ticks must not collapse to identical "1" labels.
        assert_ne!(
            format_axis_num(1.000_000_05, 1e-7),
            format_axis_num(1.000_000_25, 1e-7)
        );
        assert!(nice_step(10.0, 5) > 0.0);
        assert!(nice_step(1e-9, 5) > 0.0);
        assert!(nice_step(1e9, 5) > 0.0);
        assert!(nice_step(1e308, 5).is_finite());
        assert!(nice_step(1e-308, 5) > 0.0);
        assert_eq!(nice_step(f64::NAN, 5), 1.0);
    }
}
