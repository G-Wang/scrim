//! Caller-supplied, zero-font-parser single-channel (`R8`) glyph atlas and
//! per-glyph metrics (`GlyphAtlas`, `GlyphAtlasDesc`, `GlyphMetrics`) for `scrim-ui`.
//!
//! Keeps font licensing, baking, and glyph coverage entirely under caller
//! control with zero OS font discovery, zero runtime font parsers, zero
//! `HashMap`/`HashSet`, and bit-exact cross-architecture (`x86_64 == arm64`)
//! layout, wrapping, rasterization, and `SUID` checkpoint validation.

use scrim_core::Error;
use scrim_math::dmath;
use scrim_math::hash::Fnv1a64;
use std::collections::BTreeMap;

use crate::{canon_f32, ui_err};

/// Maximum width or height (texels) of an authored [`GlyphAtlas`].
pub const MAX_FONT_ATLAS_DIM: u32 = 4096;
/// Maximum single-channel `R8` pixel buffer length (`2 MiB`) for an authored
/// [`GlyphAtlas`]. Combined with at most `MAX_FONT_GLYPHS * 40` B + `MAX_FONT_CMAP_ENTRIES * 8` B
/// (`~1.125 MiB`), a max-budget `GlyphAtlas` encodes to `<= 3.125 MiB`, keeping worst-case
/// `SUID` v2 snapshots strictly within `MAX_SNAPSHOT_BYTES` (`40 MiB`).
pub const MAX_FONT_ATLAS_BYTES: usize = 2 * 1024 * 1024;
/// Maximum distinct glyphs in a single [`GlyphAtlas`].
pub const MAX_FONT_GLYPHS: usize = 16_384;
/// Maximum `char -> glyph_id` character map entries in a single [`GlyphAtlas`].
pub const MAX_FONT_CMAP_ENTRIES: usize = 65_536;
/// Reserved font revision identifying the built-in 5×7 monochrome ASCII face.
pub const BUILTIN_FONT_REVISION: u64 = 0;
/// Reserved font content hash identifying the built-in 5×7 monochrome ASCII face.
pub const BUILTIN_FONT_HASH: u64 = 0;

/// Per-glyph metrics and atlas coverage rectangle for an authored [`GlyphAtlas`].
///
/// All metric lengths (`advance_px`, `bearing_x_px`, `bearing_y_px`, `width_px`,
/// `height_px`) are in unscaled (`1.0x`) logical UI pixels and scale linearly by
/// `effective_scale = (widget_scale as f32) * atlas.base_scale()`.
///
/// # Layout Box vs. Ink Box Contract
/// - Vertical placement uses standard typographic baseline coordinates:
///   `quad_y = line_top + (atlas.baseline_px() - glyph.bearing_y_px) * effective_scale`.
/// - Horizontal layout allocates the pen/right-ink extent (`[0, measure_str_width]`),
///   and vertical layout allocates `[0, line_height_px * effective_scale]` per line
///   (splitting explicit newlines on `'\n'`).
/// - Glyphs with negative `bearing_x_px` or vertical ink extending outside
///   `[0, line_height_px]` (`baseline_px - bearing_y_px < 0` or
///   `baseline_px - bearing_y_px + height_px > line_height_px`) draw ink outside
///   the em-box; [`crate::evaluate_qa`] flags any such overflow under `W-UI-CLIP`
///   and `W-UI-BOUNDS` so callers can add padding or widen `line_height_px`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GlyphMetrics {
    /// Stable caller-assigned glyph ID (unique within a [`GlyphAtlas`]).
    pub id: u32,
    /// Coverage rectangle `[x, y, w, h]` in atlas `R8` texels (`x + w <= width`, `y + h <= height`).
    /// Set `w == 0` or `h == 0` (together with `width_px == 0.0` / `height_px == 0.0`) for
    /// non-rendering whitespace glyphs such as `' '`.
    pub atlas_rect: [u32; 4],
    /// Horizontal pen advance in unscaled logical pixels (`[0.0..=1024.0]`).
    pub advance_px: f32,
    /// Horizontal offset from the pen cursor to the glyph quad left edge (`[-1024.0..=1024.0]`).
    pub bearing_x_px: f32,
    /// Vertical offset from the line baseline **upward** to the glyph quad top edge (`[-1024.0..=1024.0]`).
    pub bearing_y_px: f32,
    /// Rendered quad width in unscaled logical pixels (`[0.0..=1024.0]`).
    pub width_px: f32,
    /// Rendered quad height in unscaled logical pixels (`[0.0..=1024.0]`).
    pub height_px: f32,
}

impl GlyphMetrics {
    /// Convenience constructor for 1:1 texel-to-logical-pixel glyphs where
    /// `width_px == atlas_rect[2] as f32` and `height_px == atlas_rect[3] as f32`.
    #[inline]
    pub const fn from_atlas_rect(
        id: u32,
        atlas_rect: [u32; 4],
        advance_px: f32,
        bearing_x_px: f32,
        bearing_y_px: f32,
    ) -> Self {
        Self {
            id,
            atlas_rect,
            advance_px,
            bearing_x_px,
            bearing_y_px,
            width_px: atlas_rect[2] as f32,
            height_px: atlas_rect[3] as f32,
        }
    }

    /// Convenience constructor for an invisible whitespace glyph with advance `advance_px`.
    #[inline]
    pub const fn space(id: u32, advance_px: f32) -> Self {
        Self {
            id,
            atlas_rect: [0, 0, 0, 0],
            advance_px,
            bearing_x_px: 0.0,
            bearing_y_px: 0.0,
            width_px: 0.0,
            height_px: 0.0,
        }
    }

    /// Returns `true` when this glyph emits a non-empty coverage quad.
    #[inline]
    pub fn is_drawable(&self) -> bool {
        self.width_px > 0.0
            && self.height_px > 0.0
            && self.atlas_rect[2] > 0
            && self.atlas_rect[3] > 0
    }

    fn canonicalize(&mut self) {
        self.advance_px = canon_f32(self.advance_px);
        self.bearing_x_px = canon_f32(self.bearing_x_px);
        self.bearing_y_px = canon_f32(self.bearing_y_px);
        self.width_px = canon_f32(self.width_px);
        self.height_px = canon_f32(self.height_px);
    }

    fn validate(&self, atlas_w: u32, atlas_h: u32) -> Result<(), Error> {
        let [rx, ry, rw, rh] = self.atlas_rect;
        let rx_end = rx
            .checked_add(rw)
            .ok_or_else(|| ui_err(format!("glyph {} atlas_rect x+w overflow", self.id)))?;
        let ry_end = ry
            .checked_add(rh)
            .ok_or_else(|| ui_err(format!("glyph {} atlas_rect y+h overflow", self.id)))?;
        if rx_end > atlas_w || ry_end > atlas_h {
            return Err(ui_err(format!(
                "glyph {} atlas_rect [{rx}, {ry}, {rw}, {rh}] exceeds atlas {atlas_w}x{atlas_h}",
                self.id
            )));
        }
        if !self.advance_px.is_finite() || self.advance_px < 0.0 || self.advance_px > 1024.0 {
            return Err(ui_err(format!(
                "glyph {} advance_px ({}) out of range [0.0..=1024.0]",
                self.id, self.advance_px
            )));
        }
        if !self.bearing_x_px.is_finite() || self.bearing_x_px.abs() > 1024.0 {
            return Err(ui_err(format!(
                "glyph {} bearing_x_px ({}) out of range [-1024.0..=1024.0]",
                self.id, self.bearing_x_px
            )));
        }
        if !self.bearing_y_px.is_finite() || self.bearing_y_px.abs() > 1024.0 {
            return Err(ui_err(format!(
                "glyph {} bearing_y_px ({}) out of range [-1024.0..=1024.0]",
                self.id, self.bearing_y_px
            )));
        }
        if !self.width_px.is_finite() || self.width_px < 0.0 || self.width_px > 1024.0 {
            return Err(ui_err(format!(
                "glyph {} width_px ({}) out of range [0.0..=1024.0]",
                self.id, self.width_px
            )));
        }
        if !self.height_px.is_finite() || self.height_px < 0.0 || self.height_px > 1024.0 {
            return Err(ui_err(format!(
                "glyph {} height_px ({}) out of range [0.0..=1024.0]",
                self.id, self.height_px
            )));
        }
        if self.width_px > 0.0 && self.height_px > 0.0 && (rw == 0 || rh == 0) {
            return Err(ui_err(format!(
                "glyph {} has nonzero logical size {}x{} with empty atlas_rect [{rx}, {ry}, {rw}, {rh}]",
                self.id, self.width_px, self.height_px
            )));
        }
        Ok(())
    }
}

/// Validated glyph record stored inside a [`GlyphAtlas`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GlyphEntry {
    /// Canonical per-glyph metrics.
    pub metrics: GlyphMetrics,
    /// Precomputed normalized `[u0, v0, u1, v1]` UV coordinates in the `R8` atlas
    /// (`[0.0; 4]` when `atlas_rect` has zero area).
    pub uv: [f32; 4],
}

/// Input descriptor for constructing a validated [`GlyphAtlas`].
#[derive(Clone, Debug, PartialEq)]
pub struct GlyphAtlasDesc {
    /// Atlas width in texels (`1..=MAX_FONT_ATLAS_DIM`).
    pub width: u32,
    /// Atlas height in texels (`1..=MAX_FONT_ATLAS_DIM`).
    pub height: u32,
    /// Row-major single-channel `R8` coverage bytes (`0..=255`), length `width * height`.
    pub bytes: Vec<u8>,
    /// Unscaled line height in logical UI pixels (`(0.0..=1024.0]`).
    pub line_height_px: f32,
    /// Unscaled distance from top of line box down to the typographic baseline (`[0.0..=line_height_px]`).
    pub baseline_px: f32,
    /// Base scale multiplier (`(0.0..=16.0]`, default `1.0`). Non-integer values (e.g. `0.75`,
    /// `1.25`, `1.5`) scale layout, wrapping, focus bounds, and rasterized quads identically.
    pub base_scale: f32,
    /// Caller-assigned face revision (`>= 1`; `0` is reserved for the built-in 5×7 font).
    pub revision: u64,
    /// Stable glyph ID used when a character is missing from `cmap`.
    pub fallback_glyph_id: u32,
    /// Per-glyph metrics table (non-empty, unique `id`s, valid atlas rects).
    pub glyphs: Vec<GlyphMetrics>,
    /// Deterministic `char -> glyph_id` character map (every target `glyph_id` must exist in `glyphs`).
    pub cmap: BTreeMap<char, u32>,
}

/// Validated, deterministic, caller-supplied single-channel (`R8`) glyph atlas
/// with per-glyph metrics, stable glyph IDs, explicit fallback glyph, non-integer
/// base scale support, and canonical `(revision, content_hash)` identity.
#[derive(Clone, Debug)]
pub struct GlyphAtlas {
    width: u32,
    height: u32,
    bytes: Vec<u8>,
    line_height_px: f32,
    baseline_px: f32,
    base_scale: f32,
    revision: u64,
    content_hash: u64,
    fallback_slot: u32,
    glyphs: Vec<GlyphEntry>,
    cmap: BTreeMap<char, u32>,
}

impl PartialEq for GlyphAtlas {
    fn eq(&self, other: &Self) -> bool {
        self.width == other.width
            && self.height == other.height
            && self.line_height_px.to_bits() == other.line_height_px.to_bits()
            && self.baseline_px.to_bits() == other.baseline_px.to_bits()
            && self.base_scale.to_bits() == other.base_scale.to_bits()
            && self.revision == other.revision
            && self.content_hash == other.content_hash
            && self.fallback_slot == other.fallback_slot
            && self.glyphs == other.glyphs
            && self.cmap == other.cmap
            && self.bytes == other.bytes
    }
}

impl GlyphAtlas {
    /// Validates and constructs a deterministic [`GlyphAtlas`] from `desc`.
    pub fn new(desc: GlyphAtlasDesc) -> Result<Self, Error> {
        if desc.revision == BUILTIN_FONT_REVISION {
            return Err(ui_err(
                "GlyphAtlas revision must be >= 1 (0 is reserved for the built-in 5x7 font)",
            ));
        }
        let expected_len = check_font_atlas_dims(desc.width, desc.height)?;
        if desc.bytes.len() != expected_len {
            return Err(ui_err(format!(
                "GlyphAtlas bytes length {} != expected {expected_len} ({}x{})",
                desc.bytes.len(),
                desc.width,
                desc.height
            )));
        }

        let line_height_px = canon_f32(desc.line_height_px);
        if !line_height_px.is_finite() || line_height_px <= 0.0 || line_height_px > 1024.0 {
            return Err(ui_err(format!(
                "GlyphAtlas line_height_px ({line_height_px}) out of range (0.0..=1024.0]"
            )));
        }
        let baseline_px = canon_f32(desc.baseline_px);
        if !baseline_px.is_finite() || baseline_px < 0.0 || baseline_px > line_height_px {
            return Err(ui_err(format!(
                "GlyphAtlas baseline_px ({baseline_px}) out of range [0.0..={line_height_px}]"
            )));
        }
        let base_scale = canon_f32(desc.base_scale);
        if !base_scale.is_finite() || base_scale <= 0.0 || base_scale > 16.0 {
            return Err(ui_err(format!(
                "GlyphAtlas base_scale ({base_scale}) out of range (0.0..=16.0]"
            )));
        }

        if desc.glyphs.is_empty() || desc.glyphs.len() > MAX_FONT_GLYPHS {
            return Err(ui_err(format!(
                "GlyphAtlas glyph count {} out of range 1..={MAX_FONT_GLYPHS}",
                desc.glyphs.len()
            )));
        }
        if desc.cmap.len() > MAX_FONT_CMAP_ENTRIES {
            return Err(ui_err(format!(
                "GlyphAtlas cmap count {} exceeds MAX_FONT_CMAP_ENTRIES ({MAX_FONT_CMAP_ENTRIES})",
                desc.cmap.len()
            )));
        }

        let mut sorted_metrics = desc.glyphs;
        for m in &mut sorted_metrics {
            m.canonicalize();
            m.validate(desc.width, desc.height)?;
        }
        sorted_metrics.sort_by_key(|m| m.id);
        for w in sorted_metrics.windows(2) {
            if w[0].id == w[1].id {
                return Err(ui_err(format!(
                    "GlyphAtlas contains duplicate glyph id {}",
                    w[0].id
                )));
            }
        }

        let inv_w = 1.0_f32 / (desc.width as f32);
        let inv_h = 1.0_f32 / (desc.height as f32);
        let glyphs: Vec<GlyphEntry> = sorted_metrics
            .into_iter()
            .map(|metrics| {
                let [rx, ry, rw, rh] = metrics.atlas_rect;
                let uv = if rw > 0 && rh > 0 {
                    [
                        canon_f32((rx as f32) * inv_w),
                        canon_f32((ry as f32) * inv_h),
                        canon_f32(((rx + rw) as f32) * inv_w),
                        canon_f32(((ry + rh) as f32) * inv_h),
                    ]
                } else {
                    [0.0; 4]
                };
                GlyphEntry { metrics, uv }
            })
            .collect();

        let lookup_slot = |gid: u32| -> Option<u32> {
            glyphs
                .binary_search_by_key(&gid, |e| e.metrics.id)
                .ok()
                .map(|i| i as u32)
        };

        let fallback_slot = lookup_slot(desc.fallback_glyph_id).ok_or_else(|| {
            ui_err(format!(
                "GlyphAtlas fallback_glyph_id {} not found in glyphs table",
                desc.fallback_glyph_id
            ))
        })?;

        let mut cmap = BTreeMap::new();
        for (ch, gid) in desc.cmap {
            let slot = lookup_slot(gid).ok_or_else(|| {
                ui_err(format!(
                    "GlyphAtlas cmap entry U+{:04X} references unknown glyph id {gid}",
                    ch as u32
                ))
            })?;
            cmap.insert(ch, slot);
        }

        let content_hash = compute_content_hash(
            desc.width,
            desc.height,
            line_height_px,
            baseline_px,
            base_scale,
            desc.fallback_glyph_id,
            &glyphs,
            &cmap,
            &desc.bytes,
        );

        Ok(Self {
            width: desc.width,
            height: desc.height,
            bytes: desc.bytes,
            line_height_px,
            baseline_px,
            base_scale,
            revision: desc.revision,
            content_hash,
            fallback_slot,
            glyphs,
            cmap,
        })
    }

    /// Clones this atlas with a new `base_scale` and `revision` (recomputing `content_hash`).
    pub fn with_base_scale(&self, base_scale: f32, revision: u64) -> Result<Self, Error> {
        let cmap: BTreeMap<char, u32> = self
            .cmap
            .iter()
            .map(|(&ch, &slot)| (ch, self.glyphs[slot as usize].metrics.id))
            .collect();
        Self::new(GlyphAtlasDesc {
            width: self.width,
            height: self.height,
            bytes: self.bytes.clone(),
            line_height_px: self.line_height_px,
            baseline_px: self.baseline_px,
            base_scale,
            revision,
            fallback_glyph_id: self.fallback_glyph_id(),
            glyphs: self.glyphs.iter().map(|e| e.metrics).collect(),
            cmap,
        })
    }

    #[inline]
    pub const fn width(&self) -> u32 {
        self.width
    }

    #[inline]
    pub const fn height(&self) -> u32 {
        self.height
    }

    /// Row-major `R8` coverage bytes (`width * height`).
    #[inline]
    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }

    #[inline]
    pub const fn line_height_px(&self) -> f32 {
        self.line_height_px
    }

    #[inline]
    pub const fn baseline_px(&self) -> f32 {
        self.baseline_px
    }

    #[inline]
    pub const fn base_scale(&self) -> f32 {
        self.base_scale
    }

    #[inline]
    pub const fn revision(&self) -> u64 {
        self.revision
    }

    /// Deterministic content hash of all metrics, character mappings, and `R8` pixel bytes
    /// (independent of input glyph slice order and `revision`).
    #[inline]
    pub const fn content_hash(&self) -> u64 {
        self.content_hash
    }

    #[inline]
    pub const fn fallback_slot(&self) -> u32 {
        self.fallback_slot
    }

    #[inline]
    pub fn fallback_glyph_id(&self) -> u32 {
        self.glyphs[self.fallback_slot as usize].metrics.id
    }

    /// Dense sorted glyph entries (ordered strictly by `metrics.id`).
    #[inline]
    pub fn glyphs(&self) -> &[GlyphEntry] {
        &self.glyphs
    }

    /// Returns the number of explicit `char -> glyph` mappings in `cmap`.
    #[inline]
    pub fn cmap_len(&self) -> usize {
        self.cmap.len()
    }

    /// Iterates `(char, glyph_id)` pairs in strictly ascending codepoint order.
    pub fn cmap_entries(&self) -> impl Iterator<Item = (char, u32)> + '_ {
        self.cmap
            .iter()
            .map(|(&ch, &slot)| (ch, self.glyphs[slot as usize].metrics.id))
    }

    /// Resolves `ch` to its dense glyph slot (falling back to `fallback_slot()` when unmapped).
    #[inline]
    pub fn glyph_slot(&self, ch: char) -> u32 {
        self.cmap.get(&ch).copied().unwrap_or(self.fallback_slot)
    }

    /// Resolves `ch` to its stable caller-assigned glyph ID (or `fallback_glyph_id()` when unmapped).
    #[inline]
    pub fn glyph_id(&self, ch: char) -> u32 {
        self.glyphs[self.glyph_slot(ch) as usize].metrics.id
    }

    /// Resolves `ch` to its validated [`GlyphEntry`] (metrics + precomputed UVs).
    #[inline]
    pub fn glyph_entry(&self, ch: char) -> &GlyphEntry {
        &self.glyphs[self.glyph_slot(ch) as usize]
    }

    /// Resolves `ch` to its [`GlyphMetrics`] (or fallback metrics when unmapped).
    #[inline]
    pub fn glyph_metrics(&self, ch: char) -> &GlyphMetrics {
        &self.glyph_entry(ch).metrics
    }

    /// Looks up a glyph entry directly by dense `slot` (`UiQuad::param0 as usize`).
    #[inline]
    pub fn glyph_by_slot(&self, slot: usize) -> Option<&GlyphEntry> {
        self.glyphs.get(slot)
    }

    /// Advances `(pen, max_extent)` by a single character using the exact left-to-right
    /// floating-point order shared across wrapping, measurement, and quad emission.
    #[inline]
    pub(crate) fn step_char_extent(
        &self,
        mut pen: f32,
        mut max_extent: f32,
        has_prev: bool,
        ch: char,
        scale: f32,
        letter_gap_px: f32,
    ) -> (f32, f32) {
        if has_prev {
            pen += letter_gap_px;
        }
        let m = self.glyph_metrics(ch);
        if m.is_drawable() {
            let vis_right = (pen + m.bearing_x_px * scale) + m.width_px * scale;
            max_extent = dmath::max(max_extent, vis_right);
        }
        pen += m.advance_px * scale;
        max_extent = dmath::max(max_extent, pen);
        (pen, max_extent)
    }

    /// Measures the exact single-line width of `s` at effective scale `scale` and `letter_gap_px`.
    pub fn measure_str_width(&self, s: &str, scale: f32, letter_gap_px: f32) -> f32 {
        let mut pen = 0.0_f32;
        let mut max_ext = 0.0_f32;
        for (i, ch) in s.chars().enumerate() {
            (pen, max_ext) = self.step_char_extent(pen, max_ext, i > 0, ch, scale, letter_gap_px);
        }
        canon_f32(max_ext)
    }
}

pub(crate) fn check_font_atlas_dims(width: u32, height: u32) -> Result<usize, Error> {
    if width == 0 || height == 0 || width > MAX_FONT_ATLAS_DIM || height > MAX_FONT_ATLAS_DIM {
        return Err(ui_err(format!(
            "GlyphAtlas dimensions {width}x{height} out of range 1..={MAX_FONT_ATLAS_DIM}"
        )));
    }
    let len = (width as usize)
        .checked_mul(height as usize)
        .ok_or_else(|| ui_err("GlyphAtlas pixel count overflow"))?;
    if len > MAX_FONT_ATLAS_BYTES {
        return Err(ui_err(format!(
            "GlyphAtlas byte size {len} exceeds MAX_FONT_ATLAS_BYTES ({MAX_FONT_ATLAS_BYTES})"
        )));
    }
    Ok(len)
}

#[allow(clippy::too_many_arguments)]
fn compute_content_hash(
    width: u32,
    height: u32,
    line_height_px: f32,
    baseline_px: f32,
    base_scale: f32,
    fallback_glyph_id: u32,
    glyphs: &[GlyphEntry],
    cmap: &BTreeMap<char, u32>,
    bytes: &[u8],
) -> u64 {
    let mut h = Fnv1a64::new();
    h.write_str("scrim-ui-glyph-atlas-v1");
    h.write_u32(width);
    h.write_u32(height);
    h.write_f32(line_height_px);
    h.write_f32(baseline_px);
    h.write_f32(base_scale);
    h.write_u32(fallback_glyph_id);
    h.write_u64(glyphs.len() as u64);
    for entry in glyphs {
        let m = entry.metrics;
        h.write_u32(m.id);
        for v in m.atlas_rect {
            h.write_u32(v);
        }
        h.write_f32(m.advance_px);
        h.write_f32(m.bearing_x_px);
        h.write_f32(m.bearing_y_px);
        h.write_f32(m.width_px);
        h.write_f32(m.height_px);
    }
    h.write_u64(cmap.len() as u64);
    for (&ch, &slot) in cmap {
        h.write_u32(ch as u32);
        h.write_u32(glyphs[slot as usize].metrics.id);
    }
    h.write_u64(bytes.len() as u64);
    h.write_bytes(bytes);
    h.finish()
}
