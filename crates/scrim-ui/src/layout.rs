//! Deterministic dirty-flag UI layout, zero-allocation steady-state text-wrap
//! cache, focus/scroll state, and GPU-ready display-list paint pass (`UiEngine`).

use scrim_core::Error;
use scrim_math::dmath;
use scrim_math::hash::Fnv1a64;
use std::collections::BTreeMap;

use crate::display::{QuadKind, TextureRef, UiDisplayList, UiQuad};
use crate::font::{BUILTIN_FONT_HASH, BUILTIN_FONT_REVISION, GlyphAtlas};
use crate::font5x7::{FontAtlas, GLYPH_H, GLYPH_W, bake_r8_atlas, glyph_index};
use crate::raster::{UiImage, UiRasterStats, rasterize_rgba8_with_font};
use crate::theme::UiTheme;
use crate::tree::{
    Align, Justify, Layout, MAX_TEXT_BYTES, MAX_UI_NODES, NodeId, SizeSpec, UiAssets, UiCanvasBuf,
    UiImageBuf, UiNode, UiRect, UiTree, WidgetKind,
};
use crate::{canon_f32, ui_err};

/// Dirty bit: tree topology, layout mode, visibility, tab order, or theme changed.
pub const DIRTY_TREE: u8 = 1 << 0;
/// Dirty bit: node dimensions, text, padding, gap, viewport, or scroll content changed.
pub const DIRTY_LAYOUT: u8 = 1 << 1;
/// Dirty bit: visual state (focus/hover/active/value/color/scroll offset/canvas pixels) changed.
pub const DIRTY_PAINT: u8 = 1 << 2;
/// Convenience mask for all dirty flags.
pub const DIRTY_ALL: u8 = DIRTY_TREE | DIRTY_LAYOUT | DIRTY_PAINT;

/// Maximum cached text-wrap entries in [`TextWrapCache`].
pub const MAX_WRAP_CACHE_ENTRIES: usize = 1024;
/// Maximum line spans `(byte_start, byte_end)` retained in [`TextWrapCache`].
///
/// Sized strictly above `MAX_TEXT_BYTES + 1` (`16_385`) so any single valid `UiNode`
/// text string fits untruncated inside a freshly reset span arena.
pub const MAX_WRAP_SPANS: usize = 32_768;
const _: () = assert!(MAX_WRAP_SPANS > MAX_TEXT_BYTES + 1);

/// Cache key identifying a word-wrapped text measurement.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct WrapKey {
    pub text_hash: u64,
    pub max_width_bits: u32,
    pub scale: u8,
    /// Canonical `f32` bits of the effective text scale (supports non-integer scales).
    pub scale_bits: u32,
    /// Active font revision (`0` = built-in 5×7 face; `>= 1` = authored [`GlyphAtlas`]).
    pub font_revision: u64,
    /// Active font content hash (`0` = built-in 5×7 face; `GlyphAtlas::content_hash()` otherwise).
    pub font_hash: u64,
}

/// Entry pointing into [`TextWrapCache`] line spans.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WrapEntry {
    pub arena_start: u32,
    pub arena_len: u32,
    pub max_line_w_bits: u32,
    pub last_use: u64,
}

/// Deterministic bounded word-wrap cache with flat `(start, end)` span arena.
#[derive(Clone, Debug, Default)]
pub struct TextWrapCache {
    pub(crate) entries: BTreeMap<WrapKey, WrapEntry>,
    pub(crate) line_spans: Vec<(u32, u32)>,
    pub(crate) clock: u64,
    pub hits: u64,
    pub misses: u64,
}

impl TextWrapCache {
    pub fn with_capacity() -> Self {
        Self {
            entries: BTreeMap::new(),
            line_spans: Vec::with_capacity(256),
            clock: 0,
            hits: 0,
            misses: 0,
        }
    }

    pub fn clear(&mut self) {
        self.entries.clear();
        self.line_spans.clear();
        self.clock = 0;
    }

    /// Computes or retrieves wrapped line byte spans `(start, end)` for `text` inside `max_width`
    /// using the built-in 5×7 monochrome ASCII face.
    /// Returns `(slice_start, slice_len, max_line_width_px)` with ZERO allocations on cache hit.
    ///
    /// Guarantees cache-occupancy independence (critical for `Sim::snapshot()` / `Sim::restore()`
    /// determinism): if the remaining span arena cannot fit `text`, the arena resets and recomputes
    /// from index `0`, and spans truncated even from an empty arena are never cached.
    ///
    /// Returned `(slice_start, slice_len)` indices into `self.spans()` remain valid only until a
    /// subsequent `wrap_lines` / `wrap_lines_with_font` call (which may reset the shared arena).
    /// Direct callers exceeding `MAX_WRAP_SPANS` lines receive `slice_len == MAX_WRAP_SPANS`
    /// uncached while `max_line_width_px` still reflects the full text.
    pub fn wrap_lines(
        &mut self,
        text: &str,
        max_width: f32,
        scale: u8,
        letter_gap_px: f32,
        wrap: bool,
    ) -> (usize, usize, f32) {
        let clamped_max = if wrap && max_width.is_finite() && max_width > 0.0 {
            canon_f32(max_width)
        } else {
            f32::INFINITY
        };
        let mut h = Fnv1a64::new();
        h.write_u8(u8::from(wrap));
        h.write_f32(canon_f32(letter_gap_px));
        h.write_bytes(text.as_bytes());
        let key = WrapKey {
            text_hash: h.finish(),
            max_width_bits: clamped_max.to_bits(),
            scale,
            scale_bits: canon_f32(scale as f32).to_bits(),
            font_revision: BUILTIN_FONT_REVISION,
            font_hash: BUILTIN_FONT_HASH,
        };

        self.clock = self.clock.saturating_add(1);
        if let Some(entry) = self.entries.get_mut(&key) {
            entry.last_use = self.clock;
            self.hits = self.hits.saturating_add(1);
            return (
                entry.arena_start as usize,
                entry.arena_len as usize,
                f32::from_bits(entry.max_line_w_bits),
            );
        }

        self.misses = self.misses.saturating_add(1);
        if self.entries.len() >= MAX_WRAP_CACHE_ENTRIES || self.line_spans.len() >= MAX_WRAP_SPANS {
            // Deterministic full arena reset to guarantee bounded memory and compact spans.
            self.entries.clear();
            self.line_spans.clear();
        }

        let glyph_w = (GLYPH_W as f32) * (scale as f32);
        let adv = glyph_w + letter_gap_px;
        let mut start_idx = self.line_spans.len();
        let (mut max_line_w, mut truncated) = compute_wrapped_spans(
            text,
            clamped_max,
            glyph_w,
            adv,
            start_idx > 0,
            &mut self.line_spans,
        );
        if truncated && start_idx > 0 {
            self.entries.clear();
            self.line_spans.clear();
            start_idx = 0;
            (max_line_w, truncated) =
                compute_wrapped_spans(text, clamped_max, glyph_w, adv, false, &mut self.line_spans);
        }
        let span_len = self.line_spans.len() - start_idx;
        let max_line_w = canon_f32(max_line_w);
        if !truncated {
            let entry = WrapEntry {
                arena_start: start_idx as u32,
                arena_len: span_len as u32,
                max_line_w_bits: max_line_w.to_bits(),
                last_use: self.clock,
            };
            self.entries.insert(key, entry);
        }
        (start_idx, span_len, max_line_w)
    }

    /// Computes or retrieves wrapped line byte spans `(start, end)` for `text` inside `max_width`
    /// using an authored [`GlyphAtlas`] at an arbitrary positive finite `scale` (including
    /// non-integer scales such as `0.75`, `1.25`, or `1.5`).
    ///
    /// When `wrap` is `false` or `max_width` is non-positive / non-finite (e.g. `0.0`, `NaN`, or
    /// `INFINITY` during `Auto`-width measurement), wrapping is disabled and only explicit `'\n'`
    /// newlines split lines. Cache keys include `(font.revision(), font.content_hash(), scale)`
    /// so swapping atlases on a warm cache immediately invalidates stale widths and line breaks.
    /// Returns `(slice_start, slice_len, max_line_width_px)` with ZERO allocations on cache hit.
    ///
    /// Guarantees cache-occupancy independence: if the remaining span arena cannot fit `text`, the
    /// arena resets and recomputes from index `0`, and spans truncated even from an empty arena
    /// are never cached. Returned `(slice_start, slice_len)` indices into `self.spans()` remain
    /// valid only until a subsequent `wrap_lines` / `wrap_lines_with_font` call (which may reset
    /// the shared arena). Direct callers exceeding `MAX_WRAP_SPANS` lines receive
    /// `slice_len == MAX_WRAP_SPANS` uncached while `max_line_width_px` still reflects the full
    /// text.
    pub fn wrap_lines_with_font(
        &mut self,
        text: &str,
        max_width: f32,
        scale: f32,
        letter_gap_px: f32,
        wrap: bool,
        font: &GlyphAtlas,
    ) -> Result<(usize, usize, f32), Error> {
        let scale = canon_f32(scale);
        if !scale.is_finite() || scale <= 0.0 || scale > 256.0 {
            return Err(ui_err(format!(
                "wrap_lines_with_font scale ({scale}) out of range (0.0..=256.0]"
            )));
        }
        let letter_gap_px = canon_f32(letter_gap_px);
        if !letter_gap_px.is_finite() || letter_gap_px < 0.0 || letter_gap_px > 256.0 {
            return Err(ui_err(format!(
                "wrap_lines_with_font letter_gap_px ({letter_gap_px}) out of range [0.0..=256.0]"
            )));
        }

        let clamped_max = if wrap && max_width.is_finite() && max_width > 0.0 {
            canon_f32(max_width)
        } else {
            f32::INFINITY
        };
        let mut h = Fnv1a64::new();
        h.write_u8(u8::from(wrap));
        h.write_f32(letter_gap_px);
        h.write_bytes(text.as_bytes());
        let key = WrapKey {
            text_hash: h.finish(),
            max_width_bits: clamped_max.to_bits(),
            scale: 0,
            scale_bits: scale.to_bits(),
            font_revision: font.revision(),
            font_hash: font.content_hash(),
        };

        self.clock = self.clock.saturating_add(1);
        if let Some(entry) = self.entries.get_mut(&key) {
            entry.last_use = self.clock;
            self.hits = self.hits.saturating_add(1);
            return Ok((
                entry.arena_start as usize,
                entry.arena_len as usize,
                f32::from_bits(entry.max_line_w_bits),
            ));
        }

        self.misses = self.misses.saturating_add(1);
        if self.entries.len() >= MAX_WRAP_CACHE_ENTRIES || self.line_spans.len() >= MAX_WRAP_SPANS {
            self.entries.clear();
            self.line_spans.clear();
        }

        let mut start_idx = self.line_spans.len();
        let (mut max_line_w, mut truncated) = compute_wrapped_spans_with_font(
            text,
            clamped_max,
            scale,
            letter_gap_px,
            font,
            start_idx > 0,
            &mut self.line_spans,
        );
        if truncated && start_idx > 0 {
            self.entries.clear();
            self.line_spans.clear();
            start_idx = 0;
            (max_line_w, truncated) = compute_wrapped_spans_with_font(
                text,
                clamped_max,
                scale,
                letter_gap_px,
                font,
                false,
                &mut self.line_spans,
            );
        }
        let span_len = self.line_spans.len() - start_idx;
        let max_line_w = canon_f32(max_line_w);
        if !truncated {
            let entry = WrapEntry {
                arena_start: start_idx as u32,
                arena_len: span_len as u32,
                max_line_w_bits: max_line_w.to_bits(),
                last_use: self.clock,
            };
            self.entries.insert(key, entry);
        }
        Ok((start_idx, span_len, max_line_w))
    }

    #[inline]
    pub fn spans(&self, start: usize, len: usize) -> &[(u32, u32)] {
        &self.line_spans[start..start + len]
    }
}

#[inline]
fn push_wrap_span(out: &mut Vec<(u32, u32)>, span: (u32, u32), truncated: &mut bool) -> bool {
    if out.len() < MAX_WRAP_SPANS {
        out.push(span);
        true
    } else {
        *truncated = true;
        false
    }
}

fn measure_str_width(s: &str, glyph_w: f32, adv: f32) -> f32 {
    let count = s.chars().count();
    if count == 0 {
        0.0
    } else {
        glyph_w + ((count - 1) as f32) * adv
    }
}

fn compute_wrapped_spans(
    text: &str,
    max_width: f32,
    glyph_w: f32,
    adv: f32,
    stop_on_truncate: bool,
    out: &mut Vec<(u32, u32)>,
) -> (f32, bool) {
    let mut max_w = 0.0_f32;
    let mut truncated = false;
    let bytes = text.as_bytes();
    let mut pos = 0usize;

    // Handle explicit newlines first, then greedy word wrap inside each paragraph.
    while pos <= bytes.len() {
        let mut nl = pos;
        while nl < bytes.len() && bytes[nl] != b'\n' {
            nl += 1;
        }
        let para_start = pos;
        let para_end = nl;
        let para = &text[para_start..para_end];

        if para.is_empty() {
            if !push_wrap_span(out, (para_start as u32, para_end as u32), &mut truncated)
                && stop_on_truncate
            {
                return (max_w, true);
            }
        } else if !max_width.is_finite() {
            let w = measure_str_width(para, glyph_w, adv);
            max_w = dmath::max(max_w, w);
            if !push_wrap_span(out, (para_start as u32, para_end as u32), &mut truncated)
                && stop_on_truncate
            {
                return (max_w, true);
            }
        } else {
            let para_span_start = out.len();
            let mut line_start = para_start;
            let mut line_end = para_start;
            let mut line_chars = 0usize;
            let mut cur = para_start;

            while cur < para_end {
                // Skip leading spaces at start of wrapped continuation line.
                if line_chars == 0 {
                    while cur < para_end && bytes[cur] == b' ' {
                        cur += 1;
                    }
                    if cur >= para_end {
                        break;
                    }
                    line_start = cur;
                    line_end = cur;
                }

                // Scan next word (including preceding spaces if continuing line).
                let word_with_space_start = cur;
                while cur < para_end && bytes[cur] == b' ' {
                    cur += 1;
                }
                let word_start = cur;
                while cur < para_end && bytes[cur] != b' ' {
                    cur += 1;
                }
                let word_end = cur;
                if word_start == word_end {
                    break;
                }

                let added_chars = text[word_with_space_start..word_end].chars().count();
                let cand_chars = line_chars + added_chars;
                let cand_w = if cand_chars == 0 {
                    0.0
                } else {
                    glyph_w + ((cand_chars - 1) as f32) * adv
                };

                if line_chars > 0 && cand_w > max_width {
                    // Flush current line and retry word on next line.
                    let lw = glyph_w + ((line_chars - 1) as f32) * adv;
                    max_w = dmath::max(max_w, lw);
                    if !push_wrap_span(out, (line_start as u32, line_end as u32), &mut truncated)
                        && stop_on_truncate
                    {
                        return (max_w, true);
                    }
                    line_chars = 0;
                    cur = word_start;
                } else if line_chars == 0 && cand_w > max_width {
                    // Single word longer than max_width: break by character boundary cleanly.
                    let mut seg_start = word_start;
                    let mut seg_chars = 0usize;
                    let mut iter = text[word_start..word_end].char_indices().peekable();
                    while let Some((rel, ch)) = iter.next() {
                        let next_rel = rel + ch.len_utf8();
                        let next_chars = seg_chars + 1;
                        let next_w = glyph_w + ((next_chars - 1) as f32) * adv;
                        if seg_chars > 0 && next_w > max_width {
                            let lw = glyph_w + ((seg_chars - 1) as f32) * adv;
                            max_w = dmath::max(max_w, lw);
                            if !push_wrap_span(
                                out,
                                (seg_start as u32, (word_start + rel) as u32),
                                &mut truncated,
                            ) && stop_on_truncate
                            {
                                return (max_w, true);
                            }
                            seg_start = word_start + rel;
                            seg_chars = 1;
                        } else {
                            seg_chars = next_chars;
                        }
                        if iter.peek().is_none() {
                            line_start = seg_start;
                            line_end = word_start + next_rel;
                            line_chars = seg_chars;
                        }
                    }
                } else {
                    line_end = word_end;
                    line_chars = cand_chars;
                }
            }

            if line_chars > 0 {
                let lw = glyph_w + ((line_chars - 1) as f32) * adv;
                max_w = dmath::max(max_w, lw);
                if !push_wrap_span(out, (line_start as u32, line_end as u32), &mut truncated)
                    && stop_on_truncate
                {
                    return (max_w, true);
                }
            } else if out.len() == para_span_start {
                // Whitespace-only non-empty line still occupies one line height.
                if !push_wrap_span(out, (para_start as u32, para_start as u32), &mut truncated)
                    && stop_on_truncate
                {
                    return (max_w, true);
                }
            }
        }

        if nl == bytes.len() {
            break;
        }
        pos = nl + 1;
    }

    (max_w, truncated)
}

fn compute_wrapped_spans_with_font(
    text: &str,
    max_width: f32,
    scale: f32,
    letter_gap_px: f32,
    font: &GlyphAtlas,
    stop_on_truncate: bool,
    out: &mut Vec<(u32, u32)>,
) -> (f32, bool) {
    let mut max_w = 0.0_f32;
    let mut truncated = false;
    let bytes = text.as_bytes();
    let mut pos = 0usize;

    while pos <= bytes.len() {
        let mut nl = pos;
        while nl < bytes.len() && bytes[nl] != b'\n' {
            nl += 1;
        }
        let para_start = pos;
        let para_end = nl;
        let para = &text[para_start..para_end];

        if para.is_empty() {
            if !push_wrap_span(out, (para_start as u32, para_end as u32), &mut truncated)
                && stop_on_truncate
            {
                return (max_w, true);
            }
        } else if !max_width.is_finite() {
            let w = font.measure_str_width(para, scale, letter_gap_px);
            max_w = dmath::max(max_w, w);
            if !push_wrap_span(out, (para_start as u32, para_end as u32), &mut truncated)
                && stop_on_truncate
            {
                return (max_w, true);
            }
        } else {
            let para_span_start = out.len();
            let mut line_start = para_start;
            let mut line_end = para_start;
            let mut line_chars = 0usize;
            let mut line_pen = 0.0_f32;
            let mut line_ext = 0.0_f32;
            let mut cur = para_start;

            while cur < para_end {
                if line_chars == 0 {
                    while cur < para_end && bytes[cur] == b' ' {
                        cur += 1;
                    }
                    if cur >= para_end {
                        break;
                    }
                    line_start = cur;
                    line_end = cur;
                }

                let word_with_space_start = cur;
                while cur < para_end && bytes[cur] == b' ' {
                    cur += 1;
                }
                let word_start = cur;
                while cur < para_end && bytes[cur] != b' ' {
                    cur += 1;
                }
                let word_end = cur;
                if word_start == word_end {
                    break;
                }

                let mut cand_pen = line_pen;
                let mut cand_ext = line_ext;
                let mut cand_chars = line_chars;
                for ch in text[word_with_space_start..word_end].chars() {
                    (cand_pen, cand_ext) = font.step_char_extent(
                        cand_pen,
                        cand_ext,
                        cand_chars > 0,
                        ch,
                        scale,
                        letter_gap_px,
                    );
                    cand_chars += 1;
                }

                if line_chars > 0 && cand_ext > max_width {
                    max_w = dmath::max(max_w, line_ext);
                    if !push_wrap_span(out, (line_start as u32, line_end as u32), &mut truncated)
                        && stop_on_truncate
                    {
                        return (max_w, true);
                    }
                    line_chars = 0;
                    line_pen = 0.0;
                    line_ext = 0.0;
                    cur = word_start;
                } else if line_chars == 0 && cand_ext > max_width {
                    let mut seg_start = word_start;
                    let mut seg_chars = 0usize;
                    let mut seg_pen = 0.0_f32;
                    let mut seg_ext = 0.0_f32;
                    let mut iter = text[word_start..word_end].char_indices().peekable();
                    while let Some((rel, ch)) = iter.next() {
                        let next_rel = rel + ch.len_utf8();
                        let (next_pen, next_ext) = font.step_char_extent(
                            seg_pen,
                            seg_ext,
                            seg_chars > 0,
                            ch,
                            scale,
                            letter_gap_px,
                        );
                        if seg_chars > 0 && next_ext > max_width {
                            max_w = dmath::max(max_w, seg_ext);
                            if !push_wrap_span(
                                out,
                                (seg_start as u32, (word_start + rel) as u32),
                                &mut truncated,
                            ) && stop_on_truncate
                            {
                                return (max_w, true);
                            }
                            seg_start = word_start + rel;
                            seg_chars = 1;
                            (seg_pen, seg_ext) =
                                font.step_char_extent(0.0, 0.0, false, ch, scale, letter_gap_px);
                        } else {
                            seg_chars += 1;
                            seg_pen = next_pen;
                            seg_ext = next_ext;
                        }
                        if iter.peek().is_none() {
                            line_start = seg_start;
                            line_end = word_start + next_rel;
                            line_chars = seg_chars;
                            line_pen = seg_pen;
                            line_ext = seg_ext;
                        }
                    }
                } else {
                    line_end = word_end;
                    line_chars = cand_chars;
                    line_pen = cand_pen;
                    line_ext = cand_ext;
                }
            }

            if line_chars > 0 {
                max_w = dmath::max(max_w, line_ext);
                if !push_wrap_span(out, (line_start as u32, line_end as u32), &mut truncated)
                    && stop_on_truncate
                {
                    return (max_w, true);
                }
            } else if out.len() == para_span_start
                && !push_wrap_span(out, (para_start as u32, para_start as u32), &mut truncated)
                && stop_on_truncate
            {
                return (max_w, true);
            }
        }

        if nl == bytes.len() {
            break;
        }
        pos = nl + 1;
    }

    (max_w, truncated)
}

/// Transient pipeline counters excluded from `SUID` snapshots and `Sim::hash()`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct UiPipelineStats {
    pub tree_rebuilds: u64,
    pub layout_passes: u64,
    pub paint_passes: u64,
}

/// Reusable scratch buffers for zero-allocation steady-state layout and paint.
#[derive(Clone, Debug, Default)]
pub struct LayoutScratch {
    pub(crate) intrinsic_w: Vec<f32>,
    pub(crate) intrinsic_h: Vec<f32>,
    pub(crate) rects: Vec<UiRect>,
    pub(crate) effective_rects: Vec<UiRect>,
    pub(crate) computed_scroll_extents: Vec<(f32, f32)>,
    pub(crate) layout_paddings: Vec<[f32; 4]>,
    pub(crate) painted_scroll_offsets: Vec<(f32, f32)>,
    pub(crate) clip_rects: Vec<UiRect>,
    pub(crate) glyph_ink_bounds: Vec<Option<(f32, f32, f32, f32)>>,
    pub(crate) paint_order: Vec<NodeId>,
    pub(crate) focus_order: Vec<NodeId>,
    pub(crate) col_widths: Vec<f32>,
    pub(crate) row_heights: Vec<f32>,
    pub(crate) grid_children: Vec<NodeId>,
    pub(crate) canvas_gen_seen: BTreeMap<u32, u64>,
}

impl LayoutScratch {
    pub fn with_capacity() -> Self {
        Self {
            intrinsic_w: Vec::with_capacity(128),
            intrinsic_h: Vec::with_capacity(128),
            rects: Vec::with_capacity(128),
            effective_rects: Vec::with_capacity(128),
            computed_scroll_extents: Vec::with_capacity(128),
            layout_paddings: Vec::with_capacity(128),
            painted_scroll_offsets: Vec::with_capacity(128),
            clip_rects: Vec::with_capacity(128),
            glyph_ink_bounds: Vec::with_capacity(128),
            paint_order: Vec::with_capacity(128),
            focus_order: Vec::with_capacity(64),
            col_widths: Vec::with_capacity(16),
            row_heights: Vec::with_capacity(64),
            grid_children: Vec::with_capacity(128),
            canvas_gen_seen: BTreeMap::new(),
        }
    }
}

/// Stateful deterministic UI engine owning the tree, theme, assets, focus state,
/// wrap cache, computed rects, and GPU-ready display list.
#[derive(Clone, Debug)]
pub struct UiEngine {
    pub viewport_w: f32,
    pub viewport_h: f32,
    pub theme: UiTheme,
    pub tree: UiTree,
    pub assets: UiAssets,
    pub focused: Option<NodeId>,
    pub hovered: Option<NodeId>,
    pub active: Option<NodeId>,
    pub(crate) dirty: u8,
    pub(crate) wrap_cache: TextWrapCache,
    pub(crate) scratch: LayoutScratch,
    pub(crate) display_list: UiDisplayList,
    pub(crate) font_atlas: FontAtlas,
    pub(crate) glyph_atlas: Option<GlyphAtlas>,
    pub(crate) stats: UiPipelineStats,
}

impl PartialEq for UiEngine {
    fn eq(&self, other: &Self) -> bool {
        self.viewport_w.to_bits() == other.viewport_w.to_bits()
            && self.viewport_h.to_bits() == other.viewport_h.to_bits()
            && self.theme == other.theme
            && self.tree.nodes == other.tree.nodes
            && self.assets == other.assets
            && self.focused == other.focused
            && self.hovered == other.hovered
            && self.active == other.active
            && self.glyph_atlas == other.glyph_atlas
    }
}

impl Default for UiEngine {
    fn default() -> Self {
        Self::new(1280.0, 720.0, UiTheme::default())
            .expect("default viewport and UiTheme are valid")
    }
}

impl UiEngine {
    /// Creates a new deterministic UI engine for viewport `viewport_w x viewport_h`.
    pub fn new(viewport_w: f32, viewport_h: f32, mut theme: UiTheme) -> Result<Self, Error> {
        validate_viewport(viewport_w, viewport_h)?;
        theme.canonicalize();
        theme.validate()?;
        Ok(Self {
            viewport_w: canon_f32(viewport_w),
            viewport_h: canon_f32(viewport_h),
            theme,
            tree: UiTree::new(),
            assets: UiAssets::default(),
            focused: None,
            hovered: None,
            active: None,
            dirty: DIRTY_ALL,
            wrap_cache: TextWrapCache::with_capacity(),
            scratch: LayoutScratch::with_capacity(),
            display_list: UiDisplayList::with_preallocated_capacity(),
            font_atlas: bake_r8_atlas(),
            glyph_atlas: None,
            stats: UiPipelineStats::default(),
        })
    }

    #[inline]
    pub fn dirty_flags(&self) -> u8 {
        self.dirty
    }

    #[inline]
    pub fn mark_dirty(&mut self, mask: u8) {
        self.dirty |= mask;
    }

    #[inline]
    pub fn stats(&self) -> UiPipelineStats {
        self.stats
    }

    #[inline]
    pub fn wrap_cache_hits(&self) -> u64 {
        self.wrap_cache.hits
    }

    #[inline]
    pub fn wrap_cache_misses(&self) -> u64 {
        self.wrap_cache.misses
    }

    #[inline]
    pub fn display_list(&self) -> &UiDisplayList {
        &self.display_list
    }

    #[inline]
    pub fn font_atlas(&self) -> &FontAtlas {
        &self.font_atlas
    }

    /// Returns the active caller-supplied [`GlyphAtlas`], or `None` when using the
    /// built-in 5×7 monochrome ASCII face.
    #[inline]
    pub fn glyph_atlas(&self) -> Option<&GlyphAtlas> {
        self.glyph_atlas.as_ref()
    }

    /// Returns the active font revision (`0` = built-in 5×7; `>= 1` = authored [`GlyphAtlas`]).
    #[inline]
    pub fn font_revision(&self) -> u64 {
        self.glyph_atlas
            .as_ref()
            .map_or(BUILTIN_FONT_REVISION, GlyphAtlas::revision)
    }

    /// Returns the active font content hash (`0` = built-in 5×7; `GlyphAtlas::content_hash()` otherwise).
    #[inline]
    pub fn font_hash(&self) -> u64 {
        self.glyph_atlas
            .as_ref()
            .map_or(BUILTIN_FONT_HASH, GlyphAtlas::content_hash)
    }

    /// Installs or clears an opt-in authored [`GlyphAtlas`].
    ///
    /// Marks `DIRTY_LAYOUT | DIRTY_PAINT` whenever the active font changes while keeping
    /// [`TextWrapCache`] warm (`WrapKey` includes `(font_revision, font_hash, scale_bits)`).
    pub fn set_glyph_atlas(&mut self, atlas: Option<GlyphAtlas>) {
        if self.glyph_atlas != atlas {
            self.glyph_atlas = atlas;
            self.dirty |= DIRTY_LAYOUT | DIRTY_PAINT;
        }
    }

    /// Rasterizes the current display list using the active font (`glyph_atlas()` or built-in 5×7)
    /// into caller-supplied `out_rgba` with **zero heap allocations**.
    pub fn rasterize_rgba8(
        &self,
        width: u32,
        height: u32,
        clear: [u8; 4],
        out_rgba: &mut [u8],
    ) -> Result<UiRasterStats, Error> {
        rasterize_rgba8_with_font(
            &self.display_list,
            width,
            height,
            clear,
            &self.assets,
            self.glyph_atlas.as_ref(),
            out_rgba,
        )
    }

    /// Rasterizes the current display list using the active font into a fresh [`UiImage`].
    pub fn render_image(&self, width: u32, height: u32, clear: [u8; 4]) -> Result<UiImage, Error> {
        UiImage::from_display_list_with_font(
            &self.display_list,
            width,
            height,
            clear,
            &self.assets,
            self.glyph_atlas.as_ref(),
        )
    }

    #[inline]
    #[allow(clippy::misnamed_getters)]
    pub fn rects(&self) -> &[UiRect] {
        &self.scratch.effective_rects
    }

    #[inline]
    pub fn clip_rects(&self) -> &[UiRect] {
        &self.scratch.clip_rects
    }

    /// Back-to-front draw order of visible nodes whose layout rect strictly intersects their
    /// clip rect (`!rect.intersect(clip).is_empty()`), matching [`crate::hit_test`]. Nodes outside
    /// their clip are omitted even if overhanging quads (focus rings, negative-bearing glyphs,
    /// overflowing text, or oversized control parts) are emitted into [`Self::display_list`].
    #[inline]
    pub fn paint_order(&self) -> &[NodeId] {
        &self.scratch.paint_order
    }

    #[inline]
    pub fn focus_order(&self) -> &[NodeId] {
        &self.scratch.focus_order
    }

    #[inline]
    pub fn rect_of(&self, id: NodeId) -> Option<UiRect> {
        self.scratch.effective_rects.get(id.index()).copied()
    }

    #[inline]
    pub(crate) fn base_rect_of(&self, id: NodeId) -> Option<UiRect> {
        self.scratch.rects.get(id.index()).copied()
    }

    #[inline]
    pub(crate) fn layout_padding_of(&self, id: NodeId) -> Option<[f32; 4]> {
        self.scratch.layout_paddings.get(id.index()).copied()
    }

    #[inline]
    pub(crate) fn painted_scroll_offset_of(&self, id: NodeId) -> Option<(f32, f32)> {
        self.scratch.painted_scroll_offsets.get(id.index()).copied()
    }

    #[inline]
    pub fn clip_rect_of(&self, id: NodeId) -> Option<UiRect> {
        self.scratch.clip_rects.get(id.index()).copied()
    }

    /// Updates viewport dimensions; marks `DIRTY_LAYOUT | DIRTY_PAINT` only if changed.
    pub fn set_viewport(&mut self, w: f32, h: f32) -> Result<(), Error> {
        validate_viewport(w, h)?;
        let cw = canon_f32(w);
        let ch = canon_f32(h);
        if cw.to_bits() != self.viewport_w.to_bits() || ch.to_bits() != self.viewport_h.to_bits() {
            self.viewport_w = cw;
            self.viewport_h = ch;
            self.dirty |= DIRTY_LAYOUT | DIRTY_PAINT;
        }
        Ok(())
    }

    /// Replaces the active theme (validating first) and marks `DIRTY_ALL`.
    pub fn set_theme(&mut self, mut theme: UiTheme) -> Result<(), Error> {
        theme.canonicalize();
        theme.validate()?;
        self.theme = theme;
        self.wrap_cache.clear();
        self.dirty |= DIRTY_ALL;
        Ok(())
    }

    /// Adds a node to the tree and marks `DIRTY_ALL`.
    pub fn add_node(&mut self, parent: Option<NodeId>, node: UiNode) -> Result<NodeId, Error> {
        let id = self.tree.add_node(parent, node)?;
        self.dirty |= DIRTY_ALL;
        Ok(id)
    }

    /// Clears all nodes, interaction state, and per-node scratch snapshots while retaining buffer capacities.
    pub fn clear_tree(&mut self) {
        self.tree.nodes.clear();
        self.tree.child_offsets.clear();
        self.tree.child_indices.clear();
        self.tree.roots.clear();
        self.scratch.intrinsic_w.clear();
        self.scratch.intrinsic_h.clear();
        self.scratch.rects.clear();
        self.scratch.effective_rects.clear();
        self.scratch.computed_scroll_extents.clear();
        self.scratch.layout_paddings.clear();
        self.scratch.painted_scroll_offsets.clear();
        self.scratch.clip_rects.clear();
        self.scratch.glyph_ink_bounds.clear();
        self.scratch.paint_order.clear();
        self.scratch.focus_order.clear();
        self.focused = None;
        self.hovered = None;
        self.active = None;
        self.dirty |= DIRTY_ALL;
    }

    /// Registers a mutable RGBA8 canvas buffer and marks `DIRTY_PAINT`.
    pub fn register_canvas(&mut self, id: u32, buf: UiCanvasBuf) -> Result<(), Error> {
        self.assets.register_canvas(id, buf)?;
        // Removing any previously recorded generation guarantees the next paint
        // reports this canvas in `display_list.canvas_dirty` even for gen == 0 or u64::MAX.
        self.scratch.canvas_gen_seen.remove(&id);
        self.dirty |= DIRTY_PAINT;
        Ok(())
    }

    /// Mutates an existing canvas buffer in place (zero allocations) and marks ONLY `DIRTY_PAINT`.
    pub fn mutate_canvas_in_place(
        &mut self,
        id: u32,
        f: impl FnOnce(&mut UiCanvasBuf),
    ) -> Result<(), Error> {
        let buf = self
            .assets
            .canvases
            .get_mut(&id)
            .ok_or_else(|| ui_err(format!("canvas id {id} not registered")))?;
        let before = buf.generation;
        f(buf);
        if buf.generation == before {
            buf.generation = buf.generation.saturating_add(1);
        }
        self.dirty |= DIRTY_PAINT;
        Ok(())
    }

    /// Registers a static RGBA8 image asset and marks `DIRTY_PAINT`.
    pub fn register_image(&mut self, id: u32, buf: UiImageBuf) -> Result<(), Error> {
        self.assets.register_image(id, buf)?;
        self.dirty |= DIRTY_PAINT;
        Ok(())
    }

    /// Sets focus (paint-only) if `id` is a valid visible enabled focusable node.
    pub fn set_focus(&mut self, target: Option<NodeId>) -> Result<bool, Error> {
        if let Some(id) = target
            && !self.is_node_focusable(id)
        {
            return Err(ui_err(format!("node {:?} is not focusable", id)));
        }
        if self.focused != target {
            self.focused = target;
            self.dirty |= DIRTY_PAINT;
            return Ok(true);
        }
        Ok(false)
    }

    /// Sets hover state (paint-only).
    pub fn set_hovered(&mut self, target: Option<NodeId>) -> bool {
        if self.hovered != target {
            self.hovered = target;
            self.dirty |= DIRTY_PAINT;
            true
        } else {
            false
        }
    }

    /// Sets active/pressed state (paint-only).
    pub fn set_active(&mut self, target: Option<NodeId>) -> bool {
        if self.active != target {
            self.active = target;
            self.dirty |= DIRTY_PAINT;
            true
        } else {
            false
        }
    }

    /// Updates a `Slider`'s value in place (paint-only, quantized to `step`, clamped to `[min..=max]`).
    pub fn set_slider_value(&mut self, id: NodeId, raw_value: f32) -> Result<f32, Error> {
        if !raw_value.is_finite() {
            return Err(ui_err("slider value must be finite"));
        }
        let node = self
            .tree
            .get_mut(id)
            .ok_or_else(|| ui_err(format!("unknown node {:?}", id)))?;
        let WidgetKind::Slider {
            value,
            min,
            max,
            step,
        } = &mut node.kind
        else {
            return Err(ui_err(format!("node {:?} is not a Slider", id)));
        };
        let mut v = dmath::clamp(raw_value, *min, *max);
        if *step > 0.0 {
            let min64 = f64::from(*min);
            let step64 = f64::from(*step);
            let steps = ((f64::from(v) - min64) / step64).round();
            v = dmath::clamp((min64 + steps * step64) as f32, *min, *max);
        }
        v = canon_f32(v);
        if v.to_bits() != value.to_bits() {
            *value = v;
            self.dirty |= DIRTY_PAINT;
        }
        Ok(v)
    }

    /// Updates a `Progress` or `Radial` value in `[0.0..=1.0]` in place (paint-only).
    pub fn set_meter_value(&mut self, id: NodeId, raw_value: f32) -> Result<f32, Error> {
        if !raw_value.is_finite() {
            return Err(ui_err("meter value must be finite"));
        }
        let v = canon_f32(dmath::clamp(raw_value, 0.0, 1.0));
        let node = self
            .tree
            .get_mut(id)
            .ok_or_else(|| ui_err(format!("unknown node {:?}", id)))?;
        match &mut node.kind {
            WidgetKind::Progress { value } | WidgetKind::Radial { value, .. } => {
                if v.to_bits() != value.to_bits() {
                    *value = v;
                    self.dirty |= DIRTY_PAINT;
                }
                Ok(v)
            }
            _ => Err(ui_err(format!("node {:?} is not Progress or Radial", id))),
        }
    }

    /// Toggles a `Check` or `Chip` selected state in place (paint-only).
    pub fn toggle_bool_widget(&mut self, id: NodeId) -> Result<bool, Error> {
        let node = self
            .tree
            .get_mut(id)
            .ok_or_else(|| ui_err(format!("unknown node {:?}", id)))?;
        match &mut node.kind {
            WidgetKind::Check { checked, .. } => {
                *checked = !*checked;
                self.dirty |= DIRTY_PAINT;
                Ok(*checked)
            }
            WidgetKind::Chip { selected, .. } => {
                *selected = !*selected;
                self.dirty |= DIRTY_PAINT;
                Ok(*selected)
            }
            _ => Err(ui_err(format!("node {:?} is not Check or Chip", id))),
        }
    }

    /// Selects option `index` on a `Choice` widget (paint-only if layout size is fixed, else layout+paint).
    pub fn select_choice(&mut self, id: NodeId, index: u32) -> Result<u32, Error> {
        let node = self
            .tree
            .get_mut(id)
            .ok_or_else(|| ui_err(format!("unknown node {:?}", id)))?;
        let fixed_w = matches!(node.width, SizeSpec::Fixed(_));
        let WidgetKind::Choice {
            options, selected, ..
        } = &mut node.kind
        else {
            return Err(ui_err(format!("node {:?} is not a Choice", id)));
        };
        if (index as usize) >= options.len() {
            return Err(ui_err(format!(
                "choice index {index} out of range 0..{}",
                options.len()
            )));
        }
        if *selected != index {
            *selected = index;
            if fixed_w {
                self.dirty |= DIRTY_PAINT;
            } else {
                self.dirty |= DIRTY_LAYOUT | DIRTY_PAINT;
            }
        }
        Ok(index)
    }

    /// Updates a `Scroll` node's offset in place (paint-only, clamped to scrollable range).
    ///
    /// Once `DIRTY_TREE | DIRTY_LAYOUT` are clear (i.e. after [`Self::update`]), clamping uses
    /// the exact same inner-rect bounds and floating-point order as fresh layout in `place_node`.
    pub fn set_scroll_offset(
        &mut self,
        id: NodeId,
        offset_x: f32,
        offset_y: f32,
    ) -> Result<(f32, f32), Error> {
        if !offset_x.is_finite() || !offset_y.is_finite() {
            return Err(ui_err("scroll offsets must be finite"));
        }
        let rect = self.rect_of(id).unwrap_or_default();
        let (eff_cw, eff_ch) = self.effective_scroll_content(id.index());
        let node = self
            .tree
            .get_mut(id)
            .ok_or_else(|| ui_err(format!("unknown node {:?}", id)))?;
        let padding = node.padding;
        let WidgetKind::Scroll {
            offset_x: ox,
            offset_y: oy,
            ..
        } = &mut node.kind
        else {
            return Err(ui_err(format!("node {:?} is not a Scroll container", id)));
        };
        let (nx, ny) =
            clamp_scroll_offsets(offset_x, offset_y, eff_cw, eff_ch, rect.w, rect.h, padding);
        if nx.to_bits() != ox.to_bits() || ny.to_bits() != oy.to_bits() {
            *ox = nx;
            *oy = ny;
            self.dirty |= DIRTY_PAINT;
        }
        Ok((nx, ny))
    }

    pub(crate) fn effective_scroll_content(&self, idx: usize) -> (f32, f32) {
        let Some(node) = self.tree.nodes.get(idx) else {
            return (0.0, 0.0);
        };
        let WidgetKind::Scroll {
            content_w,
            content_h,
            ..
        } = node.kind
        else {
            return (0.0, 0.0);
        };
        let has_children = idx + 1 < self.tree.child_offsets.len()
            && self.tree.child_offsets[idx] < self.tree.child_offsets[idx + 1];
        if has_children && let Some(&(cw, ch)) = self.scratch.computed_scroll_extents.get(idx) {
            return (cw, ch);
        }
        (content_w, content_h)
    }

    /// Updates a node's padding (triggers `DIRTY_LAYOUT | DIRTY_PAINT`, preserving `TextWrapCache`).
    pub fn set_padding(&mut self, id: NodeId, padding: [f32; 4]) -> Result<(), Error> {
        for (i, &p) in padding.iter().enumerate() {
            if !p.is_finite() || p < 0.0 || p > 4096.0 {
                return Err(ui_err(format!("padding[{i}]={p} out of range")));
            }
        }
        let node = self
            .tree
            .get_mut(id)
            .ok_or_else(|| ui_err(format!("unknown node {:?}", id)))?;
        let canon = [
            canon_f32(padding[0]),
            canon_f32(padding[1]),
            canon_f32(padding[2]),
            canon_f32(padding[3]),
        ];
        if node.padding != canon {
            node.padding = canon;
            self.dirty |= DIRTY_LAYOUT | DIRTY_PAINT;
        }
        Ok(())
    }

    /// Returns whether `id` is currently focusable (exists, visible along ancestor chain, enabled, focusable).
    pub fn is_node_focusable(&self, id: NodeId) -> bool {
        let Some(node) = self.tree.get(id) else {
            return false;
        };
        if !node.focusable || !node.enabled || !node.visible {
            return false;
        }
        let mut cur = node.parent;
        let mut steps = 0usize;
        while let Some(pid) = cur {
            let Some(p) = self.tree.get(pid) else {
                return false;
            };
            if !p.visible || !p.enabled {
                return false;
            }
            cur = p.parent;
            steps += 1;
            if steps > MAX_UI_NODES {
                return false;
            }
        }
        true
    }

    /// Returns whether `id` and all its ancestors are visible.
    pub fn is_effectively_visible(&self, id: NodeId) -> bool {
        let mut cur = Some(id);
        let mut steps = 0usize;
        while let Some(cid) = cur {
            let Some(n) = self.tree.get(cid) else {
                return false;
            };
            if !n.visible {
                return false;
            }
            cur = n.parent;
            steps += 1;
            if steps > MAX_UI_NODES {
                return false;
            }
        }
        true
    }

    /// Returns whether `id` and all its ancestors are enabled.
    pub fn is_effectively_enabled(&self, id: NodeId) -> bool {
        let mut cur = Some(id);
        let mut steps = 0usize;
        while let Some(cid) = cur {
            let Some(n) = self.tree.get(cid) else {
                return false;
            };
            if !n.enabled {
                return false;
            }
            cur = n.parent;
            steps += 1;
            if steps > MAX_UI_NODES {
                return false;
            }
        }
        true
    }

    /// Runs only the dirty stages (`DIRTY_TREE`, `DIRTY_LAYOUT`, `DIRTY_PAINT`).
    ///
    /// Returns `Ok(false)` immediately (zero layout, zero paint, zero heap allocations)
    /// when `dirty == 0`.
    pub fn update(&mut self) -> Result<bool, Error> {
        if self.dirty == 0 {
            return Ok(false);
        }
        validate_viewport(self.viewport_w, self.viewport_h)?;
        self.theme.validate()?;

        let flags = self.dirty;
        let n = self.tree.len();

        if (flags & DIRTY_TREE) != 0 {
            self.tree.rebuild_csr()?;
            self.rebuild_focus_order();
            if let Some(f) = self.focused
                && !self.is_node_focusable(f)
            {
                self.focused = None;
            }
            if let Some(h) = self.hovered
                && h.index() >= n
            {
                self.hovered = None;
            }
            if let Some(a) = self.active
                && a.index() >= n
            {
                self.active = None;
            }
            self.stats.tree_rebuilds = self.stats.tree_rebuilds.saturating_add(1);
        }

        if (flags & (DIRTY_TREE | DIRTY_LAYOUT)) != 0 {
            self.run_layout()?;
            self.stats.layout_passes = self.stats.layout_passes.saturating_add(1);
        }

        if (flags & DIRTY_ALL) != 0 {
            self.run_paint()?;
            self.stats.paint_passes = self.stats.paint_passes.saturating_add(1);
        }

        self.dirty = 0;
        Ok(true)
    }

    fn rebuild_focus_order(&mut self) {
        self.scratch.focus_order.clear();
        for node in &self.tree.nodes {
            if self.is_node_focusable(node.id) {
                self.scratch.focus_order.push(node.id);
            }
        }
        let nodes = &self.tree.nodes;
        self.scratch.focus_order.sort_by_key(|id| {
            let n = &nodes[id.index()];
            (n.tab_order, id.0)
        });
    }

    fn run_layout(&mut self) -> Result<(), Error> {
        let n = self.tree.len();
        self.scratch.intrinsic_w.clear();
        self.scratch.intrinsic_w.resize(n, 0.0);
        self.scratch.intrinsic_h.clear();
        self.scratch.intrinsic_h.resize(n, 0.0);
        self.scratch.rects.clear();
        self.scratch.rects.resize(n, UiRect::default());
        self.scratch.effective_rects.clear();
        self.scratch.effective_rects.resize(n, UiRect::default());
        self.scratch.computed_scroll_extents.clear();
        self.scratch.computed_scroll_extents.resize(n, (0.0, 0.0));
        self.scratch.layout_paddings.clear();
        self.scratch.layout_paddings.resize(n, [0.0; 4]);
        self.scratch.painted_scroll_offsets.clear();
        self.scratch.painted_scroll_offsets.resize(n, (0.0, 0.0));
        self.scratch.clip_rects.clear();
        self.scratch.clip_rects.resize(n, UiRect::default());
        self.scratch.glyph_ink_bounds.clear();
        self.scratch.glyph_ink_bounds.resize(n, None);

        let roots_len = self.tree.roots.len();

        for r_idx in 0..roots_len {
            let root = self.tree.roots[r_idx];
            if !self.tree.nodes[root.index()].visible {
                continue;
            }
            self.measure_node(root, self.viewport_w)?;
            let rw = match self.tree.nodes[root.index()].width {
                SizeSpec::Fixed(v) => v,
                SizeSpec::Grow(_) => self.viewport_w,
                SizeSpec::Auto => self.scratch.intrinsic_w[root.index()],
            };
            let rh = match self.tree.nodes[root.index()].height {
                SizeSpec::Fixed(v) => v,
                SizeSpec::Grow(_) => self.viewport_h,
                SizeSpec::Auto => self.scratch.intrinsic_h[root.index()],
            };
            let rect = UiRect::new(0.0, 0.0, rw, rh);
            self.place_node(root, rect);
        }
        Ok(())
    }

    fn measure_node(&mut self, id: NodeId, avail_w: f32) -> Result<(f32, f32), Error> {
        let idx = id.index();
        if !self.tree.nodes[idx].visible {
            self.scratch.intrinsic_w[idx] = 0.0;
            self.scratch.intrinsic_h[idx] = 0.0;
            return Ok((0.0, 0.0));
        }

        let padding = self.tree.nodes[idx].padding;
        let pad_x = padding[1] + padding[3];
        let pad_y = padding[0] + padding[2];
        let width_spec = self.tree.nodes[idx].width;
        let height_spec = self.tree.nodes[idx].height;
        let gap = self.tree.nodes[idx].gap;
        let layout = self.tree.nodes[idx].layout;

        let inner_avail_w = match width_spec {
            SizeSpec::Fixed(w) => dmath::max(0.0, w - pad_x),
            _ => dmath::max(0.0, avail_w - pad_x),
        };

        let child_start = self.tree.child_offsets[idx] as usize;
        let child_end = self.tree.child_offsets[idx + 1] as usize;
        let has_children = child_start < child_end;

        let (content_w, content_h) = if has_children {
            self.measure_children(layout, gap, child_start, child_end, inner_avail_w)?
        } else {
            self.measure_leaf(idx, inner_avail_w)?
        };

        // Store measured Scroll content extents in scratch (never mutating WidgetKind::Scroll
        // so validated trees stay SUID-serializable even when children sum > 1_000_000 px).
        if matches!(self.tree.nodes[idx].kind, WidgetKind::Scroll { .. }) && has_children {
            self.scratch.computed_scroll_extents[idx] = (
                canon_f32(dmath::clamp(content_w, 0.0, 1_000_000.0)),
                canon_f32(dmath::clamp(content_h, 0.0, 1_000_000.0)),
            );
        }

        let w = match width_spec {
            SizeSpec::Fixed(v) => v,
            SizeSpec::Auto | SizeSpec::Grow(_) => content_w + pad_x,
        };
        let h = match height_spec {
            SizeSpec::Fixed(v) => v,
            SizeSpec::Auto | SizeSpec::Grow(_) => content_h + pad_y,
        };
        let cw = canon_f32(dmath::max(0.0, w));
        let ch = canon_f32(dmath::max(0.0, h));
        self.scratch.intrinsic_w[idx] = cw;
        self.scratch.intrinsic_h[idx] = ch;
        Ok((cw, ch))
    }

    fn measure_children(
        &mut self,
        layout: Layout,
        gap: f32,
        child_start: usize,
        child_end: usize,
        inner_avail_w: f32,
    ) -> Result<(f32, f32), Error> {
        let mut visible_count = 0usize;
        match layout {
            Layout::Column => {
                let mut max_w = 0.0_f32;
                let mut sum_h = 0.0_f32;
                for ci in child_start..child_end {
                    let cid = self.tree.child_indices[ci];
                    if !self.tree.nodes[cid.index()].visible {
                        continue;
                    }
                    let (cw, ch) = self.measure_node(cid, inner_avail_w)?;
                    max_w = dmath::max(max_w, cw);
                    if visible_count > 0 {
                        sum_h += gap;
                    }
                    sum_h += ch;
                    visible_count += 1;
                }
                Ok((max_w, sum_h))
            }
            Layout::Row => {
                let mut sum_w = 0.0_f32;
                let mut max_h = 0.0_f32;
                for ci in child_start..child_end {
                    let cid = self.tree.child_indices[ci];
                    if !self.tree.nodes[cid.index()].visible {
                        continue;
                    }
                    let (cw, ch) = self.measure_node(cid, inner_avail_w)?;
                    if visible_count > 0 {
                        sum_w += gap;
                    }
                    sum_w += cw;
                    max_h = dmath::max(max_h, ch);
                    visible_count += 1;
                }
                Ok((sum_w, max_h))
            }
            Layout::Stack => {
                let mut max_w = 0.0_f32;
                let mut max_h = 0.0_f32;
                for ci in child_start..child_end {
                    let cid = self.tree.child_indices[ci];
                    if !self.tree.nodes[cid.index()].visible {
                        continue;
                    }
                    let (cw, ch) = self.measure_node(cid, inner_avail_w)?;
                    max_w = dmath::max(max_w, cw);
                    max_h = dmath::max(max_h, ch);
                }
                Ok((max_w, max_h))
            }
            Layout::Grid { columns } => {
                let cols = (columns.max(1)) as usize;
                let col_avail = if cols > 0 {
                    dmath::max(
                        0.0,
                        (inner_avail_w - gap * ((cols - 1) as f32)) / (cols as f32),
                    )
                } else {
                    inner_avail_w
                };

                // Measure all visible children first.
                let mut total_vis = 0usize;
                for ci in child_start..child_end {
                    let cid = self.tree.child_indices[ci];
                    if !self.tree.nodes[cid.index()].visible {
                        continue;
                    }
                    self.measure_node(cid, col_avail)?;
                    total_vis += 1;
                }
                if total_vis == 0 {
                    return Ok((0.0, 0.0));
                }

                // Aggregate column widths & row heights using stack-safe slices of reusable scratch vecs.
                let rows = total_vis.div_ceil(cols);
                let base_cw = self.scratch.col_widths.len();
                self.scratch.col_widths.resize(base_cw + cols, 0.0);
                let base_rh = self.scratch.row_heights.len();
                self.scratch.row_heights.resize(base_rh + rows, 0.0);

                let mut slot = 0usize;
                for ci in child_start..child_end {
                    let cid = self.tree.child_indices[ci];
                    if !self.tree.nodes[cid.index()].visible {
                        continue;
                    }
                    let c = slot % cols;
                    let r = slot / cols;
                    let cw = self.scratch.intrinsic_w[cid.index()];
                    let ch = self.scratch.intrinsic_h[cid.index()];
                    self.scratch.col_widths[base_cw + c] =
                        dmath::max(self.scratch.col_widths[base_cw + c], cw);
                    self.scratch.row_heights[base_rh + r] =
                        dmath::max(self.scratch.row_heights[base_rh + r], ch);
                    slot += 1;
                }

                let mut total_w = 0.0_f32;
                for c in 0..cols {
                    if c > 0 {
                        total_w += gap;
                    }
                    total_w += self.scratch.col_widths[base_cw + c];
                }
                let mut total_h = 0.0_f32;
                for r in 0..rows {
                    if r > 0 {
                        total_h += gap;
                    }
                    total_h += self.scratch.row_heights[base_rh + r];
                }
                self.scratch.col_widths.truncate(base_cw);
                self.scratch.row_heights.truncate(base_rh);
                Ok((total_w, total_h))
            }
        }
    }

    fn measure_leaf(&mut self, idx: usize, inner_avail_w: f32) -> Result<(f32, f32), Error> {
        let letter_gap = self.theme.typography.letter_gap_px;
        let line_gap = self.theme.typography.line_gap_px;
        let pad_md = self.theme.spacing.pad_md;
        let pad_sm = self.theme.spacing.pad_sm;

        // Clone-free measurement borrowing only immutable fields.
        Ok(match &self.tree.nodes[idx].kind {
            WidgetKind::Box => (0.0, 0.0),
            WidgetKind::Label { text, scale, wrap } => {
                let sc = *scale;
                let w_flag = *wrap;
                if let Some(atlas) = &self.glyph_atlas {
                    let eff_scale = (sc as f32) * atlas.base_scale();
                    let (_start, line_count, max_w) = self.wrap_cache.wrap_lines_with_font(
                        text,
                        inner_avail_w,
                        eff_scale,
                        letter_gap,
                        w_flag,
                        atlas,
                    )?;
                    let line_h = atlas.line_height_px() * eff_scale;
                    let total_h = if line_count == 0 {
                        line_h
                    } else {
                        (line_count as f32) * line_h + ((line_count - 1) as f32) * line_gap
                    };
                    (max_w, total_h)
                } else {
                    let (_start, line_count, max_w) =
                        self.wrap_cache
                            .wrap_lines(text, inner_avail_w, sc, letter_gap, w_flag);
                    let line_h = (GLYPH_H as f32) * (sc as f32);
                    let total_h = if line_count == 0 {
                        line_h
                    } else {
                        (line_count as f32) * line_h + ((line_count - 1) as f32) * line_gap
                    };
                    (max_w, total_h)
                }
            }
            WidgetKind::Button { label, scale } => {
                if let Some(atlas) = &self.glyph_atlas {
                    let eff_scale = (*scale as f32) * atlas.base_scale();
                    let gh = atlas.line_height_px() * eff_scale;
                    let tw = atlas.measure_str_width(label, eff_scale, letter_gap);
                    (
                        dmath::max(tw + pad_md * 2.0, 28.0),
                        dmath::max(gh + pad_sm * 2.0, 28.0),
                    )
                } else {
                    let gw = (GLYPH_W as f32) * (*scale as f32);
                    let gh = (GLYPH_H as f32) * (*scale as f32);
                    let tw = measure_str_width(label, gw, gw + letter_gap);
                    (
                        dmath::max(tw + pad_md * 2.0, 28.0),
                        dmath::max(gh + pad_sm * 2.0, 28.0),
                    )
                }
            }
            WidgetKind::Choice {
                options,
                selected,
                scale,
            } => {
                let text = options
                    .get(*selected as usize)
                    .map(String::as_str)
                    .unwrap_or("");
                if let Some(atlas) = &self.glyph_atlas {
                    let eff_scale = (*scale as f32) * atlas.base_scale();
                    let gh = atlas.line_height_px() * eff_scale;
                    let tw = atlas.measure_str_width(text, eff_scale, letter_gap);
                    let left_w = atlas.measure_str_width("<", eff_scale, letter_gap);
                    let right_w = atlas.measure_str_width(">", eff_scale, letter_gap);
                    (
                        dmath::max(tw + left_w + right_w + pad_sm * 4.0, 48.0),
                        dmath::max(gh + pad_sm * 2.0, 28.0),
                    )
                } else {
                    let gw = (GLYPH_W as f32) * (*scale as f32);
                    let gh = (GLYPH_H as f32) * (*scale as f32);
                    let tw = measure_str_width(text, gw, gw + letter_gap);
                    // Space for "< " and " >" arrows
                    let arrow_w = (gw + letter_gap) * 4.0;
                    (
                        dmath::max(tw + arrow_w + pad_md * 2.0, 48.0),
                        dmath::max(gh + pad_sm * 2.0, 28.0),
                    )
                }
            }
            WidgetKind::Chip { label, scale, .. } => {
                if let Some(atlas) = &self.glyph_atlas {
                    let eff_scale = (*scale as f32) * atlas.base_scale();
                    let gh = atlas.line_height_px() * eff_scale;
                    let tw = atlas.measure_str_width(label, eff_scale, letter_gap);
                    (
                        dmath::max(tw + pad_md * 2.0, 32.0),
                        dmath::max(gh + pad_sm * 2.0, 26.0),
                    )
                } else {
                    let gw = (GLYPH_W as f32) * (*scale as f32);
                    let gh = (GLYPH_H as f32) * (*scale as f32);
                    let tw = measure_str_width(label, gw, gw + letter_gap);
                    (
                        dmath::max(tw + pad_md * 2.0, 32.0),
                        dmath::max(gh + pad_sm * 2.0, 26.0),
                    )
                }
            }
            WidgetKind::Check { label, scale, .. } => {
                if let Some(atlas) = &self.glyph_atlas {
                    let eff_scale = (*scale as f32) * atlas.base_scale();
                    let gh = atlas.line_height_px() * eff_scale;
                    let box_sz = dmath::max(gh + 4.0, 16.0);
                    let tw = atlas.measure_str_width(label, eff_scale, letter_gap);
                    (
                        dmath::max(box_sz + pad_sm + tw + pad_sm * 2.0, 28.0),
                        dmath::max(box_sz + pad_sm * 2.0, 28.0),
                    )
                } else {
                    let gw = (GLYPH_W as f32) * (*scale as f32);
                    let gh = (GLYPH_H as f32) * (*scale as f32);
                    let box_sz = dmath::max(gh + 4.0, 16.0);
                    let tw = measure_str_width(label, gw, gw + letter_gap);
                    (
                        dmath::max(box_sz + pad_sm + tw + pad_sm * 2.0, 28.0),
                        dmath::max(box_sz + pad_sm * 2.0, 28.0),
                    )
                }
            }
            WidgetKind::Slider { .. } => (140.0, 28.0),
            WidgetKind::Progress { .. } => (140.0, 16.0),
            WidgetKind::Radial { thickness_px, .. } => {
                let d = dmath::max(48.0, *thickness_px * 4.0);
                (d, d)
            }
            WidgetKind::Canvas { width, height, .. } | WidgetKind::Image { width, height, .. } => {
                (*width as f32, *height as f32)
            }
            WidgetKind::Scroll {
                content_w,
                content_h,
                ..
            } => (*content_w, *content_h),
        })
    }

    /// Places `id` and its visible descendants in pure unscrolled content coordinates
    /// (`scratch.rects`). Effective scrolled rects and clip rects are populated solely by
    /// `run_paint` (`paint_node`).
    fn place_node(&mut self, id: NodeId, rect: UiRect) {
        let idx = id.index();
        self.scratch.rects[idx] = rect;

        if !self.tree.nodes[idx].visible {
            return;
        }

        let padding = self.tree.nodes[idx].padding;
        self.scratch.layout_paddings[idx] = padding;
        let inner = UiRect::new(
            rect.x + padding[3],
            rect.y + padding[0],
            dmath::max(0.0, rect.w - padding[1] - padding[3]),
            dmath::max(0.0, rect.h - padding[0] - padding[2]),
        );

        // Clamp scroll offset to effective content extents for all visible Scroll containers
        // (including childless Scroll nodes with explicit content_w/content_h). Child placement
        // stays strictly in unscrolled content coordinates; `paint_node` applies the clamped
        // scroll translation in a single canonical pass so fresh layout and paint-only scrolling
        // produce bit-identical rects, hit testing, and raster output.
        if matches!(self.tree.nodes[idx].kind, WidgetKind::Scroll { .. }) {
            let (eff_cw, eff_ch) = self.effective_scroll_content(idx);
            if let WidgetKind::Scroll {
                offset_x, offset_y, ..
            } = &mut self.tree.nodes[idx].kind
            {
                let (nx, ny) = clamp_scroll_offsets(
                    *offset_x, *offset_y, eff_cw, eff_ch, rect.w, rect.h, padding,
                );
                *offset_x = nx;
                *offset_y = ny;
            }
        }

        // Warm TextWrapCache for built-in `wrap: true` labels at their final layout `inner.w`
        // (which may differ from `measure_leaf`'s `inner_avail_w` for `Auto`-width or Row/Grid
        // labels) so paint-only scrolling an initially clipped label into view never causes a
        // steady-state cache miss or heap allocation.
        if self.glyph_atlas.is_none()
            && !rect.is_empty()
            && let WidgetKind::Label {
                ref text,
                scale,
                wrap: true,
            } = self.tree.nodes[idx].kind
        {
            self.wrap_cache.wrap_lines(
                text,
                inner.w,
                scale,
                self.theme.typography.letter_gap_px,
                true,
            );
        }

        let child_start = self.tree.child_offsets[idx] as usize;
        let child_end = self.tree.child_offsets[idx + 1] as usize;
        if child_start == child_end {
            return;
        }

        let layout = self.tree.nodes[idx].layout;
        let gap = self.tree.nodes[idx].gap;
        let align = self.tree.nodes[idx].align;
        let justify = self.tree.nodes[idx].justify;

        match layout {
            Layout::Column => {
                let mut vis = 0usize;
                let mut fixed_h = 0.0_f32;
                let mut grow_sum = 0.0_f32;
                for ci in child_start..child_end {
                    let cid = self.tree.child_indices[ci];
                    let cn = &self.tree.nodes[cid.index()];
                    if !cn.visible {
                        continue;
                    }
                    if vis > 0 {
                        fixed_h += gap;
                    }
                    match cn.height {
                        SizeSpec::Grow(w) => grow_sum += w,
                        SizeSpec::Fixed(h) => fixed_h += h,
                        SizeSpec::Auto => fixed_h += self.scratch.intrinsic_h[cid.index()],
                    }
                    vis += 1;
                }
                if vis == 0 {
                    return;
                }
                let rem_h = dmath::max(0.0, inner.h - fixed_h);
                let (mut cur_y, extra_gap) =
                    justify_start_and_gap(inner.y, rem_h, grow_sum, vis, justify);

                for ci in child_start..child_end {
                    let cid = self.tree.child_indices[ci];
                    if !self.tree.nodes[cid.index()].visible {
                        continue;
                    }
                    let cw_spec = self.tree.nodes[cid.index()].width;
                    let ch_spec = self.tree.nodes[cid.index()].height;
                    let ch = match ch_spec {
                        SizeSpec::Grow(w) if grow_sum > 0.0 => rem_h * (w / grow_sum),
                        SizeSpec::Fixed(h) => h,
                        _ => self.scratch.intrinsic_h[cid.index()],
                    };
                    let cw = match cw_spec {
                        SizeSpec::Fixed(w) => w,
                        SizeSpec::Grow(_) => inner.w,
                        SizeSpec::Auto => {
                            if align == Align::Stretch {
                                inner.w
                            } else {
                                self.scratch.intrinsic_w[cid.index()]
                            }
                        }
                    };
                    let cx = align_offset(inner.x, inner.w, cw, align);
                    self.place_node(cid, UiRect::new(cx, cur_y, cw, ch));
                    cur_y += ch + gap + extra_gap;
                }
            }
            Layout::Row => {
                let mut vis = 0usize;
                let mut fixed_w = 0.0_f32;
                let mut grow_sum = 0.0_f32;
                for ci in child_start..child_end {
                    let cid = self.tree.child_indices[ci];
                    let cn = &self.tree.nodes[cid.index()];
                    if !cn.visible {
                        continue;
                    }
                    if vis > 0 {
                        fixed_w += gap;
                    }
                    match cn.width {
                        SizeSpec::Grow(w) => grow_sum += w,
                        SizeSpec::Fixed(w) => fixed_w += w,
                        SizeSpec::Auto => fixed_w += self.scratch.intrinsic_w[cid.index()],
                    }
                    vis += 1;
                }
                if vis == 0 {
                    return;
                }
                let rem_w = dmath::max(0.0, inner.w - fixed_w);
                let (mut cur_x, extra_gap) =
                    justify_start_and_gap(inner.x, rem_w, grow_sum, vis, justify);

                for ci in child_start..child_end {
                    let cid = self.tree.child_indices[ci];
                    if !self.tree.nodes[cid.index()].visible {
                        continue;
                    }
                    let cw_spec = self.tree.nodes[cid.index()].width;
                    let ch_spec = self.tree.nodes[cid.index()].height;
                    let cw = match cw_spec {
                        SizeSpec::Grow(w) if grow_sum > 0.0 => rem_w * (w / grow_sum),
                        SizeSpec::Fixed(w) => w,
                        _ => self.scratch.intrinsic_w[cid.index()],
                    };
                    let ch = match ch_spec {
                        SizeSpec::Fixed(h) => h,
                        SizeSpec::Grow(_) => inner.h,
                        SizeSpec::Auto => {
                            if align == Align::Stretch {
                                inner.h
                            } else {
                                self.scratch.intrinsic_h[cid.index()]
                            }
                        }
                    };
                    let cy = align_offset(inner.y, inner.h, ch, align);
                    self.place_node(cid, UiRect::new(cur_x, cy, cw, ch));
                    cur_x += cw + gap + extra_gap;
                }
            }
            Layout::Stack => {
                for ci in child_start..child_end {
                    let cid = self.tree.child_indices[ci];
                    if !self.tree.nodes[cid.index()].visible {
                        continue;
                    }
                    let cw_spec = self.tree.nodes[cid.index()].width;
                    let ch_spec = self.tree.nodes[cid.index()].height;
                    let cw = match cw_spec {
                        SizeSpec::Fixed(w) => w,
                        SizeSpec::Grow(_) => inner.w,
                        SizeSpec::Auto => {
                            if align == Align::Stretch {
                                inner.w
                            } else {
                                self.scratch.intrinsic_w[cid.index()]
                            }
                        }
                    };
                    let ch = match ch_spec {
                        SizeSpec::Fixed(h) => h,
                        SizeSpec::Grow(_) => inner.h,
                        SizeSpec::Auto => {
                            if align == Align::Stretch {
                                inner.h
                            } else {
                                self.scratch.intrinsic_h[cid.index()]
                            }
                        }
                    };
                    let cx = align_offset(inner.x, inner.w, cw, align);
                    let cy = align_offset(inner.y, inner.h, ch, align);
                    self.place_node(cid, UiRect::new(cx, cy, cw, ch));
                }
            }
            Layout::Grid { columns } => {
                let cols = (columns.max(1)) as usize;

                // Collect visible children into reusable scratch so recursive calls don't clobber buffers.
                let base_gc = self.scratch.grid_children.len();
                for ci in child_start..child_end {
                    let cid = self.tree.child_indices[ci];
                    if self.tree.nodes[cid.index()].visible {
                        self.scratch.grid_children.push(cid);
                    }
                }
                let count = self.scratch.grid_children.len() - base_gc;
                if count == 0 {
                    return;
                }
                let rows = count.div_ceil(cols);

                // Compute per-column natural widths into reusable stack slice of col_widths.
                let base_cw = self.scratch.col_widths.len();
                self.scratch.col_widths.resize(base_cw + cols, 0.0);
                for s in 0..count {
                    let c = s % cols;
                    let cid = self.scratch.grid_children[base_gc + s];
                    let nat_w = match self.tree.nodes[cid.index()].width {
                        SizeSpec::Fixed(w) => w,
                        _ => self.scratch.intrinsic_w[cid.index()],
                    };
                    let slot = base_cw + c;
                    self.scratch.col_widths[slot] =
                        dmath::max(self.scratch.col_widths[slot], nat_w);
                }

                let avail_cols_w = dmath::max(0.0, inner.w - gap * ((cols - 1) as f32));
                let mut nat_sum = 0.0_f32;
                for c in 0..cols {
                    nat_sum += self.scratch.col_widths[base_cw + c];
                }
                if nat_sum <= 0.0 {
                    let eq = avail_cols_w / (cols as f32);
                    for c in 0..cols {
                        self.scratch.col_widths[base_cw + c] = eq;
                    }
                } else if nat_sum > avail_cols_w {
                    let scale = avail_cols_w / nat_sum;
                    for c in 0..cols {
                        self.scratch.col_widths[base_cw + c] *= scale;
                    }
                } else if avail_cols_w > nat_sum {
                    let extra = (avail_cols_w - nat_sum) / (cols as f32);
                    for c in 0..cols {
                        self.scratch.col_widths[base_cw + c] += extra;
                    }
                }

                // Compute per-row natural heights & distribute extra height to rows with Grow height children.
                let base_rh = self.scratch.row_heights.len();
                self.scratch.row_heights.resize(base_rh + rows, 0.0);
                let mut grow_rows_count = 0usize;
                for r in 0..rows {
                    let row_start = r * cols;
                    let row_end = (row_start + cols).min(count);
                    let mut row_h = 0.0_f32;
                    let mut has_grow = false;
                    for s in row_start..row_end {
                        let cid = self.scratch.grid_children[base_gc + s];
                        let ch = match self.tree.nodes[cid.index()].height {
                            SizeSpec::Fixed(h) => h,
                            SizeSpec::Grow(_) => {
                                has_grow = true;
                                self.scratch.intrinsic_h[cid.index()]
                            }
                            SizeSpec::Auto => self.scratch.intrinsic_h[cid.index()],
                        };
                        row_h = dmath::max(row_h, ch);
                    }
                    self.scratch.row_heights[base_rh + r] = row_h;
                    if has_grow {
                        grow_rows_count += 1;
                    }
                }
                let avail_rows_h =
                    dmath::max(0.0, inner.h - gap * ((rows.saturating_sub(1)) as f32));
                let mut sum_rh = 0.0_f32;
                for r in 0..rows {
                    sum_rh += self.scratch.row_heights[base_rh + r];
                }
                if grow_rows_count > 0 && avail_rows_h > sum_rh {
                    let extra_h = (avail_rows_h - sum_rh) / (grow_rows_count as f32);
                    for r in 0..rows {
                        let row_start = r * cols;
                        let row_end = (row_start + cols).min(count);
                        let mut has_grow = false;
                        for s in row_start..row_end {
                            let cid = self.scratch.grid_children[base_gc + s];
                            if matches!(self.tree.nodes[cid.index()].height, SizeSpec::Grow(_)) {
                                has_grow = true;
                                break;
                            }
                        }
                        if has_grow {
                            self.scratch.row_heights[base_rh + r] += extra_h;
                        }
                    }
                }

                let mut row_y = inner.y;
                for r in 0..rows {
                    let row_start = r * cols;
                    let row_end = (row_start + cols).min(count);
                    let row_h = self.scratch.row_heights[base_rh + r];
                    let mut col_x = inner.x;
                    for s in row_start..row_end {
                        let c = s - row_start;
                        let cell_w = self.scratch.col_widths[base_cw + c];
                        let cid = self.scratch.grid_children[base_gc + s];
                        let cw = match self.tree.nodes[cid.index()].width {
                            SizeSpec::Fixed(w) => w,
                            SizeSpec::Grow(_) => cell_w,
                            SizeSpec::Auto => {
                                if align == Align::Stretch {
                                    cell_w
                                } else {
                                    dmath::min(self.scratch.intrinsic_w[cid.index()], cell_w)
                                }
                            }
                        };
                        let ch = match self.tree.nodes[cid.index()].height {
                            SizeSpec::Fixed(h) => h,
                            SizeSpec::Grow(_) => row_h,
                            SizeSpec::Auto => {
                                if align == Align::Stretch {
                                    row_h
                                } else {
                                    self.scratch.intrinsic_h[cid.index()]
                                }
                            }
                        };
                        let cx = align_offset(col_x, cell_w, cw, align);
                        let cy = align_offset(row_y, row_h, ch, align);
                        self.place_node(cid, UiRect::new(cx, cy, cw, ch));
                        col_x += cell_w + gap;
                    }
                    row_y += row_h + gap;
                }
                self.scratch.row_heights.truncate(base_rh);
                self.scratch.col_widths.truncate(base_cw);
                self.scratch.grid_children.truncate(base_gc);
            }
        }
    }

    fn run_paint(&mut self) -> Result<(), Error> {
        self.display_list.clear_with_font(
            self.viewport_w,
            self.viewport_h,
            self.font_revision(),
            self.font_hash(),
        );
        self.scratch.paint_order.clear();
        self.scratch.glyph_ink_bounds.fill(None);
        self.scratch.painted_scroll_offsets.fill((0.0, 0.0));

        // Record any canvases whose generation advanced since last paint (zero allocations).
        for (&id, buf) in &self.assets.canvases {
            if let Some(seen) = self.scratch.canvas_gen_seen.get_mut(&id) {
                if *seen != buf.generation {
                    *seen = buf.generation;
                    self.display_list.canvas_dirty.push(id);
                }
            } else {
                self.scratch.canvas_gen_seen.insert(id, buf.generation);
                self.display_list.canvas_dirty.push(id);
            }
        }

        let viewport = UiRect::new(0.0, 0.0, self.viewport_w, self.viewport_h);
        let roots_len = self.tree.roots.len();
        for r_idx in 0..roots_len {
            let root = self.tree.roots[r_idx];
            if !self.tree.nodes[root.index()].visible {
                continue;
            }
            self.paint_node(root, 0.0, 0.0, viewport)?;
        }
        Ok(())
    }

    fn paint_node(
        &mut self,
        id: NodeId,
        scroll_dx: f32,
        scroll_dy: f32,
        parent_clip: UiRect,
    ) -> Result<(), Error> {
        let idx = id.index();
        if !self.tree.nodes[idx].visible {
            return Ok(());
        }
        let base_rect = self.scratch.rects[idx];
        let rect = UiRect::new(
            base_rect.x + scroll_dx,
            base_rect.y + scroll_dy,
            base_rect.w,
            base_rect.h,
        );
        self.scratch.effective_rects[idx] = rect;
        let clip = parent_clip;
        self.scratch.clip_rects[idx] = clip;
        let visible_in_clip = !rect.is_empty() && !clip.is_empty();

        let is_focused = self.focused == Some(id);
        let is_hovered = self.hovered == Some(id);
        let is_active = self.active == Some(id);
        let padding = self.tree.nodes[idx].padding;
        let node_rad = self.tree.nodes[idx].radius;

        if visible_in_clip {
            if !rect.intersect(clip).is_empty() {
                self.scratch.paint_order.push(id);
            }

            let pal = self.theme.palette;
            let rad_default = self.theme.radii.sm;
            let pad_sm = self.theme.spacing.pad_sm;
            let pad_md = self.theme.spacing.pad_md;
            let border_px = self.theme.spacing.border_px;
            let letter_gap = self.theme.typography.letter_gap_px;
            let line_gap = self.theme.typography.line_gap_px;

            let node_bg = self.tree.nodes[idx].bg;
            let node_fg = self.tree.nodes[idx].fg;
            let node_border = self.tree.nodes[idx].border;
            let node_bw = self.tree.nodes[idx].border_width;

            match self.tree.nodes[idx].kind {
                WidgetKind::Box => {
                    if node_bg.is_some() || (node_border.is_some() && node_bw > 0.0) {
                        push_clipped_quad(
                            &mut self.display_list,
                            clip,
                            TextureRef::None,
                            UiQuad {
                                rect,
                                uv: [0.0; 4],
                                fill: node_bg.unwrap_or([0, 0, 0, 0]),
                                border: node_border.unwrap_or([0, 0, 0, 0]),
                                border_width: node_bw,
                                corner_radius: node_rad,
                                param0: 0.0,
                                param1: 0.0,
                                param2: 0.0,
                                kind: QuadKind::Rect,
                                node: id,
                            },
                        )?;
                    }
                }
                WidgetKind::Label { scale, wrap, .. } => {
                    if let Some(bg) = node_bg {
                        push_clipped_quad(
                            &mut self.display_list,
                            clip,
                            TextureRef::None,
                            UiQuad {
                                rect,
                                uv: [0.0; 4],
                                fill: bg,
                                border: node_border.unwrap_or([0, 0, 0, 0]),
                                border_width: node_bw,
                                corner_radius: node_rad,
                                param0: 0.0,
                                param1: 0.0,
                                param2: 0.0,
                                kind: QuadKind::Rect,
                                node: id,
                            },
                        )?;
                    }
                    let fg = node_fg.unwrap_or(pal.text);
                    let inner_w = dmath::max(0.0, rect.w - padding[1] - padding[3]);
                    let text_x = rect.x + padding[3];
                    let text_y = rect.y + padding[0];
                    let clip_y0 = clip.y.floor();
                    let clip_y1 = clip.bottom().ceil();
                    let clip_x1 = clip.right().ceil();
                    // Built-in 5x7 glyphs start at (text_x, text_y) with non-negative line and
                    // character advances, so text starting at/past the clip's bottom or right
                    // pixel boundary cannot intersect `clip`.
                    if self.glyph_atlas.is_some()
                        || (text_y.floor() < clip_y1 && text_x.floor() < clip_x1)
                    {
                        let (span_start, span_len, line_h) = {
                            let WidgetKind::Label { ref text, .. } = self.tree.nodes[idx].kind
                            else {
                                unreachable!()
                            };
                            if let Some(atlas) = &self.glyph_atlas {
                                let eff_scale = (scale as f32) * atlas.base_scale();
                                let (s, l, _) = self.wrap_cache.wrap_lines_with_font(
                                    text, inner_w, eff_scale, letter_gap, wrap, atlas,
                                )?;
                                (s, l, atlas.line_height_px() * eff_scale)
                            } else {
                                let (s, l, _) = self
                                    .wrap_cache
                                    .wrap_lines(text, inner_w, scale, letter_gap, wrap);
                                (s, l, (GLYPH_H as f32) * (scale as f32))
                            }
                        };
                        let has_atlas = self.glyph_atlas.is_some();
                        for li in 0..span_len {
                            let y = text_y + (li as f32) * (line_h + line_gap);
                            if !has_atlas {
                                if line_h <= 0.0 || y.floor() >= clip_y1 {
                                    break;
                                }
                                if (y + line_h).ceil() <= clip_y0 {
                                    continue;
                                }
                            }
                            let (b0, b1) = self.wrap_cache.line_spans[span_start + li];
                            self.emit_label_slice(
                                idx,
                                b0 as usize,
                                b1 as usize,
                                text_x,
                                y,
                                scale,
                                fg,
                                clip,
                                id,
                            )?;
                        }
                    }
                }
                WidgetKind::Button { scale, .. } => {
                    let bg = node_bg.unwrap_or(if is_active {
                        pal.control_active
                    } else if is_hovered {
                        pal.control_hover
                    } else {
                        pal.control_bg
                    });
                    let border = node_border.unwrap_or(pal.border);
                    let bw = if node_bw > 0.0 { node_bw } else { border_px };
                    let rad = if node_rad > 0.0 {
                        node_rad
                    } else {
                        rad_default
                    };
                    push_clipped_quad(
                        &mut self.display_list,
                        clip,
                        TextureRef::None,
                        UiQuad {
                            rect,
                            uv: [0.0; 4],
                            fill: bg,
                            border,
                            border_width: bw,
                            corner_radius: rad,
                            param0: 0.0,
                            param1: 0.0,
                            param2: 0.0,
                            kind: QuadKind::Rect,
                            node: id,
                        },
                    )?;
                    let fg = node_fg.unwrap_or(pal.text);
                    let (tw, gh) = {
                        let WidgetKind::Button { ref label, .. } = self.tree.nodes[idx].kind else {
                            unreachable!()
                        };
                        if let Some(atlas) = &self.glyph_atlas {
                            let eff_scale = (scale as f32) * atlas.base_scale();
                            (
                                atlas.measure_str_width(label, eff_scale, letter_gap),
                                atlas.line_height_px() * eff_scale,
                            )
                        } else {
                            let gw = (GLYPH_W as f32) * (scale as f32);
                            let gh = (GLYPH_H as f32) * (scale as f32);
                            let len_chars = label.chars().count();
                            let tw = if len_chars == 0 {
                                0.0
                            } else {
                                gw + ((len_chars - 1) as f32) * (gw + letter_gap)
                            };
                            (tw, gh)
                        }
                    };
                    let tx = rect.x + dmath::max(pad_sm, (rect.w - tw) * 0.5);
                    let ty = rect.y + dmath::max(0.0, (rect.h - gh) * 0.5);
                    self.emit_widget_text(idx, tx, ty, scale, fg, clip, id)?;
                }
                WidgetKind::Choice { scale, .. } => {
                    let bg = node_bg.unwrap_or(if is_active {
                        pal.control_active
                    } else if is_hovered {
                        pal.control_hover
                    } else {
                        pal.control_bg
                    });
                    let border = node_border.unwrap_or(pal.border);
                    let bw = if node_bw > 0.0 { node_bw } else { border_px };
                    let rad = if node_rad > 0.0 {
                        node_rad
                    } else {
                        rad_default
                    };
                    push_clipped_quad(
                        &mut self.display_list,
                        clip,
                        TextureRef::None,
                        UiQuad {
                            rect,
                            uv: [0.0; 4],
                            fill: bg,
                            border,
                            border_width: bw,
                            corner_radius: rad,
                            param0: 0.0,
                            param1: 0.0,
                            param2: 0.0,
                            kind: QuadKind::Rect,
                            node: id,
                        },
                    )?;
                    let fg = node_fg.unwrap_or(pal.text);
                    let (left_w, right_w, gh) = if let Some(atlas) = &self.glyph_atlas {
                        let eff_scale = (scale as f32) * atlas.base_scale();
                        (
                            atlas.measure_str_width("<", eff_scale, letter_gap),
                            atlas.measure_str_width(">", eff_scale, letter_gap),
                            atlas.line_height_px() * eff_scale,
                        )
                    } else {
                        let gw = (GLYPH_W as f32) * (scale as f32);
                        let gh = (GLYPH_H as f32) * (scale as f32);
                        (gw, gw, gh)
                    };
                    let ty = rect.y + dmath::max(0.0, (rect.h - gh) * 0.5);
                    self.emit_str_quads("<", rect.x + pad_sm, ty, scale, fg, clip, id)?;
                    self.emit_str_quads(
                        ">",
                        rect.right() - pad_sm - right_w,
                        ty,
                        scale,
                        fg,
                        clip,
                        id,
                    )?;
                    let tx = rect.x + pad_sm + left_w + pad_sm;
                    self.emit_widget_text(idx, tx, ty, scale, fg, clip, id)?;
                }
                WidgetKind::Chip {
                    selected, scale, ..
                } => {
                    let bg = node_bg.unwrap_or(if selected {
                        pal.accent
                    } else if is_hovered {
                        pal.control_hover
                    } else {
                        pal.surface_alt
                    });
                    let fg = node_fg.unwrap_or(if selected { pal.accent_fg } else { pal.text });
                    let rad = if node_rad > 0.0 {
                        node_rad
                    } else {
                        dmath::min(self.theme.radii.pill, rect.h * 0.5)
                    };
                    push_clipped_quad(
                        &mut self.display_list,
                        clip,
                        TextureRef::None,
                        UiQuad {
                            rect,
                            uv: [0.0; 4],
                            fill: bg,
                            border: node_border.unwrap_or(pal.border),
                            border_width: if node_bw > 0.0 { node_bw } else { border_px },
                            corner_radius: rad,
                            param0: 0.0,
                            param1: 0.0,
                            param2: 0.0,
                            kind: QuadKind::Rect,
                            node: id,
                        },
                    )?;
                    let gh = if let Some(atlas) = &self.glyph_atlas {
                        atlas.line_height_px() * ((scale as f32) * atlas.base_scale())
                    } else {
                        (GLYPH_H as f32) * (scale as f32)
                    };
                    let ty = rect.y + dmath::max(0.0, (rect.h - gh) * 0.5);
                    self.emit_widget_text(idx, rect.x + pad_md, ty, scale, fg, clip, id)?;
                }
                WidgetKind::Check { checked, scale, .. } => {
                    if let Some(bg) = node_bg {
                        push_clipped_quad(
                            &mut self.display_list,
                            clip,
                            TextureRef::None,
                            UiQuad {
                                rect,
                                uv: [0.0; 4],
                                fill: bg,
                                border: node_border.unwrap_or([0, 0, 0, 0]),
                                border_width: node_bw,
                                corner_radius: node_rad,
                                param0: 0.0,
                                param1: 0.0,
                                param2: 0.0,
                                kind: QuadKind::Rect,
                                node: id,
                            },
                        )?;
                    }
                    let gh = if let Some(atlas) = &self.glyph_atlas {
                        atlas.line_height_px() * ((scale as f32) * atlas.base_scale())
                    } else {
                        (GLYPH_H as f32) * (scale as f32)
                    };
                    let box_sz =
                        dmath::min(dmath::max(gh + 2.0, 14.0), dmath::max(8.0, rect.h - 4.0));
                    let bx = rect.x + pad_sm;
                    let by = rect.y + dmath::max(0.0, (rect.h - box_sz) * 0.5);
                    push_clipped_quad(
                        &mut self.display_list,
                        clip,
                        TextureRef::None,
                        UiQuad {
                            rect: UiRect::new(bx, by, box_sz, box_sz),
                            uv: [0.0; 4],
                            fill: if checked { pal.accent } else { pal.track_bg },
                            border: pal.border,
                            border_width: border_px,
                            corner_radius: 2.0,
                            param0: 0.0,
                            param1: 0.0,
                            param2: 0.0,
                            kind: QuadKind::Rect,
                            node: id,
                        },
                    )?;
                    if checked {
                        let inset = 3.0_f32;
                        let mark = UiRect::new(
                            bx + inset,
                            by + inset,
                            dmath::max(2.0, box_sz - inset * 2.0),
                            dmath::max(2.0, box_sz - inset * 2.0),
                        );
                        push_clipped_quad(
                            &mut self.display_list,
                            clip,
                            TextureRef::None,
                            UiQuad {
                                rect: mark,
                                uv: [0.0; 4],
                                fill: pal.accent_fg,
                                border: [0, 0, 0, 0],
                                border_width: 0.0,
                                corner_radius: 1.0,
                                param0: 0.0,
                                param1: 0.0,
                                param2: 0.0,
                                kind: QuadKind::Rect,
                                node: id,
                            },
                        )?;
                    }
                    let fg = node_fg.unwrap_or(pal.text);
                    let ty = rect.y + dmath::max(0.0, (rect.h - gh) * 0.5);
                    self.emit_widget_text(idx, bx + box_sz + pad_sm, ty, scale, fg, clip, id)?;
                }
                WidgetKind::Slider {
                    value, min, max, ..
                } => {
                    let span64 = f64::from(max) - f64::from(min);
                    let t = if span64 > 0.0 {
                        dmath::clamp(
                            ((f64::from(value) - f64::from(min)) / span64) as f32,
                            0.0,
                            1.0,
                        )
                    } else {
                        0.0
                    };
                    let thumb_sz = dmath::max(4.0, dmath::min(rect.h - 4.0, 16.0));
                    let inset = dmath::max(6.0, thumb_sz * 0.5);
                    let track_h = dmath::min(8.0, dmath::max(4.0, rect.h * 0.3));
                    let track_y = rect.y + (rect.h - track_h) * 0.5;
                    let track_rect = UiRect::new(
                        rect.x + inset,
                        track_y,
                        dmath::max(4.0, rect.w - inset * 2.0),
                        track_h,
                    );
                    push_clipped_quad(
                        &mut self.display_list,
                        clip,
                        TextureRef::None,
                        UiQuad {
                            rect: track_rect,
                            uv: [0.0; 4],
                            fill: node_bg.unwrap_or(pal.track_bg),
                            border: node_border.unwrap_or(pal.border),
                            border_width: border_px,
                            corner_radius: track_h * 0.5,
                            param0: 0.0,
                            param1: 0.0,
                            param2: 0.0,
                            kind: QuadKind::Rect,
                            node: id,
                        },
                    )?;
                    let fill_w = track_rect.w * t;
                    if fill_w > 0.0 {
                        push_clipped_quad(
                            &mut self.display_list,
                            clip,
                            TextureRef::None,
                            UiQuad {
                                rect: UiRect::new(track_rect.x, track_rect.y, fill_w, track_rect.h),
                                uv: [0.0; 4],
                                fill: node_fg.unwrap_or(pal.track_fill),
                                border: [0, 0, 0, 0],
                                border_width: 0.0,
                                corner_radius: track_h * 0.5,
                                param0: 0.0,
                                param1: 0.0,
                                param2: 0.0,
                                kind: QuadKind::Rect,
                                node: id,
                            },
                        )?;
                    }
                    let thumb_x = track_rect.x + fill_w - thumb_sz * 0.5;
                    let thumb_y = rect.y + (rect.h - thumb_sz) * 0.5;
                    push_clipped_quad(
                        &mut self.display_list,
                        clip,
                        TextureRef::None,
                        UiQuad {
                            rect: UiRect::new(thumb_x, thumb_y, thumb_sz, thumb_sz),
                            uv: [0.0; 4],
                            fill: if is_active || is_focused {
                                pal.accent
                            } else {
                                pal.text
                            },
                            border: pal.surface,
                            border_width: border_px,
                            corner_radius: thumb_sz * 0.5,
                            param0: 0.0,
                            param1: 0.0,
                            param2: 0.0,
                            kind: QuadKind::Rect,
                            node: id,
                        },
                    )?;
                }
                WidgetKind::Progress { value } => {
                    let rad = if node_rad > 0.0 {
                        node_rad
                    } else {
                        rect.h * 0.5
                    };
                    push_clipped_quad(
                        &mut self.display_list,
                        clip,
                        TextureRef::None,
                        UiQuad {
                            rect,
                            uv: [0.0; 4],
                            fill: node_bg.unwrap_or(pal.track_bg),
                            border: node_border.unwrap_or(pal.border),
                            border_width: border_px,
                            corner_radius: rad,
                            param0: 0.0,
                            param1: 0.0,
                            param2: 0.0,
                            kind: QuadKind::Rect,
                            node: id,
                        },
                    )?;
                    let fill_w = rect.w * dmath::clamp(value, 0.0, 1.0);
                    if fill_w > 0.0 {
                        push_clipped_quad(
                            &mut self.display_list,
                            clip,
                            TextureRef::None,
                            UiQuad {
                                rect: UiRect::new(rect.x, rect.y, fill_w, rect.h),
                                uv: [0.0; 4],
                                fill: node_fg.unwrap_or(pal.track_fill),
                                border: [0, 0, 0, 0],
                                border_width: 0.0,
                                corner_radius: rad,
                                param0: 0.0,
                                param1: 0.0,
                                param2: 0.0,
                                kind: QuadKind::Rect,
                                node: id,
                            },
                        )?;
                    }
                }
                WidgetKind::Radial {
                    value,
                    start_angle_rad,
                    sweep_rad,
                    thickness_px,
                } => {
                    // Background full ring
                    push_clipped_quad(
                        &mut self.display_list,
                        clip,
                        TextureRef::None,
                        UiQuad {
                            rect,
                            uv: [0.0; 4],
                            fill: node_bg.unwrap_or(pal.track_bg),
                            border: [0, 0, 0, 0],
                            border_width: 0.0,
                            corner_radius: 0.0,
                            param0: start_angle_rad,
                            param1: sweep_rad,
                            param2: thickness_px,
                            kind: QuadKind::RadialRing,
                            node: id,
                        },
                    )?;
                    // Active filled arc
                    let fill_sweep = sweep_rad * dmath::clamp(value, 0.0, 1.0);
                    if fill_sweep > 0.0 {
                        push_clipped_quad(
                            &mut self.display_list,
                            clip,
                            TextureRef::None,
                            UiQuad {
                                rect,
                                uv: [0.0; 4],
                                fill: node_fg.unwrap_or(pal.track_fill),
                                border: [0, 0, 0, 0],
                                border_width: 0.0,
                                corner_radius: 0.0,
                                param0: start_angle_rad,
                                param1: fill_sweep,
                                param2: thickness_px,
                                kind: QuadKind::RadialRing,
                                node: id,
                            },
                        )?;
                    }
                }
                WidgetKind::Canvas { id: cid, .. } => {
                    push_clipped_quad(
                        &mut self.display_list,
                        clip,
                        TextureRef::Canvas(cid),
                        UiQuad {
                            rect,
                            uv: [0.0, 0.0, 1.0, 1.0],
                            fill: node_fg.unwrap_or([255, 255, 255, 255]),
                            border: node_border.unwrap_or([0, 0, 0, 0]),
                            border_width: node_bw,
                            corner_radius: node_rad,
                            param0: cid as f32,
                            param1: 0.0,
                            param2: 0.0,
                            kind: QuadKind::Canvas,
                            node: id,
                        },
                    )?;
                }
                WidgetKind::Image { id: iid, .. } => {
                    push_clipped_quad(
                        &mut self.display_list,
                        clip,
                        TextureRef::Image(iid),
                        UiQuad {
                            rect,
                            uv: [0.0, 0.0, 1.0, 1.0],
                            fill: node_fg.unwrap_or([255, 255, 255, 255]),
                            border: node_border.unwrap_or([0, 0, 0, 0]),
                            border_width: node_bw,
                            corner_radius: node_rad,
                            param0: iid as f32,
                            param1: 0.0,
                            param2: 0.0,
                            kind: QuadKind::Image,
                            node: id,
                        },
                    )?;
                }
                WidgetKind::Scroll { .. } => {
                    if node_bg.is_some() || (node_border.is_some() && node_bw > 0.0) {
                        push_clipped_quad(
                            &mut self.display_list,
                            clip,
                            TextureRef::None,
                            UiQuad {
                                rect,
                                uv: [0.0; 4],
                                fill: node_bg.unwrap_or([0, 0, 0, 0]),
                                border: node_border.unwrap_or([0, 0, 0, 0]),
                                border_width: node_bw,
                                corner_radius: node_rad,
                                param0: 0.0,
                                param1: 0.0,
                                param2: 0.0,
                                kind: QuadKind::Rect,
                                node: id,
                            },
                        )?;
                    }
                }
            }
        }

        // Compute dynamic child clip from scrolled rect so nested Scroll/clip_children
        // stay exact during paint-only scroll updates, and ALWAYS recurse into children
        // so clipped descendants still have exact effective_rects and clip_rects.
        let inner = UiRect::new(
            rect.x + padding[3],
            rect.y + padding[0],
            dmath::max(0.0, rect.w - padding[1] - padding[3]),
            dmath::max(0.0, rect.h - padding[0] - padding[2]),
        );
        let clip_kids = self.tree.nodes[idx].clip_children
            || matches!(self.tree.nodes[idx].kind, WidgetKind::Scroll { .. });
        let child_clip = if clip_kids {
            clip.intersect(inner)
        } else {
            clip
        };

        let child_start = self.tree.child_offsets[idx] as usize;
        let child_end = self.tree.child_offsets[idx + 1] as usize;
        let (next_dx, next_dy) = match self.tree.nodes[idx].kind {
            WidgetKind::Scroll {
                offset_x, offset_y, ..
            } => {
                self.scratch.painted_scroll_offsets[idx] =
                    (canon_f32(offset_x), canon_f32(offset_y));
                (scroll_dx - offset_x, scroll_dy - offset_y)
            }
            _ => (scroll_dx, scroll_dy),
        };
        for ci in child_start..child_end {
            let cid = self.tree.child_indices[ci];
            self.paint_node(cid, next_dx, next_dy, child_clip)?;
        }

        // Scrollbar thumb painted as an overlay after descendants, clipped to the Scroll
        // viewport and its ancestors (`clip.intersect(rect)`), so full-width opaque rows
        // cannot hide it while right-hand padding gutters remain visible.
        if visible_in_clip
            && let WidgetKind::Scroll {
                offset_y,
                show_bar: true,
                ..
            } = self.tree.nodes[idx].kind
        {
            let (_, eff_content_h) = self.effective_scroll_content(idx);
            let inner_h = dmath::max(0.0, rect.h - padding[0] - padding[2]);
            if eff_content_h > inner_h + 0.5 && inner_h > 4.0 {
                let bar_w = dmath::min(self.theme.spacing.scrollbar_px, rect.w * 0.25);
                let bar_x = rect.right() - bar_w - 1.0;
                if bar_w > 0.0 && bar_x >= rect.x {
                    let bar_y = rect.y + padding[0];
                    let ratio = dmath::clamp(inner_h / eff_content_h, 0.1, 1.0);
                    let thumb_h = dmath::min(inner_h, dmath::max(12.0, inner_h * ratio));
                    let max_off = eff_content_h - inner_h;
                    let t = dmath::clamp(offset_y / max_off, 0.0, 1.0);
                    let thumb_y = bar_y + (inner_h - thumb_h) * t;
                    let thumb_clip = clip.intersect(rect);
                    push_clipped_quad(
                        &mut self.display_list,
                        thumb_clip,
                        TextureRef::None,
                        UiQuad {
                            rect: UiRect::new(bar_x, thumb_y, bar_w, thumb_h),
                            uv: [0.0; 4],
                            fill: self.theme.palette.border,
                            border: [0, 0, 0, 0],
                            border_width: 0.0,
                            corner_radius: bar_w * 0.5,
                            param0: 0.0,
                            param1: 0.0,
                            param2: 0.0,
                            kind: QuadKind::Rect,
                            node: id,
                        },
                    )?;
                }
            }
        }

        // Focus ring painted on top of focused node.
        if visible_in_clip && is_focused && self.theme.focus.ring_width_px > 0.0 {
            let off = self.theme.focus.ring_offset_px;
            let ring_rect = UiRect::new(
                rect.x - off,
                rect.y - off,
                rect.w + off * 2.0,
                rect.h + off * 2.0,
            );
            push_clipped_quad(
                &mut self.display_list,
                clip,
                TextureRef::None,
                UiQuad {
                    rect: ring_rect,
                    uv: [0.0; 4],
                    fill: [0, 0, 0, 0],
                    border: self.theme.focus.ring_color,
                    border_width: self.theme.focus.ring_width_px,
                    corner_radius: node_rad + off,
                    param0: 0.0,
                    param1: 0.0,
                    param2: 0.0,
                    kind: QuadKind::Rect,
                    node: id,
                },
            )?;
        }

        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_label_slice(
        &mut self,
        node_idx: usize,
        b0: usize,
        b1: usize,
        x: f32,
        y: f32,
        scale: u8,
        fg: [u8; 4],
        clip: UiRect,
        node_id: NodeId,
    ) -> Result<(), Error> {
        let WidgetKind::Label { ref text, .. } = self.tree.nodes[node_idx].kind else {
            return Ok(());
        };
        let slice = &text[b0..b1];
        let ink_bounds = self.scratch.glyph_ink_bounds.get_mut(node_idx);
        emit_glyph_run(
            slice,
            x,
            y,
            scale,
            self.theme.typography.letter_gap_px,
            fg,
            clip,
            node_id,
            &self.font_atlas,
            self.glyph_atlas.as_ref(),
            ink_bounds,
            &mut self.display_list,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_widget_text(
        &mut self,
        node_idx: usize,
        x: f32,
        y: f32,
        scale: u8,
        fg: [u8; 4],
        clip: UiRect,
        node_id: NodeId,
    ) -> Result<(), Error> {
        let s: &str = match &self.tree.nodes[node_idx].kind {
            WidgetKind::Button { label, .. }
            | WidgetKind::Chip { label, .. }
            | WidgetKind::Check { label, .. } => label.as_str(),
            WidgetKind::Choice {
                options, selected, ..
            } => options
                .get(*selected as usize)
                .map(String::as_str)
                .unwrap_or(""),
            _ => "",
        };
        let ink_bounds = self.scratch.glyph_ink_bounds.get_mut(node_idx);
        emit_glyph_run(
            s,
            x,
            y,
            scale,
            self.theme.typography.letter_gap_px,
            fg,
            clip,
            node_id,
            &self.font_atlas,
            self.glyph_atlas.as_ref(),
            ink_bounds,
            &mut self.display_list,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_str_quads(
        &mut self,
        s: &str,
        x: f32,
        y: f32,
        scale: u8,
        fg: [u8; 4],
        clip: UiRect,
        node_id: NodeId,
    ) -> Result<(), Error> {
        let ink_bounds = self.scratch.glyph_ink_bounds.get_mut(node_id.index());
        emit_glyph_run(
            s,
            x,
            y,
            scale,
            self.theme.typography.letter_gap_px,
            fg,
            clip,
            node_id,
            &self.font_atlas,
            self.glyph_atlas.as_ref(),
            ink_bounds,
            &mut self.display_list,
        )
    }
}

/// Returns `true` iff `quad_rect` can touch at least one integer pixel inside `clip`'s
/// rasterized scissor envelope (`[floor(x)..ceil(right), floor(y)..ceil(bottom)]`),
/// matching `raster::clip_rect_i32` and `raster::draw_quad` so culled quads are
/// guaranteed to shade zero pixels even under fractional scissor coordinates.
#[inline]
fn quad_touches_clip(quad_rect: UiRect, clip: UiRect) -> bool {
    if quad_rect.is_empty() || clip.is_empty() {
        return false;
    }
    quad_rect.x.floor() < clip.right().ceil()
        && quad_rect.right().ceil() > clip.x.floor()
        && quad_rect.y.floor() < clip.bottom().ceil()
        && quad_rect.bottom().ceil() > clip.y.floor()
}

#[inline]
fn push_clipped_quad(
    display_list: &mut UiDisplayList,
    clip: UiRect,
    texture: TextureRef,
    quad: UiQuad,
) -> Result<(), Error> {
    if !quad_touches_clip(quad.rect, clip) {
        return Ok(());
    }
    display_list.push_quad(clip, texture, quad)
}

#[allow(clippy::too_many_arguments)]
fn emit_glyph_run(
    s: &str,
    x: f32,
    y: f32,
    scale: u8,
    letter_gap_px: f32,
    fg: [u8; 4],
    clip: UiRect,
    node_id: NodeId,
    font_atlas: &FontAtlas,
    glyph_atlas: Option<&GlyphAtlas>,
    mut ink_bounds: Option<&mut Option<(f32, f32, f32, f32)>>,
    display_list: &mut UiDisplayList,
) -> Result<(), Error> {
    if let Some(atlas) = glyph_atlas {
        let eff_scale = (scale as f32) * atlas.base_scale();
        let baseline = atlas.baseline_px();
        let mut pen = 0.0_f32;
        for (i, ch) in s.chars().enumerate() {
            if i > 0 {
                pen += letter_gap_px;
            }
            let slot = atlas.glyph_slot(ch);
            let entry = &atlas.glyphs()[slot as usize];
            let m = entry.metrics;
            if m.is_drawable() {
                let qx = x + (pen + m.bearing_x_px * eff_scale);
                let qy = y + (baseline - m.bearing_y_px) * eff_scale;
                let qw = m.width_px * eff_scale;
                let qh = m.height_px * eff_scale;
                let qrect = UiRect::new(qx, qy, qw, qh);
                if !qrect.is_empty()
                    && let Some(slot_bounds) = ink_bounds.as_deref_mut()
                {
                    let (ql, qt, qr, qb) = (qrect.x, qrect.y, qrect.right(), qrect.bottom());
                    *slot_bounds = Some(match *slot_bounds {
                        None => (ql, qt, qr, qb),
                        Some((l, t, r, b)) => (
                            dmath::min(l, ql),
                            dmath::min(t, qt),
                            dmath::max(r, qr),
                            dmath::max(b, qb),
                        ),
                    });
                }
                push_clipped_quad(
                    display_list,
                    clip,
                    TextureRef::FontAtlas,
                    UiQuad {
                        rect: qrect,
                        uv: entry.uv,
                        fill: fg,
                        border: [0, 0, 0, 0],
                        border_width: 0.0,
                        corner_radius: 0.0,
                        param0: slot as f32,
                        param1: eff_scale,
                        param2: 0.0,
                        kind: QuadKind::Glyph,
                        node: node_id,
                    },
                )?;
            }
            pen += m.advance_px * eff_scale;
        }
        return Ok(());
    }

    if clip.is_empty() {
        return Ok(());
    }
    let gw = (GLYPH_W as f32) * (scale as f32);
    let gh = (GLYPH_H as f32) * (scale as f32);
    if gw <= 0.0 || gh <= 0.0 {
        return Ok(());
    }
    let clip_y0 = clip.y.floor();
    let clip_y1 = clip.bottom().ceil();
    if y.floor() >= clip_y1 || (y + gh).ceil() <= clip_y0 {
        return Ok(());
    }
    let clip_x0 = clip.x.floor();
    let clip_x1 = clip.right().ceil();
    let adv = gw + letter_gap_px;
    let mut cx = x;
    for ch in s.chars() {
        if cx.floor() >= clip_x1 {
            break;
        }
        let g_idx = glyph_index(ch);
        if ch != ' ' && (cx + gw).ceil() > clip_x0 {
            let uv = font_atlas.uvs[g_idx];
            display_list.push_quad(
                clip,
                TextureRef::FontAtlas,
                UiQuad {
                    rect: UiRect::new(cx, y, gw, gh),
                    uv,
                    fill: fg,
                    border: [0, 0, 0, 0],
                    border_width: 0.0,
                    corner_radius: 0.0,
                    param0: g_idx as f32,
                    param1: scale as f32,
                    param2: 0.0,
                    kind: QuadKind::Glyph,
                    node: node_id,
                },
            )?;
        }
        cx += adv;
    }
    Ok(())
}

pub(crate) fn validate_viewport(w: f32, h: f32) -> Result<(), Error> {
    if !w.is_finite() || !h.is_finite() || w <= 0.0 || h <= 0.0 || w > 16_384.0 || h > 16_384.0 {
        return Err(ui_err(format!(
            "UI viewport {w}x{h} out of range (0.0..=16384.0]"
        )));
    }
    Ok(())
}

/// Clamps `(offset_x, offset_y)` to a `Scroll` node's effective content extents using the
/// exact inner-rect subtraction order (`w - padding[1] - padding[3]`, `h - padding[0] - padding[2]`)
/// so `set_scroll_offset` (once `DIRTY_TREE | DIRTY_LAYOUT` are clear) and fresh `place_node`
/// layout agree bit-for-bit.
pub(crate) fn clamp_scroll_offsets(
    offset_x: f32,
    offset_y: f32,
    eff_cw: f32,
    eff_ch: f32,
    rect_w: f32,
    rect_h: f32,
    padding: [f32; 4],
) -> (f32, f32) {
    let view_w = dmath::max(0.0, rect_w - padding[1] - padding[3]);
    let view_h = dmath::max(0.0, rect_h - padding[0] - padding[2]);
    let max_x = dmath::max(0.0, eff_cw - view_w);
    let max_y = dmath::max(0.0, eff_ch - view_h);
    (
        canon_f32(dmath::clamp(offset_x, 0.0, max_x)),
        canon_f32(dmath::clamp(offset_y, 0.0, max_y)),
    )
}

fn align_offset(start: f32, avail: f32, size: f32, align: Align) -> f32 {
    match align {
        Align::Start | Align::Stretch => start,
        Align::Center => start + (avail - size) * 0.5,
        Align::End => start + (avail - size),
    }
}

fn justify_start_and_gap(
    start: f32,
    rem: f32,
    grow_sum: f32,
    count: usize,
    justify: Justify,
) -> (f32, f32) {
    if grow_sum > 0.0 || rem <= 0.0 {
        return (start, 0.0);
    }
    match justify {
        Justify::Start => (start, 0.0),
        Justify::Center => (start + rem * 0.5, 0.0),
        Justify::End => (start + rem, 0.0),
        Justify::SpaceBetween => {
            if count > 1 {
                (start, rem / ((count - 1) as f32))
            } else {
                (start, 0.0)
            }
        }
    }
}
