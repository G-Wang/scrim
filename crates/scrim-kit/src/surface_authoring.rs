//! Opt-in offline WGSL authoring helper for [`scrim_render_ir::SurfaceShaderData`].
//!
//! Keeps annotated, multi-fragment procedural surface hooks readable without relaxing
//! `scrim-render-ir`'s `MAX_SURFACE_SHADER_BYTES` (`16 KiB`) cap or altering any raw,
//! serialized, or hashed render-IR contract.
//!
//! # Guarantees
//! - **Bounded authoring input:** Rejects inputs above [`MAX_AUTHORING_FRAGMENTS`] (`64`)
//!   fragments, [`MAX_AUTHORING_WGSL_BYTES`] (`256 KiB`) total raw bytes, or
//!   [`MAX_FRAGMENT_NAME_BYTES`] (`256`) bytes per fragment name, plus duplicate/blank
//!   fragment names and the same disallowed control, bidi, and Unicode line-break scalars
//!   rejected by [`SurfaceShaderData::new`].
//! - **Spec-compliant, token-preserving compaction:** Normalizes `\r\n`/`\r` to `\n`,
//!   strips `//` line comments and arbitrarily nested `/* /* */ */` block comments per
//!   fragment (rejecting unclosed comments with exact fragment, line, and column), strips
//!   indentation and redundant blankspace while inserting the minimal single space needed to
//!   prevent every WGSL token-fusion pair (identifiers, hex/decimal/float literals, `.`,
//!   comment openers `//`/`/*`, and all 2-/3-char operators), and emits one compact line per
//!   non-empty original source line so Naga's inline expression diagnostics stay separate from
//!   enclosing function declaration spans.
//! - **Exact diagnostic source map:** [`SurfaceSourceMap`] maps every compact 1-based line
//!   and 1-based Unicode scalar (`char`) column (and exclusive end column) back to the
//!   original fragment name, line, and scalar column, composing directly with
//!   [`scrim_render_ir::parse_surface_diagnostic_spans`].
//! - **Unmodified render-IR validation:** [`build_surface_shader_from_fragments`] and
//!   [`build_surface_shader`] feed the compacted WGSL through [`SurfaceShaderData::new`],
//!   returning an actionable `E-RENDER` budget breakdown naming the largest contributing
//!   fragments whenever the compacted output still exceeds [`MAX_SURFACE_SHADER_BYTES`].

use scrim_core::Error;
use scrim_render_ir::{
    MAX_SURFACE_SHADER_BYTES, SurfaceDiagnosticSpan, SurfaceDiagnosticSpanRole, SurfaceShaderData,
    parse_surface_diagnostic_spans,
};
use std::collections::BTreeSet;

/// Maximum total raw UTF-8 authoring bytes accepted across all fragments (`256 KiB`).
pub const MAX_AUTHORING_WGSL_BYTES: usize = 256 * 1024;

/// Maximum number of named WGSL fragments accepted in a single authoring pass.
pub const MAX_AUTHORING_FRAGMENTS: usize = 64;

/// Maximum UTF-8 byte length of a single fragment name.
pub const MAX_FRAGMENT_NAME_BYTES: usize = 256;

const MAX_OVERSIZED_REPORT_FRAGMENTS: usize = 5;

#[inline]
fn authoring_err(msg: impl Into<String>) -> Error {
    Error::new("E-RENDER", msg)
}

/// One named WGSL source fragment to compact and assemble into a single [`SurfaceShaderData`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SurfaceShaderFragment<'a> {
    /// Human-readable unique fragment identifier (e.g. `"helpers.wgsl"` or `"eval_surface.wgsl"`).
    pub name: &'a str,
    /// Raw WGSL source text for this fragment.
    pub source: &'a str,
}

impl<'a> SurfaceShaderFragment<'a> {
    /// Constructs a named WGSL authoring fragment.
    #[inline]
    #[must_use]
    pub const fn new(name: &'a str, source: &'a str) -> Self {
        Self { name, source }
    }
}

/// Per-fragment byte accounting produced by [`compact_surface_fragments`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FragmentByteBudget {
    /// Unique fragment name supplied by the caller.
    pub name: String,
    /// Original UTF-8 byte length before line-ending normalization.
    pub raw_bytes: usize,
    /// UTF-8 byte length after `\r\n` / `\r` -> `\n` normalization.
    pub normalized_bytes: usize,
    /// Compacted UTF-8 byte length emitted for this fragment's own tokens, required spaces,
    /// and internal line breaks (excluding inter-fragment joining newlines).
    ///
    /// Note: on malformed inputs with invalid adjacent tokens (e.g. `0x1x` or `1.x`), minimal
    /// token-separation guards may insert a space so `compact_bytes` can exceed `normalized_bytes`.
    pub compact_bytes: usize,
    /// Number of non-empty compacted lines emitted for this fragment.
    pub non_empty_lines: usize,
}

/// Aggregate and per-fragment single-hook byte budget summary.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SurfaceShaderAuthoringReport {
    /// Per-fragment byte breakdown in caller-supplied fragment order.
    pub fragments: Vec<FragmentByteBudget>,
    /// Sum of `raw_bytes` across all fragments.
    pub raw_bytes: usize,
    /// Sum of `normalized_bytes` across all fragments.
    pub normalized_bytes: usize,
    /// Joining `'\n'` separator bytes inserted between non-empty fragments.
    pub inter_fragment_bytes: usize,
    /// Final compacted UTF-8 byte length (`sum(fragments[i].compact_bytes) + inter_fragment_bytes`).
    ///
    /// Note: on malformed inputs with invalid adjacent tokens (e.g. `0x1x` -> `0x1 x`), minimal
    /// token-separation guards may insert a space so `compact_bytes` can exceed `normalized_bytes`.
    pub compact_bytes: usize,
    /// Single-hook render-IR limit ([`MAX_SURFACE_SHADER_BYTES`], `16_384`).
    pub max_bytes: usize,
    /// Remaining single-hook byte headroom (`max_bytes.saturating_sub(compact_bytes)`).
    pub remaining_bytes: usize,
    /// Bytes over budget when `compact_bytes > max_bytes` (`compact_bytes.saturating_sub(max_bytes)`).
    pub excess_bytes: usize,
}

impl SurfaceShaderAuthoringReport {
    /// Returns `true` when `compact_bytes <= max_bytes`.
    #[inline]
    #[must_use]
    pub fn is_within_budget(&self) -> bool {
        self.compact_bytes <= self.max_bytes
    }

    /// Returns up to `limit` fragments sorted deterministically by largest `compact_bytes`
    /// first, breaking ties by `normalized_bytes` desc, `raw_bytes` desc, then `name` asc.
    #[must_use]
    pub fn largest_fragments(&self, limit: usize) -> Vec<&FragmentByteBudget> {
        let mut ranked: Vec<&FragmentByteBudget> = self.fragments.iter().collect();
        ranked.sort_by(|a, b| {
            b.compact_bytes
                .cmp(&a.compact_bytes)
                .then_with(|| b.normalized_bytes.cmp(&a.normalized_bytes))
                .then_with(|| b.raw_bytes.cmp(&a.raw_bytes))
                .then_with(|| a.name.cmp(&b.name))
        });
        ranked.truncate(limit);
        ranked
    }
}

/// Original fragment and 1-based line mapped from a compacted WGSL line.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OriginalLineLocation {
    /// 0-based index into the caller's fragment slice.
    pub fragment_index: usize,
    /// Name of the originating fragment.
    pub fragment_name: String,
    /// 1-based line number in the originating fragment (after LF normalization).
    pub line: u32,
}

/// Original fragment, 1-based line, and 1-based Unicode scalar (`char`) column.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OriginalSourceLocation {
    /// 0-based index into the caller's fragment slice.
    pub fragment_index: usize,
    /// Name of the originating fragment.
    pub fragment_name: String,
    /// 1-based line number in the originating fragment (after LF normalization).
    pub line: u32,
    /// 1-based Unicode scalar (`char`) column in the originating line.
    pub col: u32,
}

/// A [`SurfaceDiagnosticSpan`] remapped from compacted WGSL back to its original fragment
/// line and 1-based Unicode scalar column range.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RemappedSurfaceDiagnosticSpan {
    /// Diagnostic role preserved from [`SurfaceDiagnosticSpan::role`].
    pub role: SurfaceDiagnosticSpanRole,
    /// 1-based line number in the compacted WGSL snippet.
    pub compact_line: u32,
    /// 1-based Unicode scalar start column in the compacted WGSL snippet.
    pub compact_col: u32,
    /// Optional 1-based exclusive Unicode scalar end column in the compacted WGSL snippet.
    pub compact_end: Option<u32>,
    /// Original fragment name, 1-based line, and 1-based Unicode scalar start column.
    pub origin: OriginalSourceLocation,
    /// Optional 1-based exclusive Unicode scalar end column on `origin.line`.
    pub end_col: Option<u32>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct TokenColMap {
    compact_start: u32,
    compact_end: u32,
    orig_start: u32,
    orig_end: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct CompactLineMap {
    fragment_index: usize,
    orig_line: u32,
    tokens: Vec<TokenColMap>,
}

impl CompactLineMap {
    fn remap_start_col(&self, compact_col: u32) -> Option<u32> {
        if compact_col == 0 {
            return None;
        }
        let last = self.tokens.last()?;
        if compact_col > last.compact_end {
            return None;
        }
        if compact_col == last.compact_end {
            return Some(last.orig_end);
        }
        let idx = self
            .tokens
            .partition_point(|tok| tok.compact_end <= compact_col);
        let tok = self.tokens.get(idx)?;
        if compact_col >= tok.compact_start {
            // Inside `tok`: exact 1-to-1 Unicode scalar offset.
            Some(
                tok.orig_start
                    .saturating_add(compact_col - tok.compact_start),
            )
        } else if idx > 0 {
            // On a single space inserted between `tokens[idx - 1]` and `tok`.
            Some(self.tokens[idx - 1].orig_end)
        } else {
            Some(tok.orig_start)
        }
    }

    fn remap_exclusive_end_col(&self, compact_end: u32, origin_col: u32) -> u32 {
        if compact_end <= 1 {
            return origin_col;
        }
        let Some(last) = self.tokens.last() else {
            return origin_col;
        };
        let last_included = compact_end - 1;
        if last_included >= last.compact_end {
            return last.orig_end.max(origin_col);
        }
        let idx = self
            .tokens
            .partition_point(|tok| tok.compact_end <= last_included);
        let mapped = if let Some(tok) = self.tokens.get(idx) {
            if last_included >= tok.compact_start {
                tok.orig_start
                    .saturating_add(last_included - tok.compact_start)
                    .saturating_add(1)
            } else if idx > 0 {
                // Span's last included scalar sits on a space between `tokens[idx - 1]` and `tok`.
                self.tokens[idx - 1].orig_end
            } else {
                tok.orig_start
            }
        } else {
            last.orig_end
        };
        mapped.max(origin_col)
    }
}

/// Exact mapping from compacted WGSL `(line, col)` positions back to original named fragments.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SurfaceSourceMap {
    fragment_names: Vec<String>,
    lines: Vec<CompactLineMap>,
}

impl SurfaceSourceMap {
    /// Number of lines in the compacted WGSL output (`0` if compacted output is empty).
    #[inline]
    #[must_use]
    pub fn compact_line_count(&self) -> usize {
        self.lines.len()
    }

    /// Maps a 1-based line number in the compacted WGSL back to its original fragment and line.
    #[must_use]
    pub fn remap_line(&self, compact_line: u32) -> Option<OriginalLineLocation> {
        let idx = usize::try_from(compact_line.checked_sub(1)?).ok()?;
        let line_map = self.lines.get(idx)?;
        let name = self.fragment_names.get(line_map.fragment_index)?;
        Some(OriginalLineLocation {
            fragment_index: line_map.fragment_index,
            fragment_name: name.clone(),
            line: line_map.orig_line,
        })
    }

    /// Maps a 1-based `(line, col)` position (Unicode scalar `char` column) in the compacted WGSL
    /// back to its original fragment name, 1-based line, and 1-based scalar column.
    #[must_use]
    pub fn remap_location(
        &self,
        compact_line: u32,
        compact_col: u32,
    ) -> Option<OriginalSourceLocation> {
        let idx = usize::try_from(compact_line.checked_sub(1)?).ok()?;
        let line_map = self.lines.get(idx)?;
        let name = self.fragment_names.get(line_map.fragment_index)?;
        let orig_col = line_map.remap_start_col(compact_col)?;
        Some(OriginalSourceLocation {
            fragment_index: line_map.fragment_index,
            fragment_name: name.clone(),
            line: line_map.orig_line,
            col: orig_col,
        })
    }

    /// Remaps a single [`SurfaceDiagnosticSpan`] from compacted WGSL coordinates to its
    /// original fragment line and Unicode scalar column range.
    ///
    /// If `span.end` is present with `end <= span.col` (zero-width or inverted span), `end_col`
    /// is clamped to `Some(origin.col)`. If `span.end` extends past the compacted line's end,
    /// `end_col` clamps to the end of the line's last original token.
    #[must_use]
    pub fn remap_span(
        &self,
        span: &SurfaceDiagnosticSpan,
    ) -> Option<RemappedSurfaceDiagnosticSpan> {
        let idx = usize::try_from(span.line.checked_sub(1)?).ok()?;
        let line_map = self.lines.get(idx)?;
        let name = self.fragment_names.get(line_map.fragment_index)?;
        let orig_col = line_map.remap_start_col(span.col)?;
        let end_col = span.end.map(|end| {
            if end <= span.col {
                orig_col
            } else {
                line_map.remap_exclusive_end_col(end, orig_col)
            }
        });
        Some(RemappedSurfaceDiagnosticSpan {
            role: span.role,
            compact_line: span.line,
            compact_col: span.col,
            compact_end: span.end,
            origin: OriginalSourceLocation {
                fragment_index: line_map.fragment_index,
                fragment_name: name.clone(),
                line: line_map.orig_line,
                col: orig_col,
            },
            end_col,
        })
    }

    /// Extracts all `spans: [...]` entries from an `E-RENDER` surface shader compilation error
    /// message (via [`parse_surface_diagnostic_spans`]) and remaps each one back to its original
    /// fragment, line, and Unicode scalar column range.
    ///
    /// Spans outside this source map's line/column bounds are omitted, so an empty `Vec` means
    /// either `error_message` carried no `spans:` metadata or none of its spans matched this map
    /// (call [`parse_surface_diagnostic_spans`] directly if you need to distinguish the two).
    #[must_use]
    pub fn remap_error_message(&self, error_message: &str) -> Vec<RemappedSurfaceDiagnosticSpan> {
        parse_surface_diagnostic_spans(error_message)
            .iter()
            .filter_map(|span| self.remap_span(span))
            .collect()
    }
}

/// Output of [`compact_surface_fragments`], allowing byte-budget and source-map inspection
/// even when the compacted WGSL still exceeds [`MAX_SURFACE_SHADER_BYTES`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompactedSurfaceAuthoring {
    /// Deterministic compacted WGSL source.
    pub compact_source: String,
    /// Per-fragment and aggregate single-hook byte budget report.
    pub report: SurfaceShaderAuthoringReport,
    /// Exact mapping from compacted `(line, col)` back to original fragments.
    pub source_map: SurfaceSourceMap,
}

/// Validated [`SurfaceShaderData`] paired with its authoring byte-budget report and
/// [`SurfaceSourceMap`] for remapping runtime WGSL compiler diagnostics.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompiledSurfaceAuthoring {
    /// Validated `scrim-render-ir` surface shader constructed via [`SurfaceShaderData::new`].
    pub shader: SurfaceShaderData,
    /// Per-fragment and aggregate single-hook byte budget report.
    pub report: SurfaceShaderAuthoringReport,
    /// Exact mapping from compacted `(line, col)` back to original fragments.
    pub source_map: SurfaceSourceMap,
}

impl CompiledSurfaceAuthoring {
    /// Convenience accessor for the compacted WGSL source stored inside [`Self::shader`].
    #[inline]
    #[must_use]
    pub fn compact_source(&self) -> &str {
        self.shader.source()
    }
}

/// Compacts one or more named WGSL fragments with full token-fusion prevention, nested block
/// comment handling, LF normalization, per-fragment byte accounting, and exact source mapping.
///
/// Unclosed nested `/* /* */` block comments are rejected per fragment with the exact `(line, col)`
/// of the innermost unclosed `/*` opener (never bleeding across fragment boundaries).
///
/// Unlike [`build_surface_shader_from_fragments`], this function succeeds even when the
/// compacted WGSL still exceeds [`MAX_SURFACE_SHADER_BYTES`] (up to [`MAX_AUTHORING_WGSL_BYTES`]
/// raw input), allowing callers to inspect [`SurfaceShaderAuthoringReport::excess_bytes`] and
/// [`SurfaceShaderAuthoringReport::largest_fragments`].
pub fn compact_surface_fragments(
    fragments: &[SurfaceShaderFragment<'_>],
) -> Result<CompactedSurfaceAuthoring, Error> {
    if fragments.is_empty() {
        return Err(authoring_err(
            "surface authoring requires at least one WGSL fragment",
        ));
    }
    if fragments.len() > MAX_AUTHORING_FRAGMENTS {
        return Err(authoring_err(format!(
            "surface authoring received {} fragments, exceeding MAX_AUTHORING_FRAGMENTS ({MAX_AUTHORING_FRAGMENTS})",
            fragments.len()
        )));
    }

    let mut seen_names: BTreeSet<&str> = BTreeSet::new();
    let mut total_raw_bytes: usize = 0;
    for (idx, frag) in fragments.iter().enumerate() {
        validate_fragment_name(idx, frag.name)?;
        if !seen_names.insert(frag.name) {
            return Err(authoring_err(format!(
                "surface authoring fragment[{idx}] repeats duplicate name '{}'",
                frag.name
            )));
        }
        total_raw_bytes = total_raw_bytes.saturating_add(frag.source.len());
        if total_raw_bytes > MAX_AUTHORING_WGSL_BYTES {
            return Err(authoring_err(format!(
                "surface authoring raw input ({total_raw_bytes} bytes through fragment '{}') exceeds MAX_AUTHORING_WGSL_BYTES ({MAX_AUTHORING_WGSL_BYTES})",
                frag.name
            )));
        }
    }

    let mut compact_source = String::new();
    let mut fragment_names: Vec<String> = Vec::with_capacity(fragments.len());
    let mut fragment_reports: Vec<FragmentByteBudget> = Vec::with_capacity(fragments.len());
    let mut line_maps: Vec<CompactLineMap> = Vec::new();
    let mut total_normalized_bytes: usize = 0;
    let mut inter_fragment_bytes: usize = 0;

    for (frag_idx, frag) in fragments.iter().enumerate() {
        validate_source_scalars(frag.name, frag.source)?;
        let normalized = normalize_line_endings(frag.source);
        let normalized_bytes = normalized.len();
        total_normalized_bytes = total_normalized_bytes.saturating_add(normalized_bytes);

        let tokens = lex_wgsl_fragment(frag.name, &normalized)?;
        let mut frag_compact_bytes: usize = 0;
        let mut frag_lines: usize = 0;

        if !tokens.is_empty() {
            if !compact_source.is_empty() {
                compact_source.push('\n');
                inter_fragment_bytes = inter_fragment_bytes.saturating_add(1);
            }

            let mut cur_orig_line: u32 = 0;
            let mut cur_compact_col: u32 = 1;
            let mut prev_tok: Option<&LexToken> = None;

            for tok in &tokens {
                if cur_orig_line != tok.orig_line {
                    if frag_lines > 0 {
                        compact_source.push('\n');
                        frag_compact_bytes = frag_compact_bytes.saturating_add(1);
                    }
                    cur_orig_line = tok.orig_line;
                    cur_compact_col = 1;
                    frag_lines = frag_lines.saturating_add(1);
                    line_maps.push(CompactLineMap {
                        fragment_index: frag_idx,
                        orig_line: tok.orig_line,
                        tokens: Vec::new(),
                    });
                } else if let Some(prev) = prev_tok
                    && tokens_need_separator(prev, tok)
                {
                    compact_source.push(' ');
                    frag_compact_bytes = frag_compact_bytes.saturating_add(1);
                    cur_compact_col = cur_compact_col.saturating_add(1);
                }

                let compact_start = cur_compact_col;
                compact_source.push_str(&tok.text);
                frag_compact_bytes = frag_compact_bytes.saturating_add(tok.text.len());
                cur_compact_col = cur_compact_col.saturating_add(tok.char_len);
                if let Some(active_line) = line_maps.last_mut() {
                    active_line.tokens.push(TokenColMap {
                        compact_start,
                        compact_end: cur_compact_col,
                        orig_start: tok.orig_col,
                        orig_end: tok.orig_col.saturating_add(tok.char_len),
                    });
                }
                prev_tok = Some(tok);
            }
        }

        fragment_names.push(frag.name.to_owned());
        fragment_reports.push(FragmentByteBudget {
            name: frag.name.to_owned(),
            raw_bytes: frag.source.len(),
            normalized_bytes,
            compact_bytes: frag_compact_bytes,
            non_empty_lines: frag_lines,
        });
    }

    let compact_bytes = compact_source.len();
    let report = SurfaceShaderAuthoringReport {
        fragments: fragment_reports,
        raw_bytes: total_raw_bytes,
        normalized_bytes: total_normalized_bytes,
        inter_fragment_bytes,
        compact_bytes,
        max_bytes: MAX_SURFACE_SHADER_BYTES,
        remaining_bytes: MAX_SURFACE_SHADER_BYTES.saturating_sub(compact_bytes),
        excess_bytes: compact_bytes.saturating_sub(MAX_SURFACE_SHADER_BYTES),
    };
    let source_map = SurfaceSourceMap {
        fragment_names,
        lines: line_maps,
    };

    Ok(CompactedSurfaceAuthoring {
        compact_source,
        report,
        source_map,
    })
}

/// Compacts one or more named WGSL fragments and builds a validated [`SurfaceShaderData`]
/// through the unmodified [`SurfaceShaderData::new`] constructor.
///
/// If the compacted WGSL still exceeds [`MAX_SURFACE_SHADER_BYTES`], returns `E-RENDER`
/// reporting the compacted size, cap, exact excess bytes, and the highest-cost fragments.
/// If [`SurfaceShaderData::new`] preflight validation fails on a compacted line, enriches
/// the error message with the originating fragment name and 1-based line number.
pub fn build_surface_shader_from_fragments(
    fragments: &[SurfaceShaderFragment<'_>],
) -> Result<CompiledSurfaceAuthoring, Error> {
    let compacted = compact_surface_fragments(fragments)?;
    if !compacted.report.is_within_budget() {
        let ranked = compacted
            .report
            .largest_fragments(MAX_OVERSIZED_REPORT_FRAGMENTS);
        let top = ranked
            .iter()
            .map(|f| {
                format!(
                    "{} ({} B compact / {} B raw)",
                    f.name, f.compact_bytes, f.raw_bytes
                )
            })
            .collect::<Vec<_>>()
            .join(", ");
        let total_frags = compacted.report.fragments.len();
        let frag_heading = if total_frags > ranked.len() {
            format!("largest {} of {total_frags} fragments", ranked.len())
        } else {
            "largest fragments".to_owned()
        };
        let sep_note = if compacted.report.inter_fragment_bytes > 0 {
            format!(
                "; inter-fragment newlines: {}",
                compacted.report.inter_fragment_bytes
            )
        } else {
            String::new()
        };
        let byte_word = if compacted.report.excess_bytes == 1 {
            "byte"
        } else {
            "bytes"
        };
        return Err(authoring_err(format!(
            "compacted surface shader source ({} bytes; raw {} bytes, normalized {} bytes{sep_note}) exceeds MAX_SURFACE_SHADER_BYTES ({}) by {} {byte_word}; {frag_heading}: {top}",
            compacted.report.compact_bytes,
            compacted.report.raw_bytes,
            compacted.report.normalized_bytes,
            compacted.report.max_bytes,
            compacted.report.excess_bytes,
        )));
    }

    let shader = SurfaceShaderData::new(&compacted.compact_source)
        .map_err(|err| annotate_preflight_error(err, &compacted.source_map))?;

    Ok(CompiledSurfaceAuthoring {
        shader,
        report: compacted.report,
        source_map: compacted.source_map,
    })
}

/// Convenience wrapper over [`build_surface_shader_from_fragments`] for a single named WGSL source.
pub fn build_surface_shader(name: &str, source: &str) -> Result<CompiledSurfaceAuthoring, Error> {
    build_surface_shader_from_fragments(&[SurfaceShaderFragment::new(name, source)])
}

fn validate_fragment_name(idx: usize, name: &str) -> Result<(), Error> {
    if name.trim().is_empty() {
        return Err(authoring_err(format!(
            "surface authoring fragment[{idx}] name must not be empty or whitespace-only"
        )));
    }
    if name.len() > MAX_FRAGMENT_NAME_BYTES {
        return Err(authoring_err(format!(
            "surface authoring fragment[{idx}] name ({} bytes) exceeds MAX_FRAGMENT_NAME_BYTES ({MAX_FRAGMENT_NAME_BYTES})",
            name.len()
        )));
    }
    if let Some(bad) = name.chars().find(|&c| {
        c.is_control()
            || matches!(
                c,
                '\u{061C}'
                    | '\u{200B}'
                    | '\u{200C}'
                    | '\u{200D}'
                    | '\u{200E}'
                    | '\u{200F}'
                    | '\u{2028}'
                    | '\u{2029}'
                    | '\u{202A}'..='\u{202E}'
                    | '\u{2060}'
                    | '\u{2066}'..='\u{2069}'
                    | '\u{FEFF}'
            )
    }) {
        return Err(authoring_err(format!(
            "surface authoring fragment[{idx}] name contains disallowed control or bidi character U+{:04X}",
            u32::from(bad)
        )));
    }
    Ok(())
}

/// Enforces the exact disallowed-character policy of [`SurfaceShaderData::new`], reporting
/// the fragment name, 1-based line, and 1-based Unicode scalar column on failure.
fn validate_source_scalars(frag_name: &str, raw: &str) -> Result<(), Error> {
    let mut line: u32 = 1;
    let mut col: u32 = 1;
    let mut chars = raw.chars().peekable();
    while let Some(c) = chars.next() {
        let disallowed = (c.is_control() && !matches!(c, '\n' | '\r' | '\t'))
            || matches!(
                c,
                '\u{000B}'
                    | '\u{000C}'
                    | '\u{0085}'
                    | '\u{200E}'
                    | '\u{200F}'
                    | '\u{2028}'
                    | '\u{2029}'
            );
        if disallowed {
            return Err(authoring_err(format!(
                "surface shader fragment '{frag_name}' line {line}, col {col}: disallowed control or line-break character U+{:04X}",
                u32::from(c)
            )));
        }
        if c == '\r' {
            if chars.peek() == Some(&'\n') {
                let _ = chars.next();
            }
            line = line.saturating_add(1);
            col = 1;
        } else if c == '\n' {
            line = line.saturating_add(1);
            col = 1;
        } else {
            col = col.saturating_add(1);
        }
    }
    Ok(())
}

fn normalize_line_endings(src: &str) -> String {
    let mut out = String::with_capacity(src.len());
    let bytes = src.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'\r' {
            out.push('\n');
            if i + 1 < bytes.len() && bytes[i + 1] == b'\n' {
                i += 2;
            } else {
                i += 1;
            }
        } else {
            let start = i;
            while i < bytes.len() && bytes[i] != b'\r' {
                i += 1;
            }
            out.push_str(&src[start..i]);
        }
    }
    out
}

fn annotate_preflight_error(err: Error, source_map: &SurfaceSourceMap) -> Error {
    const PREFIX: &str = "surface shader line ";
    let Some(rest) = err.message.strip_prefix(PREFIX) else {
        return err;
    };
    let digits_len = rest.bytes().take_while(u8::is_ascii_digit).count();
    if digits_len == 0 || !rest[digits_len..].starts_with(':') {
        return err;
    }
    let Ok(compact_line) = rest[..digits_len].parse::<u32>() else {
        return err;
    };
    let Some(origin) = source_map.remap_line(compact_line) else {
        return err;
    };

    let mut suffix = format!(" [origin {}:{}]", origin.fragment_name, origin.line);
    if let Some(open_pos) = err.message.rfind("opened on line ") {
        let open_rest = &err.message[open_pos + "opened on line ".len()..];
        let open_digits = open_rest.bytes().take_while(u8::is_ascii_digit).count();
        if open_digits > 0
            && open_digits == open_rest.len()
            && let Ok(open_compact) = open_rest[..open_digits].parse::<u32>()
            && let Some(open_origin) = source_map.remap_line(open_compact)
        {
            suffix = format!(
                " [origin {}:{}; opened at {}:{}]",
                origin.fragment_name, origin.line, open_origin.fragment_name, open_origin.line
            );
        }
    }

    Error::new(err.code, format!("{}{suffix}", err.message))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LexKind {
    Ident,
    Number,
    Punct,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct LexToken {
    kind: LexKind,
    text: String,
    char_len: u32,
    orig_line: u32,
    orig_col: u32,
}

#[inline]
fn is_ident_start(ch: char) -> bool {
    ch.is_ascii_alphabetic() || ch == '_' || (!ch.is_ascii() && ch.is_alphabetic())
}

#[inline]
fn is_ident_continue(ch: char) -> bool {
    ch.is_ascii_alphanumeric() || ch == '_' || (!ch.is_ascii() && ch.is_alphanumeric())
}

/// Scans a WGSL numeric literal starting at `chars[start]`.
///
/// Covers all WGSL 15.2.1 forms:
/// - Hex floats with dot (optional binary exponent): `0[xX]([0-9a-fA-F]*\.[0-9a-fA-F]+|[0-9a-fA-F]+\.[0-9a-fA-F]*)([pP][+-]?[0-9]+[fh]?)?`
/// - Hex floats without dot: `0[xX][0-9a-fA-F]+[pP][+-]?[0-9]+[fh]?`
/// - Hex ints: `0[xX][0-9a-fA-F]+[iu]?`
/// - Leading-dot decimal floats: `\.[0-9]+([eE][+-]?[0-9]+)?[fh]?`
/// - Decimal floats with dot: `[0-9]+\.[0-9]*([eE][+-]?[0-9]+)?[fh]?`
/// - Decimal floats with exponent/suffix: `[0-9]+([eE][+-]?[0-9]+[fh]?|[fh])`
/// - Decimal ints: `[0-9]+[iu]?`
fn scan_number_end(chars: &[char], start: usize) -> usize {
    let n = chars.len();
    let ch = chars[start];

    // 1. Hexadecimal integer or hexadecimal float literal (`0x...` / `0X...`).
    if ch == '0' && start + 1 < n && matches!(chars[start + 1], 'x' | 'X') {
        let mut j = start + 2;
        let int_start = j;
        while j < n && chars[j].is_ascii_hexdigit() {
            j += 1;
        }
        let has_int_hex = j > int_start;
        // Hex float with fractional dot (`0x1.fp-2`, `0x1.p0f`, `0x.8p+1h`, plus WGSL 1.0
        // exponent-less `AbstractFloat` forms `0x1.8`, `0x1.f`, `0x.8`, `0x1.`).
        if j < n && chars[j] == '.' {
            let mut k = j + 1;
            let frac_start = k;
            while k < n && chars[k].is_ascii_hexdigit() {
                k += 1;
            }
            let has_frac_hex = k > frac_start;
            if has_int_hex || has_frac_hex {
                if let Some(exp_end) = scan_exponent(chars, k, b'p', b'P') {
                    let mut end = exp_end;
                    if end < n && matches!(chars[end], 'f' | 'h') {
                        end += 1;
                    }
                    return end;
                }
                return k;
            }
        }
        if has_int_hex {
            // Hex float without fractional dot (`0x1p4`, `0xAp-2f`).
            if let Some(exp_end) = scan_exponent(chars, j, b'p', b'P') {
                let mut end = exp_end;
                if end < n && matches!(chars[end], 'f' | 'h') {
                    end += 1;
                }
                return end;
            }
            // Hex integer (`0xFFu`, `0x10i`, `0x1f`).
            if j < n && matches!(chars[j], 'i' | 'u') {
                j += 1;
            }
            return j;
        }
        // Bare `0` followed by `x` with no valid hex digits/hex-float: stop at `0`.
        return start + 1;
    }

    // 2. Leading-dot decimal float (`.5`, `.25e-1f`).
    if ch == '.' {
        let mut j = start + 1;
        while j < n && chars[j].is_ascii_digit() {
            j += 1;
        }
        if let Some(exp_end) = scan_exponent(chars, j, b'e', b'E') {
            j = exp_end;
        }
        if j < n && matches!(chars[j], 'f' | 'h') {
            j += 1;
        }
        return j;
    }

    // 3. Decimal integer or float starting with an ASCII digit.
    let mut j = start + 1;
    while j < n && chars[j].is_ascii_digit() {
        j += 1;
    }
    if j < n && chars[j] == '.' {
        j += 1;
        while j < n && chars[j].is_ascii_digit() {
            j += 1;
        }
        if let Some(exp_end) = scan_exponent(chars, j, b'e', b'E') {
            j = exp_end;
        }
        if j < n && matches!(chars[j], 'f' | 'h') {
            j += 1;
        }
        return j;
    }
    if let Some(exp_end) = scan_exponent(chars, j, b'e', b'E') {
        j = exp_end;
        if j < n && matches!(chars[j], 'f' | 'h') {
            j += 1;
        }
        return j;
    }
    if j < n && matches!(chars[j], 'i' | 'u' | 'f' | 'h') {
        j += 1;
    }
    j
}

#[inline]
fn scan_exponent(chars: &[char], start: usize, lower: u8, upper: u8) -> Option<usize> {
    let n = chars.len();
    if start >= n {
        return None;
    }
    let marker = chars[start];
    if marker != char::from(lower) && marker != char::from(upper) {
        return None;
    }
    let mut j = start + 1;
    if j < n && matches!(chars[j], '+' | '-') {
        j += 1;
    }
    let digit_start = j;
    while j < n && chars[j].is_ascii_digit() {
        j += 1;
    }
    (j > digit_start).then_some(j)
}

/// Scans a 1-, 2-, or 3-character WGSL punctuator/operator starting at `chars[start]`.
fn scan_punct_len(chars: &[char], start: usize) -> usize {
    let n = chars.len();
    if start + 2 < n {
        let tri = (chars[start], chars[start + 1], chars[start + 2]);
        if matches!(tri, ('<', '<', '=') | ('>', '>', '=')) {
            return 3;
        }
    }
    if start + 1 < n {
        let pair = (chars[start], chars[start + 1]);
        if matches!(
            pair,
            ('-', '>')
                | ('+', '+')
                | ('-', '-')
                | ('=', '=')
                | ('!', '=')
                | ('<', '=')
                | ('>', '=')
                | ('&', '&')
                | ('|', '|')
                | ('<', '<')
                | ('>', '>')
                | ('+', '=')
                | ('-', '=')
                | ('*', '=')
                | ('/', '=')
                | ('%', '=')
                | ('&', '=')
                | ('|', '=')
                | ('^', '=')
                | (':', ':')
        ) {
            return 2;
        }
    }
    1
}

/// Tokenizes one LF-normalized WGSL fragment, stripping `//` line comments, nested `/* */`
/// block comments, and ASCII blankspace while tracking exact 1-based `(line, col)` per token.
fn lex_wgsl_fragment(frag_name: &str, normalized: &str) -> Result<Vec<LexToken>, Error> {
    let chars: Vec<char> = normalized.chars().collect();
    let n = chars.len();
    let mut tokens: Vec<LexToken> = Vec::new();
    let mut i: usize = 0;
    let mut line: u32 = 1;
    let mut col: u32 = 1;
    let mut block_stack: Vec<(u32, u32)> = Vec::new();

    while i < n {
        let ch = chars[i];

        if !block_stack.is_empty() {
            if ch == '/' && i + 1 < n && chars[i + 1] == '*' {
                block_stack.push((line, col));
                i += 2;
                col = col.saturating_add(2);
                continue;
            }
            if ch == '*' && i + 1 < n && chars[i + 1] == '/' {
                block_stack.pop();
                i += 2;
                col = col.saturating_add(2);
                continue;
            }
            if ch == '\n' {
                line = line.saturating_add(1);
                col = 1;
            } else {
                col = col.saturating_add(1);
            }
            i += 1;
            continue;
        }

        if ch == '/' && i + 1 < n && chars[i + 1] == '/' {
            i += 2;
            col = col.saturating_add(2);
            while i < n && chars[i] != '\n' {
                i += 1;
                col = col.saturating_add(1);
            }
            continue;
        }
        if ch == '/' && i + 1 < n && chars[i + 1] == '*' {
            block_stack.push((line, col));
            i += 2;
            col = col.saturating_add(2);
            continue;
        }
        if ch == '\n' {
            line = line.saturating_add(1);
            col = 1;
            i += 1;
            continue;
        }
        if matches!(ch, ' ' | '\t') {
            col = col.saturating_add(1);
            i += 1;
            continue;
        }

        let start = i;
        let start_col = col;
        let (kind, end) = if is_ident_start(ch) {
            let mut j = i + 1;
            while j < n && is_ident_continue(chars[j]) {
                j += 1;
            }
            (LexKind::Ident, j)
        } else if ch.is_ascii_digit() || (ch == '.' && i + 1 < n && chars[i + 1].is_ascii_digit()) {
            (LexKind::Number, scan_number_end(&chars, i))
        } else {
            (LexKind::Punct, i + scan_punct_len(&chars, i))
        };

        let char_len = u32::try_from(end - start).unwrap_or(u32::MAX);
        let text: String = chars[start..end].iter().collect();
        tokens.push(LexToken {
            kind,
            text,
            char_len,
            orig_line: line,
            orig_col: start_col,
        });
        i = end;
        col = col.saturating_add(char_len);
    }

    if let Some(&(open_line, open_col)) = block_stack.last() {
        return Err(authoring_err(format!(
            "surface shader fragment '{frag_name}' line {open_line}, col {open_col}: unclosed block comment '/*'"
        )));
    }
    Ok(tokens)
}

/// Returns `true` iff concatenating `prev.text` directly before `next.text` on the same line
/// could alter WGSL lexical tokenization or open a comment (`//`, `/*`).
fn tokens_need_separator(prev: &LexToken, next: &LexToken) -> bool {
    let Some(next_first) = next.text.chars().next() else {
        return false;
    };

    // 1. Word/number adjacency (`return out`, `1 f`, `0 x1`, `1. 0`, `_ x`, `1 .5`).
    if matches!(prev.kind, LexKind::Ident | LexKind::Number)
        && matches!(next.kind, LexKind::Ident | LexKind::Number)
    {
        return true;
    }
    if prev.kind == LexKind::Number && next_first == '.' {
        return true;
    }
    if prev.text == "." && next.kind == LexKind::Number {
        return true;
    }

    // 2. Unicode `XID_Continue` / non-ASCII scalar separation: combining marks (`U+0301`),
    // connector punctuation (`U+203F`), `Other_ID_Continue` (`U+00B7`), etc. are scanned as
    // non-ASCII `Punct` to stay zero-dependency. Preserve an original whitespace/comment gap
    // next to an identifier, number, or another non-ASCII scalar so distinct WGSL tokens like
    // `a\u{0301} /* c */ b` never fuse, while keeping already-adjacent `a\u{0301}b` unsplit.
    let prev_non_ascii_punct = prev.kind == LexKind::Punct && !prev.text.is_ascii();
    let next_non_ascii_punct = next.kind == LexKind::Punct && !next.text.is_ascii();
    let had_gap = next.orig_col > prev.orig_col.saturating_add(prev.char_len);
    if had_gap
        && ((prev_non_ascii_punct
            && (matches!(next.kind, LexKind::Ident | LexKind::Number) || next_non_ascii_punct))
            || (next_non_ascii_punct && matches!(prev.kind, LexKind::Ident | LexKind::Number)))
    {
        return true;
    }

    // 3. Comment creation and 2-/3-char WGSL operator prefix fusion.
    match prev.text.as_str() {
        "/" => matches!(next_first, '/' | '*' | '='),
        "<" => matches!(next_first, '<' | '='),
        "<<" => next_first == '=',
        ">" => matches!(next_first, '>' | '='),
        ">>" => next_first == '=',
        "-" => matches!(next_first, '-' | '>' | '='),
        "+" => matches!(next_first, '+' | '='),
        "=" | "!" | "*" | "%" | "^" => next_first == '=',
        "&" => matches!(next_first, '&' | '='),
        "|" => matches!(next_first, '|' | '='),
        ":" => next_first == ':',
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn token_stream(src: &str) -> Vec<(LexKind, String)> {
        let normalized = normalize_line_endings(src);
        lex_wgsl_fragment("oracle", &normalized)
            .expect("oracle lex must succeed")
            .into_iter()
            .map(|t| (t.kind, t.text))
            .collect()
    }

    #[test]
    fn exhaustive_token_pair_matrix_never_fuses_or_alters_lexing() {
        use LexKind::{Ident, Number, Punct};

        // Independent expected `(LexKind, text)` for every WGSL 15.2 sample token so a lexer
        // bug splitting a single literal/identifier cannot pass a self-oracle comparison.
        let samples: &[(LexKind, &str)] = &[
            (Ident, "fn"),
            (Ident, "eval_surface"),
            (Ident, "_"),
            (Ident, "_tmp"),
            (Ident, "x"),
            (Ident, "e"),
            (Ident, "p"),
            (Ident, "f"),
            (Ident, "h"),
            (Ident, "i"),
            (Ident, "u"),
            (Ident, "x1"),
            (Ident, "αβγ"),
            (Number, "0"),
            (Number, "1"),
            (Number, "42u"),
            (Number, "1i"),
            (Number, "0f"),
            (Number, "2h"),
            (Number, "1."),
            (Number, "1.f"),
            (Number, "1.0"),
            (Number, "1.0f"),
            (Number, "1.E+2f"),
            (Number, ".5"),
            (Number, ".5E-1h"),
            (Number, ".25e-1h"),
            (Number, "1e-3"),
            (Number, "0x0"),
            (Number, "0xFFu"),
            (Number, "0x1f"),
            (Number, "0x1p4"),
            (Number, "0x1.8"),
            (Number, "0x1.f"),
            (Number, "0x.8"),
            (Number, "0x1."),
            (Number, "0X3.2"),
            (Number, "0x.0"),
            (Number, "0x0."),
            (Number, "0x1.p0f"),
            (Number, "0x1.fp-2"),
            (Number, "0x.8p+1h"),
            (Number, "0X1.FP+2f"),
            (Number, "0X1P-3h"),
            (Punct, "."),
            (Punct, "/"),
            (Punct, "*"),
            (Punct, "+"),
            (Punct, "-"),
            (Punct, "="),
            (Punct, "!"),
            (Punct, "~"),
            (Punct, "<"),
            (Punct, ">"),
            (Punct, "&"),
            (Punct, "|"),
            (Punct, "%"),
            (Punct, "^"),
            (Punct, ":"),
            (Punct, ";"),
            (Punct, ","),
            (Punct, "("),
            (Punct, ")"),
            (Punct, "{"),
            (Punct, "}"),
            (Punct, "["),
            (Punct, "]"),
            (Punct, "@"),
            (Punct, "->"),
            (Punct, "++"),
            (Punct, "--"),
            (Punct, "=="),
            (Punct, "!="),
            (Punct, "<="),
            (Punct, ">="),
            (Punct, "&&"),
            (Punct, "||"),
            (Punct, "<<"),
            (Punct, ">>"),
            (Punct, "+="),
            (Punct, "-="),
            (Punct, "*="),
            (Punct, "/="),
            (Punct, "%="),
            (Punct, "&="),
            (Punct, "|="),
            (Punct, "^="),
            (Punct, "<<="),
            (Punct, ">>="),
            (Punct, "::"),
        ];

        // 1. Independently verify every sample lexes as a single exact `(kind, text)` token.
        for &(kind, text) in samples {
            assert_eq!(
                token_stream(text),
                vec![(kind, text.to_owned())],
                "sample {text:?} must lex as a single {kind:?} token"
            );
        }

        // 2. Verify every ordered pair `(a, b)` preserves exact 2-token `(kind_a, a), (kind_b, b)`.
        for &(kind_a, a) in samples {
            for &(kind_b, b) in samples {
                let expected = vec![(kind_a, a.to_owned()), (kind_b, b.to_owned())];
                let with_space = format!("{a} {b}");
                assert_eq!(
                    token_stream(&with_space),
                    expected,
                    "space-separated lex mismatch for pair ({a:?}, {b:?})"
                );

                let with_spaced_comment = format!("{a} /* nested /* inner */ comment */ {b}");
                assert_eq!(
                    token_stream(&with_spaced_comment),
                    expected,
                    "spaced comment separation mismatch for pair ({a:?}, {b:?})"
                );
                let compacted_spaced = compact_surface_fragments(&[SurfaceShaderFragment::new(
                    "pair_spaced",
                    &with_spaced_comment,
                )])
                .unwrap_or_else(|err| panic!("compaction failed for ({a:?}, {b:?}): {err}"));
                assert_eq!(
                    token_stream(&compacted_spaced.compact_source),
                    expected,
                    "TOKEN FUSION on ({a:?}, {b:?}): compact={:?}",
                    compacted_spaced.compact_source
                );

                // In WGSL, `/` immediately followed by `/*` lexes as `//` line comment,
                // so tight-comment juxtaposition is only lexically valid when `a != "/"`.
                if a != "/" {
                    let with_tight_comment = format!("{a}/* nested /* inner */ comment */{b}");
                    assert_eq!(
                        token_stream(&with_tight_comment),
                        expected,
                        "tight comment separation mismatch for pair ({a:?}, {b:?})"
                    );
                    let compacted_tight = compact_surface_fragments(&[SurfaceShaderFragment::new(
                        "pair_tight",
                        &with_tight_comment,
                    )])
                    .unwrap_or_else(|err| panic!("compaction failed for ({a:?}, {b:?}): {err}"));
                    assert_eq!(
                        token_stream(&compacted_tight.compact_source),
                        expected,
                        "TOKEN FUSION (tight) on ({a:?}, {b:?}): compact={:?}",
                        compacted_tight.compact_source
                    );
                }
            }
        }

        // 3. Exact-string assertions (independent of lexer self-oracle) for Unicode `XID_Continue`
        // scalars (combining marks, connector punctuation, middle dot), non-ASCII non-blankspace
        // scalars (`U+00A0` NBSP, `U+FEFF` BOM), and WGSL 1.0 exponent-less dotted hex floats.
        let unicode_exact_cases: &[(&str, &str)] = &[
            ("a\u{0301} /* c */ b", "a\u{0301} b"),
            ("a\u{0301} /* c */ 1", "a\u{0301} 1"),
            ("a\u{203F} /* c */ b", "a\u{203F} b"),
            ("a\u{00B7} /* c */ 2", "a\u{00B7} 2"),
            ("a /* c */ \u{0301}", "a \u{0301}"),
            ("a\u{0301} /* c */ \u{0302}", "a\u{0301} \u{0302}"),
            ("a\u{0301}b", "a\u{0301}b"),
            ("a\u{203F}b", "a\u{203F}b"),
            ("var a\u{0301} /* c */ = 1.0;", "var a\u{0301}=1.0;"),
            ("fn\u{00A0}x", "fn\u{00A0}x"),
            ("\u{FEFF}fn", "\u{FEFF}fn"),
            ("fn /* c */ \u{00A0}", "fn \u{00A0}"),
            (
                "0X1.FP+2f + 0X1P-3h + 1.E+2f + 1.f",
                "0X1.FP+2f+0X1P-3h+1.E+2f+1.f",
            ),
            (
                "let x = 0x1.8 + 0x1.f + 0x.8 + 0x1.;",
                "let x=0x1.8+0x1.f+0x.8+0x1.;",
            ),
            ("0x1.8h", "0x1.8 h"),
            ("0x1.8p+x", "0x1.8 p+x"),
            ("0x1.8 /* c */ p0", "0x1.8 p0"),
            ("0x1. /* c */ f", "0x1. f"),
            ("0x.", "0 x."),
        ];
        for &(input, expected_compact) in unicode_exact_cases {
            let out = compact_surface_fragments(&[SurfaceShaderFragment::new("u.wgsl", input)])
                .unwrap_or_else(|err| panic!("failed on {input:?}: {err}"));
            assert_eq!(
                out.compact_source, expected_compact,
                "unexpected exact compact output for {input:?}"
            );
        }
    }

    #[test]
    fn nested_block_comments_crlf_unicode_columns_and_error_locations() {
        // Nested block comments + CRLF + multi-byte Unicode inside comments and tokens.
        let src = concat!(
            "// header αβγ\r\n",
            "fn eval_surface(in: SurfaceInput) -> SurfaceOutput {\r\n",
            "    /* outer /* nested αβγ */ still comment */\r\n",
            "    var out = /* inline ★ */ surface_output_from_input(in);\r",
            "    /* αβγ */ out . /* δ */ roughness = 0x1.fp-2f + .5;\r\n",
            "    return/*c*/out;\r\n",
            "}\r\n"
        );
        let built = build_surface_shader("material.wgsl", src).expect("should compile");
        assert_eq!(
            token_stream(src),
            token_stream(built.compact_source()),
            "compaction must preserve exact WGSL token stream"
        );
        assert!(built.report.is_within_budget());
        assert_eq!(built.report.fragments.len(), 1);
        assert_eq!(built.report.fragments[0].raw_bytes, src.len());
        assert!(built.report.fragments[0].normalized_bytes < built.report.fragments[0].raw_bytes);
        assert_eq!(
            built.report.fragments[0].compact_bytes,
            built.report.compact_bytes
        );
        assert_eq!(built.report.inter_fragment_bytes, 0);

        // Compact line 3 is original line 5 (`    /* αβγ */ out . /* δ */ roughness = 0x1.fp-2f + .5;`):
        // Compact text: `out.roughness=0x1.fp-2f+.5;`
        let compact_lines: Vec<&str> = built.compact_source().lines().collect();
        assert_eq!(compact_lines[2], "out.roughness=0x1.fp-2f+.5;");

        // Map `out.roughness` (compact cols 1..14) back to original line 5 cols 15..38:
        // `    ` (1..5), `/* αβγ */` (5..14), ` ` (14), `out` (15..18), ` . /* δ */ ` (18..29), `roughness` (29..38).
        let span = SurfaceDiagnosticSpan {
            role: SurfaceDiagnosticSpanRole::Primary,
            line: 3,
            col: 1,
            end: Some(14),
        };
        let remapped = built
            .source_map
            .remap_span(&span)
            .expect("must remap line 3 span");
        assert_eq!(remapped.origin.fragment_name, "material.wgsl");
        assert_eq!(remapped.origin.line, 5);
        assert_eq!(remapped.origin.col, 15);
        assert_eq!(remapped.end_col, Some(38));

        // Spans starting/ending on an inserted space (`    return/*c*/out;` -> `return out;` on compact line 4):
        // `    ` (1..5), `return` (5..11), `/*c*/` (11..16), `out` (16..19), `;` (19..20).
        // Compact line 4: `return` (1..7), inserted space (7), `out` (8..11), `;` (11..12).
        assert_eq!(compact_lines[3], "return out;");
        let on_inserted_space = built
            .source_map
            .remap_span(&SurfaceDiagnosticSpan {
                role: SurfaceDiagnosticSpanRole::Primary,
                line: 4,
                col: 7,
                end: Some(8),
            })
            .expect("span on inserted space must remap");
        assert_eq!(on_inserted_space.origin.line, 6);
        assert_eq!(on_inserted_space.origin.col, 11);
        assert_eq!(on_inserted_space.end_col, Some(11));

        let ending_on_inserted_space = built
            .source_map
            .remap_span(&SurfaceDiagnosticSpan {
                role: SurfaceDiagnosticSpanRole::Secondary,
                line: 4,
                col: 1,
                end: Some(8),
            })
            .expect("span ending on inserted space must remap without spilling into `out`");
        assert_eq!(ending_on_inserted_space.origin.col, 5);
        assert_eq!(ending_on_inserted_space.end_col, Some(11));

        // Malformed inverted spans (`end < col`, `end == Some(0)`) clamp cleanly to `Some(origin.col)`.
        let inverted = built
            .source_map
            .remap_span(&SurfaceDiagnosticSpan {
                role: SurfaceDiagnosticSpanRole::Primary,
                line: 4,
                col: 8,
                end: Some(2),
            })
            .expect("inverted span must clamp to zero-width");
        assert_eq!(inverted.origin.col, 16);
        assert_eq!(inverted.end_col, Some(16));
        let end_zero = built
            .source_map
            .remap_span(&SurfaceDiagnosticSpan {
                role: SurfaceDiagnosticSpanRole::Primary,
                line: 4,
                col: 8,
                end: Some(0),
            })
            .expect("end == Some(0) must clamp to zero-width");
        assert_eq!(end_zero.end_col, Some(16));

        // Past-EOL Naga underline (`col: line_len + 1, end: Some(line_len + 2)`) clamps cleanly.
        let line4_len = compact_lines[3].chars().count() as u32;
        let past_eol = built
            .source_map
            .remap_span(&SurfaceDiagnosticSpan {
                role: SurfaceDiagnosticSpanRole::Primary,
                line: 4,
                col: line4_len + 1,
                end: Some(line4_len + 2),
            })
            .expect("past-EOL Naga underline must remap cleanly");
        assert_eq!(past_eol.origin.col, 20);
        assert_eq!(past_eol.end_col, Some(20));

        // `remap_error_message` on plain errors (no `spans:`) and out-of-range spans.
        assert!(
            built
                .source_map
                .remap_error_message("plain error without spans")
                .is_empty()
        );
        assert!(
            built
                .source_map
                .remap_error_message(
                    "err\nspans: [{\"role\":\"primary\",\"line\":999,\"col\":1}]\n"
                )
                .is_empty()
        );

        // Unclosed nested block comment reports exact innermost unclosed opener `(line, col)` in fragment.
        let unclosed = "fn a() {}\n  /* outer\n    /* inner */\n  still open";
        let err = compact_surface_fragments(&[SurfaceShaderFragment::new("broken.wgsl", unclosed)])
            .expect_err("unclosed comment must fail");
        assert_eq!(err.code, "E-RENDER");
        assert!(
            err.message.contains("broken.wgsl")
                && err.message.contains("line 2")
                && err.message.contains("col 3"),
            "unexpected unclosed comment error: {}",
            err.message
        );
        let unclosed_inner = "/* outer\n  /* unclosed_inner\n";
        let err_inner =
            compact_surface_fragments(&[SurfaceShaderFragment::new("nested.wgsl", unclosed_inner)])
                .expect_err("innermost unclosed comment must fail");
        assert!(
            err_inner.message.contains("nested.wgsl")
                && err_inner.message.contains("line 2, col 3"),
            "must report innermost unclosed `/*` opener, got: {}",
            err_inner.message
        );

        // Lone `\r` line endings for both disallowed scalars and unclosed `/*`.
        let cr_scalar_err = compact_surface_fragments(&[SurfaceShaderFragment::new(
            "cr.wgsl",
            "fn a(){}\r\u{200E}",
        )])
        .expect_err("disallowed char after lone CR must fail");
        assert!(
            cr_scalar_err.message.contains("cr.wgsl")
                && cr_scalar_err.message.contains("line 2, col 1"),
            "unexpected lone-CR scalar error: {}",
            cr_scalar_err.message
        );
        let cr_comment_err =
            compact_surface_fragments(&[SurfaceShaderFragment::new("cr2.wgsl", "fn a(){}\r/*")])
                .expect_err("unclosed comment after lone CR must fail");
        assert!(
            cr_comment_err.message.contains("cr2.wgsl")
                && cr_comment_err.message.contains("line 2, col 1"),
            "unexpected lone-CR unclosed comment error: {}",
            cr_comment_err.message
        );

        // Unclosed comment in fragment 0 must NOT bleed into fragment 1's `*/`.
        let bleed_err = compact_surface_fragments(&[
            SurfaceShaderFragment::new("a.wgsl", "/* unclosed"),
            SurfaceShaderFragment::new("b.wgsl", "*/ fn eval_surface(in: SurfaceInput) -> SurfaceOutput { return surface_output_from_input(in); }"),
        ])
        .expect_err("cross-fragment comment bleed must fail");
        assert!(bleed_err.message.contains("a.wgsl"));
        assert!(bleed_err.message.contains("line 1, col 1"));
    }

    #[test]
    fn authoring_bounds_validation_and_preflight_error_remapping() {
        // Empty fragments, too many fragments, exact 64-fragment cap, name limits, bidi/control names.
        assert_eq!(compact_surface_fragments(&[]).unwrap_err().code, "E-RENDER");
        let exact_names: Vec<String> = (0..MAX_AUTHORING_FRAGMENTS)
            .map(|i| format!("f{i:02}.wgsl"))
            .collect();
        let exact_frags: Vec<SurfaceShaderFragment<'_>> = exact_names
            .iter()
            .map(|n| SurfaceShaderFragment::new(n.as_str(), "// empty"))
            .collect();
        assert_eq!(
            compact_surface_fragments(&exact_frags)
                .expect("exact MAX_AUTHORING_FRAGMENTS must succeed")
                .report
                .fragments
                .len(),
            MAX_AUTHORING_FRAGMENTS
        );
        let too_many: Vec<SurfaceShaderFragment<'_>> = (0..=MAX_AUTHORING_FRAGMENTS)
            .map(|_| SurfaceShaderFragment::new("f", ""))
            .collect();
        assert!(
            compact_surface_fragments(&too_many)
                .unwrap_err()
                .message
                .contains("MAX_AUTHORING_FRAGMENTS")
        );
        assert!(
            compact_surface_fragments(&[SurfaceShaderFragment::new("   ", "fn a(){}")])
                .unwrap_err()
                .message
                .contains("empty or whitespace-only")
        );
        let name_256 = "a".repeat(MAX_FRAGMENT_NAME_BYTES);
        let name_257 = "a".repeat(MAX_FRAGMENT_NAME_BYTES + 1);
        assert!(
            compact_surface_fragments(&[SurfaceShaderFragment::new(&name_256, "// ok")]).is_ok()
        );
        assert!(
            compact_surface_fragments(&[SurfaceShaderFragment::new(&name_257, "// too long")])
                .unwrap_err()
                .message
                .contains("MAX_FRAGMENT_NAME_BYTES")
        );
        for &(bad_name, expected_code) in &[
            ("bad\nname", "U+000A"),
            ("bad\u{061C}name", "U+061C"),
            ("bad\u{200B}name", "U+200B"),
            ("bad\u{200C}name", "U+200C"),
            ("bad\u{200D}name", "U+200D"),
            ("bad\u{202E}name", "U+202E"),
            ("bad\u{2060}name", "U+2060"),
            ("bad\u{2066}name", "U+2066"),
            ("bad\u{FEFF}name", "U+FEFF"),
        ] {
            let err = compact_surface_fragments(&[SurfaceShaderFragment::new(bad_name, "// x")])
                .expect_err("control/bidi fragment name must fail");
            assert!(
                err.message.contains(expected_code),
                "expected {expected_code} in error for {bad_name:?}, got: {}",
                err.message
            );
        }
        assert!(
            compact_surface_fragments(&[
                SurfaceShaderFragment::new("dup.wgsl", ""),
                SurfaceShaderFragment::new("dup.wgsl", ""),
            ])
            .unwrap_err()
            .message
            .contains("duplicate name")
        );

        // Exact `MAX_AUTHORING_WGSL_BYTES` (256 KiB pass / 256 KiB + 1 fail).
        let exact_raw = " ".repeat(MAX_AUTHORING_WGSL_BYTES);
        assert_eq!(
            compact_surface_fragments(&[SurfaceShaderFragment::new("exact.wgsl", &exact_raw)])
                .expect("exact MAX_AUTHORING_WGSL_BYTES must succeed")
                .report
                .raw_bytes,
            MAX_AUTHORING_WGSL_BYTES
        );
        let huge = " ".repeat(MAX_AUTHORING_WGSL_BYTES + 1);
        assert!(
            compact_surface_fragments(&[SurfaceShaderFragment::new("huge.wgsl", &huge)])
                .unwrap_err()
                .message
                .contains("MAX_AUTHORING_WGSL_BYTES")
        );

        // Exact `MAX_SURFACE_SHADER_BYTES` (`16_384` pass / `16_385` fail with `excess_bytes == 1`).
        let base_prefix = "fn eval_surface(in:SurfaceInput)->SurfaceOutput{\nvar out=surface_output_from_input(in);\nlet ";
        let base_suffix = "=1.0;\nreturn out;\n}";
        let ident_len = MAX_SURFACE_SHADER_BYTES - base_prefix.len() - base_suffix.len();
        let exact_16k = format!("{base_prefix}{}{base_suffix}", "x".repeat(ident_len));
        let built_16k = build_surface_shader("exact_16k.wgsl", &exact_16k)
            .expect("exact MAX_SURFACE_SHADER_BYTES compact output must succeed");
        assert_eq!(built_16k.report.compact_bytes, MAX_SURFACE_SHADER_BYTES);
        assert_eq!(built_16k.report.remaining_bytes, 0);
        assert_eq!(built_16k.report.excess_bytes, 0);
        assert!(built_16k.report.is_within_budget());

        let over_16k = format!("{base_prefix}{}{base_suffix}", "x".repeat(ident_len + 1));
        let over_err = build_surface_shader("over_16k.wgsl", &over_16k)
            .expect_err("MAX_SURFACE_SHADER_BYTES + 1 compact output must fail");
        assert!(
            over_err.message.contains("by 1 byte;"),
            "expected exact singular 1-byte overage, got: {}",
            over_err.message
        );

        // Comment-only fragment BETWEEN two non-empty fragments contributes 0 extra inter-fragment newlines.
        let mid_comment = compact_surface_fragments(&[
            SurfaceShaderFragment::new("a.wgsl", "let a = 1.0;\n"),
            SurfaceShaderFragment::new("mid_comment.wgsl", "/* only comment */\n// line\n"),
            SurfaceShaderFragment::new("b.wgsl", "let b = 2.0;\n"),
        ])
        .expect("middle comment-only fragment must compact cleanly");
        assert_eq!(mid_comment.compact_source, "let a=1.0;\nlet b=2.0;");
        assert_eq!(mid_comment.report.inter_fragment_bytes, 1);

        // `largest_fragments` tie-breaking (`normalized_bytes` desc, `raw_bytes` desc, `name` asc),
        // `limit == 0`, `limit > len`, and 5-of-7 truncation + `inter-fragment newlines` error wording.
        let tie_compacted = compact_surface_fragments(&[
            SurfaceShaderFragment::new("z_same.wgsl", "let x=1;"), // norm 8, raw 8
            SurfaceShaderFragment::new("a_same.wgsl", "let x=1;"), // norm 8, raw 8 (name tie -> before z_same)
            SurfaceShaderFragment::new("crlf.wgsl", "let x=1;\r\n"), // norm 9, raw 10 (larger norm -> first)
            SurfaceShaderFragment::new("lf.wgsl", "let x=1;\n"), // norm 9, raw 9 (smaller raw -> after crlf)
        ])
        .expect("tie-break fragments must compact");
        assert!(tie_compacted.report.largest_fragments(0).is_empty());
        let ranked_all = tie_compacted.report.largest_fragments(99);
        let ranked_names: Vec<&str> = ranked_all.iter().map(|f| f.name.as_str()).collect();
        assert_eq!(
            ranked_names,
            vec!["crlf.wgsl", "lf.wgsl", "a_same.wgsl", "z_same.wgsl"]
        );

        let seven_frags: Vec<SurfaceShaderFragment<'_>> = vec![
            SurfaceShaderFragment::new("f1.wgsl", "let a = 1;"),
            SurfaceShaderFragment::new("f2.wgsl", "let b = 2;"),
            SurfaceShaderFragment::new("f3.wgsl", "let c = 3;"),
            SurfaceShaderFragment::new("f4.wgsl", "let d = 4;"),
            SurfaceShaderFragment::new("f5.wgsl", "let e = 5;"),
            SurfaceShaderFragment::new("f6.wgsl", "let f = 6;"),
            SurfaceShaderFragment::new("f7_big.wgsl", &over_16k),
        ];
        let seven_err = build_surface_shader_from_fragments(&seven_frags)
            .expect_err("7-fragment over-budget shader must fail");
        assert!(
            seven_err.message.contains("inter-fragment newlines: 6")
                && seven_err.message.contains("largest 5 of 7 fragments:")
                && seven_err.message.contains("f7_big.wgsl")
                && !seven_err.message.contains("f5.wgsl")
                && !seven_err.message.contains("f6.wgsl"),
            "expected exact 5-of-7 truncation + inter-fragment count in error, got: {}",
            seven_err.message
        );

        let bidi_err = compact_surface_fragments(&[SurfaceShaderFragment::new(
            "bidi.wgsl",
            "fn a() {}\n  \u{200E}var x = 1;",
        )])
        .unwrap_err();
        assert!(
            bidi_err.message.contains("bidi.wgsl")
                && bidi_err.message.contains("line 2, col 3")
                && bidi_err.message.contains("U+200E"),
            "unexpected bidi error: {}",
            bidi_err.message
        );

        // Preflight error in fragment 1 remaps compact line to fragment 1's original line.
        let preflight_err = build_surface_shader_from_fragments(&[
            SurfaceShaderFragment::new(
                "helpers.wgsl",
                "// comment 1\n// comment 2\nfn helper(x: f32) -> f32 {\n    return x * x;\n}\n",
            ),
            SurfaceShaderFragment::new(
                "main.wgsl",
                "// comment A\n// comment B\nfn eval_surface(in: SurfaceInput) -> SurfaceOutput {\n    discard;\n    return surface_output_from_input(in);\n}\n",
            ),
        ])
        .expect_err("discard must fail SurfaceShaderData::new preflight");
        assert_eq!(preflight_err.code, "E-RENDER");
        assert!(
            preflight_err.message.contains("[origin main.wgsl:4]"),
            "preflight error must map back to main.wgsl:4, got: {}",
            preflight_err.message
        );

        // Cross-fragment mismatched delimiter exercises `annotate_preflight_error`'s
        // `[origin <close_frag>:<line>; opened at <open_frag>:<line>]` branch.
        let mismatch_err = build_surface_shader_from_fragments(&[
            SurfaceShaderFragment::new("helpers.wgsl", "// h1\n// h2\nfn open_paren(x: f32\n"),
            SurfaceShaderFragment::new("main.wgsl", "// m1\n// m2\n// m3\n}\n"),
        ])
        .expect_err("mismatched cross-fragment delimiter must fail preflight");
        assert_eq!(mismatch_err.code, "E-RENDER");
        assert!(
            mismatch_err.message.contains("mismatched '}'")
                && mismatch_err
                    .message
                    .contains("[origin main.wgsl:4; opened at helpers.wgsl:3]"),
            "cross-fragment delimiter error must annotate both closing and opening origins, got: {}",
            mismatch_err.message
        );
    }
}
