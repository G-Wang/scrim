//! Canonical `SUID` v1/v2 binary checkpoint encoder/decoder for [`UiEngine`].
//!
//! Guarantees:
//! - Deterministic little-endian wire format (`magic = b"SUID"`, `version = 1`
//!   for the default 5×7 face, `version = 2` when an authored [`GlyphAtlas`]
//!   is installed).
//! - Strictly rejects truncated payloads, trailing bytes, non-finite floats,
//!   negative zero (`0x8000_0000`), reserved flag bits, cyclic/out-of-bounds
//!   parent links, duplicate/unsorted asset/glyph/cmap keys, tampered font
//!   content hashes, and DoS counts exceeding [`MAX_SNAPSHOT_BYTES`] (`40 MiB`)
//!   before allocating.
//! - Transient pipeline stats (`layout_passes`, `paint_passes`, wrap cache
//!   counters) are excluded from `SUID` so snapshots and `Sim::hash()` depend
//!   strictly on deterministic UI state.

use scrim_core::Error;
use std::collections::BTreeMap;

use crate::canon_f32;
use crate::font::{
    BUILTIN_FONT_REVISION, GlyphAtlas, GlyphAtlasDesc, GlyphMetrics, MAX_FONT_CMAP_ENTRIES,
    MAX_FONT_GLYPHS, check_font_atlas_dims,
};
use crate::layout::{DIRTY_ALL, UiEngine, validate_viewport};
use crate::theme::{
    ThemeContrast, ThemeFocus, ThemePalette, ThemeRadii, ThemeSpacing, ThemeTypography, UiTheme,
};
use crate::tree::{
    Align, Justify, Layout, MAX_ACTION_BYTES, MAX_CHOICE_ITEMS, MAX_KEY_BYTES, MAX_TEXT_BYTES,
    MAX_TOTAL_ASSET_BYTES, MAX_UI_NODES, NodeId, SizeSpec, UiAssets, UiCanvasBuf, UiImageBuf,
    UiNode, WidgetKind, check_asset_dims,
};

/// 4-byte binary magic for `scrim-ui` checkpoints.
pub const SUID_MAGIC: [u8; 4] = *b"SUID";
/// Base `SUID` binary schema version (default 5×7 monochrome font, byte-exact).
pub const SUID_VERSION: u32 = 1;
/// Extended `SUID` binary schema version carrying a canonical authored [`GlyphAtlas`]
/// and verified `(revision, content_hash)` identity.
pub const SUID_VERSION_FONT: u32 = 2;
/// Hard byte cap on encoded/decoded `SUID` payloads (`40 MiB`, covering max-budget
/// assets (`24 MiB`) + tree text (`4 MiB`) + node headers (`~2.7 MiB`) + max-budget
/// authored `GlyphAtlas` (`3.125 MiB`) with headroom while staying well inside
/// `scrim-core`'s `64 MiB` `DecodeLimits::max_alloc_bytes`).
pub const MAX_SNAPSHOT_BYTES: usize = 40 * 1024 * 1024;

const NONE_U32: u32 = u32::MAX;

/// Encodes `engine` into canonical `SUID` bytes (`SUID` v1 when using the built-in
/// 5×7 font, or `SUID` v2 when an authored [`GlyphAtlas`] is installed).
pub fn encode_suid(engine: &UiEngine) -> Result<Vec<u8>, Error> {
    validate_viewport(engine.viewport_w, engine.viewport_h)?;
    engine.theme.validate()?;
    if engine.tree.nodes.len() > MAX_UI_NODES {
        return Err(Error::snapshot(format!(
            "SUID encode: {} nodes exceeds MAX_UI_NODES ({MAX_UI_NODES})",
            engine.tree.nodes.len()
        )));
    }
    if engine.assets.total_bytes() > MAX_TOTAL_ASSET_BYTES {
        return Err(Error::snapshot(format!(
            "SUID encode: total asset bytes {} exceeds limit ({MAX_TOTAL_ASSET_BYTES})",
            engine.assets.total_bytes()
        )));
    }

    let version = if engine.glyph_atlas.is_some() {
        SUID_VERSION_FONT
    } else {
        SUID_VERSION
    };
    let mut w = Writer::new();
    w.write_bytes(&SUID_MAGIC)?;
    w.write_u32(version)?;
    w.write_f32(engine.viewport_w)?;
    w.write_f32(engine.viewport_h)?;

    encode_theme(&mut w, &engine.theme)?;

    w.write_u32(engine.focused.map_or(NONE_U32, |id| id.0))?;
    w.write_u32(engine.hovered.map_or(NONE_U32, |id| id.0))?;
    w.write_u32(engine.active.map_or(NONE_U32, |id| id.0))?;

    w.write_u32(engine.tree.nodes.len() as u32)?;
    for (idx, node) in engine.tree.nodes.iter().enumerate() {
        if node.id.index() != idx {
            return Err(Error::snapshot(format!(
                "SUID encode: node slot {idx} has mismatched id {:?}",
                node.id
            )));
        }
        node.validate().map_err(|e| Error::snapshot(e.message))?;
        encode_node(&mut w, node)?;
    }

    // Assets (BTreeMap guarantees strictly ascending keys).
    w.write_u32(engine.assets.canvases.len() as u32)?;
    for (&id, buf) in &engine.assets.canvases {
        check_asset_dims("Canvas", buf.width, buf.height)
            .map_err(|e| Error::snapshot(e.message))?;
        let expected = (buf.width as usize) * (buf.height as usize) * 4;
        if buf.rgba.len() != expected {
            return Err(Error::snapshot("SUID encode: canvas byte length mismatch"));
        }
        w.write_u32(id)?;
        w.write_u32(buf.width)?;
        w.write_u32(buf.height)?;
        w.write_u64(buf.generation)?;
        w.write_u32(buf.rgba.len() as u32)?;
        w.write_bytes(&buf.rgba)?;
    }

    w.write_u32(engine.assets.images.len() as u32)?;
    for (&id, buf) in &engine.assets.images {
        check_asset_dims("Image", buf.width, buf.height).map_err(|e| Error::snapshot(e.message))?;
        let expected = (buf.width as usize) * (buf.height as usize) * 4;
        if buf.rgba.len() != expected {
            return Err(Error::snapshot("SUID encode: image byte length mismatch"));
        }
        w.write_u32(id)?;
        w.write_u32(buf.width)?;
        w.write_u32(buf.height)?;
        w.write_u32(buf.rgba.len() as u32)?;
        w.write_bytes(&buf.rgba)?;
    }

    if let Some(atlas) = &engine.glyph_atlas {
        encode_glyph_atlas(&mut w, atlas)?;
    }

    Ok(w.buf)
}

/// Decodes canonical `SUID` v1 or v2 bytes into a validated [`UiEngine`] ready for `update()`.
pub fn decode_suid(bytes: &[u8]) -> Result<UiEngine, Error> {
    decode_suid_inner(bytes, None)
}

/// Decodes `bytes` and explicitly validates that the restored engine's active font
/// `(revision, content_hash)` matches `expected_font` (`None` for the built-in 5×7
/// font, or `Some(&atlas)` for a specific authored [`GlyphAtlas`]).
///
/// Validates font identity before running layout/paint and fails loudly with `E-SNAPSHOT`
/// on built-in vs authored mismatch, revision mismatch, or content-hash mismatch so
/// dynamic atlas swaps can never silently desync across checkpoint restore.
pub fn decode_suid_with_font(
    bytes: &[u8],
    expected_font: Option<&GlyphAtlas>,
) -> Result<UiEngine, Error> {
    decode_suid_inner(bytes, Some(expected_font))
}

fn decode_suid_inner(
    bytes: &[u8],
    expected_font: Option<Option<&GlyphAtlas>>,
) -> Result<UiEngine, Error> {
    if bytes.len() > MAX_SNAPSHOT_BYTES {
        return Err(Error::snapshot(format!(
            "SUID payload length {} exceeds MAX_SNAPSHOT_BYTES ({MAX_SNAPSHOT_BYTES})",
            bytes.len()
        )));
    }
    let mut r = Reader::new(bytes);
    let magic = r.take_array::<4>()?;
    if magic != SUID_MAGIC {
        return Err(Error::snapshot(format!(
            "invalid SUID magic: expected {SUID_MAGIC:?}, got {magic:?}"
        )));
    }
    let version = r.take_u32()?;
    if version != SUID_VERSION && version != SUID_VERSION_FONT {
        return Err(Error::snapshot(format!(
            "unsupported SUID version {version} (expected {SUID_VERSION} or {SUID_VERSION_FONT})"
        )));
    }
    if let Some(exp) = expected_font {
        match (exp, version) {
            (None, SUID_VERSION_FONT) => {
                return Err(Error::snapshot(
                    "SUID font mismatch: checkpoint is SUID v2 (authored GlyphAtlas), expected built-in 5x7 font",
                ));
            }
            (Some(expected), SUID_VERSION) => {
                return Err(Error::snapshot(format!(
                    "SUID font mismatch: checkpoint uses built-in 5x7 font, expected authored GlyphAtlas (revision={}, hash={:016x})",
                    expected.revision(),
                    expected.content_hash()
                )));
            }
            _ => {}
        }
    }
    let viewport_w = r.take_strict_f32("viewport_w")?;
    let viewport_h = r.take_strict_f32("viewport_h")?;
    validate_viewport(viewport_w, viewport_h).map_err(|e| Error::snapshot(e.message))?;

    let theme = decode_theme(&mut r)?;
    theme.validate().map_err(|e| Error::snapshot(e.message))?;

    let focused_raw = r.take_u32()?;
    let hovered_raw = r.take_u32()?;
    let active_raw = r.take_u32()?;

    let node_count = r.take_u32()? as usize;
    if node_count > MAX_UI_NODES {
        return Err(Error::snapshot(format!(
            "SUID node_count {node_count} exceeds MAX_UI_NODES ({MAX_UI_NODES})"
        )));
    }
    // Minimum encoded node size is at least 48 bytes; fail before reserving on bogus counts.
    const MIN_NODE_BYTES: usize = 48;
    if node_count > r.remaining() / MIN_NODE_BYTES {
        return Err(Error::snapshot(format!(
            "SUID node_count {node_count} impossible for remaining {} bytes",
            r.remaining()
        )));
    }

    let mut nodes = Vec::with_capacity(node_count.min(1024));
    for i in 0..node_count {
        let node = decode_node(&mut r, NodeId(i as u32), node_count)?;
        nodes.push(node);
    }

    let focused = decode_opt_node_id(focused_raw, node_count, "focused")?;
    let hovered = decode_opt_node_id(hovered_raw, node_count, "hovered")?;
    let active = decode_opt_node_id(active_raw, node_count, "active")?;

    let mut total_asset_bytes = 0usize;

    // Canvases (strictly ascending IDs)
    let canvas_count = r.take_u32()? as usize;
    const MIN_CANVAS_BYTES: usize = 24;
    if canvas_count > r.remaining() / MIN_CANVAS_BYTES {
        return Err(Error::snapshot(format!(
            "SUID canvas_count {canvas_count} exceeds remaining bytes"
        )));
    }
    let mut canvases = BTreeMap::new();
    let mut prev_cid: Option<u32> = None;
    for _ in 0..canvas_count {
        let id = r.take_u32()?;
        if let Some(prev) = prev_cid
            && id <= prev
        {
            return Err(Error::snapshot(format!(
                "SUID canvas IDs not strictly ascending ({id} after {prev})"
            )));
        }
        prev_cid = Some(id);
        let width = r.take_u32()?;
        let height = r.take_u32()?;
        check_asset_dims("Canvas", width, height).map_err(|e| Error::snapshot(e.message))?;
        let generation = r.take_u64()?;
        let rgba_len = r.take_u32()? as usize;
        let expected = (width as usize) * (height as usize) * 4;
        if rgba_len != expected {
            return Err(Error::snapshot(format!(
                "SUID canvas {id} rgba_len {rgba_len} != {expected}"
            )));
        }
        total_asset_bytes = total_asset_bytes
            .checked_add(rgba_len)
            .filter(|&t| t <= MAX_TOTAL_ASSET_BYTES)
            .ok_or_else(|| Error::snapshot("SUID total asset bytes exceed limit"))?;
        let rgba = r.take_slice(rgba_len)?.to_vec();
        canvases.insert(
            id,
            UiCanvasBuf {
                width,
                height,
                generation,
                rgba,
            },
        );
    }

    // Images (strictly ascending IDs)
    let image_count = r.take_u32()? as usize;
    const MIN_IMAGE_BYTES: usize = 16;
    if image_count > r.remaining() / MIN_IMAGE_BYTES {
        return Err(Error::snapshot(format!(
            "SUID image_count {image_count} exceeds remaining bytes"
        )));
    }
    let mut images = BTreeMap::new();
    let mut prev_iid: Option<u32> = None;
    for _ in 0..image_count {
        let id = r.take_u32()?;
        if let Some(prev) = prev_iid
            && id <= prev
        {
            return Err(Error::snapshot(format!(
                "SUID image IDs not strictly ascending ({id} after {prev})"
            )));
        }
        prev_iid = Some(id);
        let width = r.take_u32()?;
        let height = r.take_u32()?;
        check_asset_dims("Image", width, height).map_err(|e| Error::snapshot(e.message))?;
        let rgba_len = r.take_u32()? as usize;
        let expected = (width as usize) * (height as usize) * 4;
        if rgba_len != expected {
            return Err(Error::snapshot(format!(
                "SUID image {id} rgba_len {rgba_len} != {expected}"
            )));
        }
        total_asset_bytes = total_asset_bytes
            .checked_add(rgba_len)
            .filter(|&t| t <= MAX_TOTAL_ASSET_BYTES)
            .ok_or_else(|| Error::snapshot("SUID total asset bytes exceed limit"))?;
        let rgba = r.take_slice(rgba_len)?.to_vec();
        images.insert(
            id,
            UiImageBuf {
                width,
                height,
                rgba,
            },
        );
    }

    let glyph_atlas = if version == SUID_VERSION_FONT {
        Some(decode_glyph_atlas(&mut r)?)
    } else {
        None
    };

    if r.remaining() != 0 {
        return Err(Error::snapshot(format!(
            "SUID payload has {} trailing byte(s)",
            r.remaining()
        )));
    }

    if let Some(Some(expected)) = expected_font {
        let Some(actual) = glyph_atlas.as_ref() else {
            return Err(Error::snapshot(format!(
                "SUID font mismatch: checkpoint uses built-in 5x7 font, expected authored GlyphAtlas (revision={}, hash={:016x})",
                expected.revision(),
                expected.content_hash()
            )));
        };
        if expected.revision() != actual.revision()
            || expected.content_hash() != actual.content_hash()
        {
            return Err(Error::snapshot(format!(
                "SUID font mismatch: checkpoint has (revision={}, hash={:016x}), expected (revision={}, hash={:016x})",
                actual.revision(),
                actual.content_hash(),
                expected.revision(),
                expected.content_hash()
            )));
        }
    }

    let mut engine =
        UiEngine::new(viewport_w, viewport_h, theme).map_err(|e| Error::snapshot(e.message))?;
    engine.tree.nodes = nodes;
    engine.assets = UiAssets { canvases, images };
    engine.glyph_atlas = glyph_atlas;
    engine.focused = focused;
    engine.hovered = hovered;
    engine.active = active;
    engine.dirty = DIRTY_ALL;

    // Validate acyclicity, depth caps, and CSR construction immediately on decode.
    engine
        .tree
        .rebuild_csr()
        .map_err(|e| Error::snapshot(e.message))?;
    if let Some(f) = engine.focused
        && !engine.is_node_focusable(f)
    {
        return Err(Error::snapshot(format!(
            "SUID focused node {:?} is not focusable",
            f
        )));
    }
    engine.update().map_err(|e| Error::snapshot(e.message))?;
    Ok(engine)
}

fn encode_glyph_atlas(w: &mut Writer, atlas: &GlyphAtlas) -> Result<(), Error> {
    w.write_u64(atlas.revision())?;
    w.write_u64(atlas.content_hash())?;
    w.write_u32(atlas.width())?;
    w.write_u32(atlas.height())?;
    w.write_f32(atlas.line_height_px())?;
    w.write_f32(atlas.baseline_px())?;
    w.write_f32(atlas.base_scale())?;
    w.write_u32(atlas.fallback_glyph_id())?;

    w.write_u32(atlas.glyphs().len() as u32)?;
    for entry in atlas.glyphs() {
        let m = entry.metrics;
        w.write_u32(m.id)?;
        for v in m.atlas_rect {
            w.write_u32(v)?;
        }
        w.write_f32(m.advance_px)?;
        w.write_f32(m.bearing_x_px)?;
        w.write_f32(m.bearing_y_px)?;
        w.write_f32(m.width_px)?;
        w.write_f32(m.height_px)?;
    }

    w.write_u32(atlas.cmap_len() as u32)?;
    for (ch, gid) in atlas.cmap_entries() {
        w.write_u32(ch as u32)?;
        w.write_u32(gid)?;
    }

    w.write_u32(atlas.bytes().len() as u32)?;
    w.write_bytes(atlas.bytes())?;
    Ok(())
}

fn decode_glyph_atlas(r: &mut Reader<'_>) -> Result<GlyphAtlas, Error> {
    let revision = r.take_u64()?;
    if revision == BUILTIN_FONT_REVISION {
        return Err(Error::snapshot("SUID v2 glyph atlas revision must be >= 1"));
    }
    let stored_hash = r.take_u64()?;
    let width = r.take_u32()?;
    let height = r.take_u32()?;
    let expected_bytes =
        check_font_atlas_dims(width, height).map_err(|e| Error::snapshot(e.message))?;
    let line_height_px = r.take_strict_f32("font.line_height_px")?;
    let baseline_px = r.take_strict_f32("font.baseline_px")?;
    let base_scale = r.take_strict_f32("font.base_scale")?;
    let fallback_glyph_id = r.take_u32()?;

    let glyph_count = r.take_u32()? as usize;
    const GLYPH_WIRE_BYTES: usize = 40;
    if glyph_count == 0
        || glyph_count > MAX_FONT_GLYPHS
        || glyph_count > r.remaining() / GLYPH_WIRE_BYTES
    {
        return Err(Error::snapshot(format!(
            "SUID v2 glyph_count {glyph_count} invalid or exceeds remaining bytes"
        )));
    }
    let mut glyphs = Vec::with_capacity(glyph_count.min(1024));
    let mut prev_gid: Option<u32> = None;
    for _ in 0..glyph_count {
        let id = r.take_u32()?;
        if let Some(prev) = prev_gid
            && id <= prev
        {
            return Err(Error::snapshot(format!(
                "SUID v2 glyph IDs not strictly ascending ({id} after {prev})"
            )));
        }
        prev_gid = Some(id);
        let atlas_rect = [r.take_u32()?, r.take_u32()?, r.take_u32()?, r.take_u32()?];
        let advance_px = r.take_strict_f32("glyph.advance_px")?;
        let bearing_x_px = r.take_strict_f32("glyph.bearing_x_px")?;
        let bearing_y_px = r.take_strict_f32("glyph.bearing_y_px")?;
        let width_px = r.take_strict_f32("glyph.width_px")?;
        let height_px = r.take_strict_f32("glyph.height_px")?;
        glyphs.push(GlyphMetrics {
            id,
            atlas_rect,
            advance_px,
            bearing_x_px,
            bearing_y_px,
            width_px,
            height_px,
        });
    }

    let cmap_count = r.take_u32()? as usize;
    const CMAP_WIRE_BYTES: usize = 8;
    if cmap_count > MAX_FONT_CMAP_ENTRIES || cmap_count > r.remaining() / CMAP_WIRE_BYTES {
        return Err(Error::snapshot(format!(
            "SUID v2 cmap_count {cmap_count} invalid or exceeds remaining bytes"
        )));
    }
    let mut cmap = BTreeMap::new();
    let mut prev_cp: Option<u32> = None;
    for _ in 0..cmap_count {
        let cp = r.take_u32()?;
        if let Some(prev) = prev_cp
            && cp <= prev
        {
            return Err(Error::snapshot(format!(
                "SUID v2 cmap codepoints not strictly ascending ({cp} after {prev})"
            )));
        }
        prev_cp = Some(cp);
        let ch = char::from_u32(cp)
            .ok_or_else(|| Error::snapshot(format!("SUID v2 invalid Unicode scalar 0x{cp:x}")))?;
        let gid = r.take_u32()?;
        cmap.insert(ch, gid);
    }

    let bytes_len = r.take_u32()? as usize;
    if bytes_len != expected_bytes {
        return Err(Error::snapshot(format!(
            "SUID v2 glyph atlas bytes_len {bytes_len} != expected {expected_bytes}"
        )));
    }
    let bytes = r.take_slice(bytes_len)?.to_vec();

    let atlas = GlyphAtlas::new(GlyphAtlasDesc {
        width,
        height,
        bytes,
        line_height_px,
        baseline_px,
        base_scale,
        revision,
        fallback_glyph_id,
        glyphs,
        cmap,
    })
    .map_err(|e| Error::snapshot(e.message))?;

    if atlas.content_hash() != stored_hash {
        return Err(Error::snapshot(format!(
            "SUID v2 glyph atlas content_hash mismatch: payload declared {:016x}, computed {:016x}",
            stored_hash,
            atlas.content_hash()
        )));
    }
    Ok(atlas)
}

fn decode_opt_node_id(raw: u32, count: usize, field: &str) -> Result<Option<NodeId>, Error> {
    if raw == NONE_U32 {
        Ok(None)
    } else if (raw as usize) < count {
        Ok(Some(NodeId(raw)))
    } else {
        Err(Error::snapshot(format!(
            "SUID {field} node id {raw} out of bounds (count={count})"
        )))
    }
}

fn encode_theme(w: &mut Writer, t: &UiTheme) -> Result<(), Error> {
    w.write_f32(t.spacing.unit_px)?;
    w.write_f32(t.spacing.pad_sm)?;
    w.write_f32(t.spacing.pad_md)?;
    w.write_f32(t.spacing.pad_lg)?;
    w.write_f32(t.spacing.gap_sm)?;
    w.write_f32(t.spacing.gap_md)?;
    w.write_f32(t.spacing.gap_lg)?;
    w.write_f32(t.spacing.border_px)?;
    w.write_f32(t.spacing.scrollbar_px)?;

    w.write_f32(t.radii.none)?;
    w.write_f32(t.radii.sm)?;
    w.write_f32(t.radii.md)?;
    w.write_f32(t.radii.lg)?;
    w.write_f32(t.radii.pill)?;

    w.write_u8(t.typography.scale_sm)?;
    w.write_u8(t.typography.scale_md)?;
    w.write_u8(t.typography.scale_lg)?;
    w.write_f32(t.typography.line_gap_px)?;
    w.write_f32(t.typography.letter_gap_px)?;

    for col in [
        t.palette.canvas_bg,
        t.palette.surface,
        t.palette.surface_alt,
        t.palette.control_bg,
        t.palette.control_hover,
        t.palette.control_active,
        t.palette.accent,
        t.palette.accent_fg,
        t.palette.text,
        t.palette.text_muted,
        t.palette.border,
        t.palette.track_bg,
        t.palette.track_fill,
        t.palette.danger,
        t.palette.ok,
    ] {
        w.write_bytes(&col)?;
    }

    w.write_bytes(&t.focus.ring_color)?;
    w.write_f32(t.focus.ring_width_px)?;
    w.write_f32(t.focus.ring_offset_px)?;

    w.write_f32(t.contrast.min_normal)?;
    w.write_f32(t.contrast.min_large)?;
    w.write_u8(t.contrast.large_scale_threshold)?;
    Ok(())
}

fn decode_theme(r: &mut Reader<'_>) -> Result<UiTheme, Error> {
    let spacing = ThemeSpacing {
        unit_px: r.take_strict_f32("spacing.unit_px")?,
        pad_sm: r.take_strict_f32("spacing.pad_sm")?,
        pad_md: r.take_strict_f32("spacing.pad_md")?,
        pad_lg: r.take_strict_f32("spacing.pad_lg")?,
        gap_sm: r.take_strict_f32("spacing.gap_sm")?,
        gap_md: r.take_strict_f32("spacing.gap_md")?,
        gap_lg: r.take_strict_f32("spacing.gap_lg")?,
        border_px: r.take_strict_f32("spacing.border_px")?,
        scrollbar_px: r.take_strict_f32("spacing.scrollbar_px")?,
    };
    let radii = ThemeRadii {
        none: r.take_strict_f32("radii.none")?,
        sm: r.take_strict_f32("radii.sm")?,
        md: r.take_strict_f32("radii.md")?,
        lg: r.take_strict_f32("radii.lg")?,
        pill: r.take_strict_f32("radii.pill")?,
    };
    let typography = ThemeTypography {
        scale_sm: r.take_u8()?,
        scale_md: r.take_u8()?,
        scale_lg: r.take_u8()?,
        line_gap_px: r.take_strict_f32("typography.line_gap_px")?,
        letter_gap_px: r.take_strict_f32("typography.letter_gap_px")?,
    };
    let palette = ThemePalette {
        canvas_bg: r.take_array::<4>()?,
        surface: r.take_array::<4>()?,
        surface_alt: r.take_array::<4>()?,
        control_bg: r.take_array::<4>()?,
        control_hover: r.take_array::<4>()?,
        control_active: r.take_array::<4>()?,
        accent: r.take_array::<4>()?,
        accent_fg: r.take_array::<4>()?,
        text: r.take_array::<4>()?,
        text_muted: r.take_array::<4>()?,
        border: r.take_array::<4>()?,
        track_bg: r.take_array::<4>()?,
        track_fill: r.take_array::<4>()?,
        danger: r.take_array::<4>()?,
        ok: r.take_array::<4>()?,
    };
    let focus = ThemeFocus {
        ring_color: r.take_array::<4>()?,
        ring_width_px: r.take_strict_f32("focus.ring_width_px")?,
        ring_offset_px: r.take_strict_f32("focus.ring_offset_px")?,
    };
    let contrast = ThemeContrast {
        min_normal: r.take_strict_f32("contrast.min_normal")?,
        min_large: r.take_strict_f32("contrast.min_large")?,
        large_scale_threshold: r.take_u8()?,
    };
    Ok(UiTheme {
        spacing,
        radii,
        typography,
        palette,
        focus,
        contrast,
    })
}

fn encode_size_spec(w: &mut Writer, s: SizeSpec) -> Result<(), Error> {
    match s {
        SizeSpec::Auto => w.write_u8(0),
        SizeSpec::Fixed(v) => {
            w.write_u8(1)?;
            w.write_f32(v)
        }
        SizeSpec::Grow(v) => {
            w.write_u8(2)?;
            w.write_f32(v)
        }
    }
}

fn decode_size_spec(r: &mut Reader<'_>, field: &str) -> Result<SizeSpec, Error> {
    match r.take_u8()? {
        0 => Ok(SizeSpec::Auto),
        1 => Ok(SizeSpec::Fixed(r.take_strict_f32(field)?)),
        2 => Ok(SizeSpec::Grow(r.take_strict_f32(field)?)),
        tag => Err(Error::snapshot(format!("invalid SizeSpec tag {tag}"))),
    }
}

fn encode_opt_color(w: &mut Writer, col: Option<[u8; 4]>) -> Result<(), Error> {
    match col {
        None => w.write_u8(0),
        Some(c) => {
            w.write_u8(1)?;
            w.write_bytes(&c)
        }
    }
}

fn decode_opt_color(r: &mut Reader<'_>) -> Result<Option<[u8; 4]>, Error> {
    match r.take_u8()? {
        0 => Ok(None),
        1 => Ok(Some(r.take_array::<4>()?)),
        tag => Err(Error::snapshot(format!("invalid Option<Color> tag {tag}"))),
    }
}

fn encode_node(w: &mut Writer, n: &UiNode) -> Result<(), Error> {
    w.write_u32(n.parent.map_or(NONE_U32, |p| p.0))?;
    w.write_str(&n.key)?;
    w.write_str(&n.action)?;
    match n.layout {
        Layout::Column => w.write_u8(0)?,
        Layout::Row => w.write_u8(1)?,
        Layout::Stack => w.write_u8(2)?,
        Layout::Grid { columns } => {
            w.write_u8(3)?;
            w.write_u16(columns)?;
        }
    }
    encode_size_spec(w, n.width)?;
    encode_size_spec(w, n.height)?;
    for &p in &n.padding {
        w.write_f32(p)?;
    }
    w.write_f32(n.gap)?;
    w.write_u8(match n.align {
        Align::Start => 0,
        Align::Center => 1,
        Align::End => 2,
        Align::Stretch => 3,
    })?;
    w.write_u8(match n.justify {
        Justify::Start => 0,
        Justify::Center => 1,
        Justify::End => 2,
        Justify::SpaceBetween => 3,
    })?;
    let flags: u8 = u8::from(n.visible)
        | (u8::from(n.enabled) << 1)
        | (u8::from(n.focusable) << 2)
        | (u8::from(n.clip_children) << 3);
    w.write_u8(flags)?;
    w.write_i32(n.tab_order)?;
    encode_opt_color(w, n.fg)?;
    encode_opt_color(w, n.bg)?;
    encode_opt_color(w, n.border)?;
    w.write_f32(n.border_width)?;
    w.write_f32(n.radius)?;

    match &n.kind {
        WidgetKind::Box => w.write_u8(0)?,
        WidgetKind::Label { text, scale, wrap } => {
            w.write_u8(1)?;
            w.write_str(text)?;
            w.write_u8(*scale)?;
            w.write_u8(u8::from(*wrap))?;
        }
        WidgetKind::Button { label, scale } => {
            w.write_u8(2)?;
            w.write_str(label)?;
            w.write_u8(*scale)?;
        }
        WidgetKind::Choice {
            options,
            selected,
            scale,
        } => {
            w.write_u8(3)?;
            w.write_u32(options.len() as u32)?;
            for opt in options {
                w.write_str(opt)?;
            }
            w.write_u32(*selected)?;
            w.write_u8(*scale)?;
        }
        WidgetKind::Chip {
            label,
            selected,
            scale,
        } => {
            w.write_u8(4)?;
            w.write_str(label)?;
            w.write_u8(u8::from(*selected))?;
            w.write_u8(*scale)?;
        }
        WidgetKind::Check {
            label,
            checked,
            scale,
        } => {
            w.write_u8(5)?;
            w.write_str(label)?;
            w.write_u8(u8::from(*checked))?;
            w.write_u8(*scale)?;
        }
        WidgetKind::Slider {
            value,
            min,
            max,
            step,
        } => {
            w.write_u8(6)?;
            w.write_f32(*value)?;
            w.write_f32(*min)?;
            w.write_f32(*max)?;
            w.write_f32(*step)?;
        }
        WidgetKind::Progress { value } => {
            w.write_u8(7)?;
            w.write_f32(*value)?;
        }
        WidgetKind::Radial {
            value,
            start_angle_rad,
            sweep_rad,
            thickness_px,
        } => {
            w.write_u8(8)?;
            w.write_f32(*value)?;
            w.write_f32(*start_angle_rad)?;
            w.write_f32(*sweep_rad)?;
            w.write_f32(*thickness_px)?;
        }
        WidgetKind::Canvas { id, width, height } => {
            w.write_u8(9)?;
            w.write_u32(*id)?;
            w.write_u32(*width)?;
            w.write_u32(*height)?;
        }
        WidgetKind::Image { id, width, height } => {
            w.write_u8(10)?;
            w.write_u32(*id)?;
            w.write_u32(*width)?;
            w.write_u32(*height)?;
        }
        WidgetKind::Scroll {
            content_w,
            content_h,
            offset_x,
            offset_y,
            show_bar,
        } => {
            w.write_u8(11)?;
            w.write_f32(*content_w)?;
            w.write_f32(*content_h)?;
            w.write_f32(*offset_x)?;
            w.write_f32(*offset_y)?;
            w.write_u8(u8::from(*show_bar))?;
        }
    }
    Ok(())
}

fn decode_node(r: &mut Reader<'_>, id: NodeId, node_count: usize) -> Result<UiNode, Error> {
    let parent_raw = r.take_u32()?;
    let parent = decode_opt_node_id(parent_raw, node_count, "parent")?;
    let key = r.take_str(MAX_KEY_BYTES, "key")?;
    let action = r.take_str(MAX_ACTION_BYTES, "action")?;
    let layout = match r.take_u8()? {
        0 => Layout::Column,
        1 => Layout::Row,
        2 => Layout::Stack,
        3 => Layout::Grid {
            columns: r.take_u16()?,
        },
        tag => return Err(Error::snapshot(format!("invalid Layout tag {tag}"))),
    };
    let width = decode_size_spec(r, "width")?;
    let height = decode_size_spec(r, "height")?;
    let padding = [
        r.take_strict_f32("padding[0]")?,
        r.take_strict_f32("padding[1]")?,
        r.take_strict_f32("padding[2]")?,
        r.take_strict_f32("padding[3]")?,
    ];
    let gap = r.take_strict_f32("gap")?;
    let align = match r.take_u8()? {
        0 => Align::Start,
        1 => Align::Center,
        2 => Align::End,
        3 => Align::Stretch,
        tag => return Err(Error::snapshot(format!("invalid Align tag {tag}"))),
    };
    let justify = match r.take_u8()? {
        0 => Justify::Start,
        1 => Justify::Center,
        2 => Justify::End,
        3 => Justify::SpaceBetween,
        tag => return Err(Error::snapshot(format!("invalid Justify tag {tag}"))),
    };
    let flags = r.take_u8()?;
    if (flags & !0b0000_1111) != 0 {
        return Err(Error::snapshot(format!(
            "SUID node {:?} has reserved flag bits set: 0x{flags:02x}",
            id
        )));
    }
    let visible = (flags & 1) != 0;
    let enabled = (flags & 2) != 0;
    let focusable = (flags & 4) != 0;
    let clip_children = (flags & 8) != 0;
    let tab_order = r.take_i32()?;
    let fg = decode_opt_color(r)?;
    let bg = decode_opt_color(r)?;
    let border = decode_opt_color(r)?;
    let border_width = r.take_strict_f32("border_width")?;
    let radius = r.take_strict_f32("radius")?;

    let kind = match r.take_u8()? {
        0 => WidgetKind::Box,
        1 => WidgetKind::Label {
            text: r.take_str(MAX_TEXT_BYTES, "Label.text")?,
            scale: r.take_u8()?,
            wrap: r.take_bool("Label.wrap")?,
        },
        2 => WidgetKind::Button {
            label: r.take_str(MAX_TEXT_BYTES, "Button.label")?,
            scale: r.take_u8()?,
        },
        3 => {
            let opt_count = r.take_u32()? as usize;
            if opt_count == 0 || opt_count > MAX_CHOICE_ITEMS {
                return Err(Error::snapshot(format!(
                    "SUID Choice options count {opt_count} out of range 1..={MAX_CHOICE_ITEMS}"
                )));
            }
            if opt_count > r.remaining() / 4 {
                return Err(Error::snapshot(
                    "SUID Choice options count exceeds remaining bytes",
                ));
            }
            let mut options = Vec::with_capacity(opt_count);
            for _ in 0..opt_count {
                options.push(r.take_str(MAX_TEXT_BYTES, "Choice.option")?);
            }
            let selected = r.take_u32()?;
            let scale = r.take_u8()?;
            WidgetKind::Choice {
                options,
                selected,
                scale,
            }
        }
        4 => WidgetKind::Chip {
            label: r.take_str(MAX_TEXT_BYTES, "Chip.label")?,
            selected: r.take_bool("Chip.selected")?,
            scale: r.take_u8()?,
        },
        5 => WidgetKind::Check {
            label: r.take_str(MAX_TEXT_BYTES, "Check.label")?,
            checked: r.take_bool("Check.checked")?,
            scale: r.take_u8()?,
        },
        6 => WidgetKind::Slider {
            value: r.take_strict_f32("Slider.value")?,
            min: r.take_strict_f32("Slider.min")?,
            max: r.take_strict_f32("Slider.max")?,
            step: r.take_strict_f32("Slider.step")?,
        },
        7 => WidgetKind::Progress {
            value: r.take_strict_f32("Progress.value")?,
        },
        8 => WidgetKind::Radial {
            value: r.take_strict_f32("Radial.value")?,
            start_angle_rad: r.take_strict_f32("Radial.start_angle_rad")?,
            sweep_rad: r.take_strict_f32("Radial.sweep_rad")?,
            thickness_px: r.take_strict_f32("Radial.thickness_px")?,
        },
        9 => WidgetKind::Canvas {
            id: r.take_u32()?,
            width: r.take_u32()?,
            height: r.take_u32()?,
        },
        10 => WidgetKind::Image {
            id: r.take_u32()?,
            width: r.take_u32()?,
            height: r.take_u32()?,
        },
        11 => WidgetKind::Scroll {
            content_w: r.take_strict_f32("Scroll.content_w")?,
            content_h: r.take_strict_f32("Scroll.content_h")?,
            offset_x: r.take_strict_f32("Scroll.offset_x")?,
            offset_y: r.take_strict_f32("Scroll.offset_y")?,
            show_bar: r.take_bool("Scroll.show_bar")?,
        },
        tag => return Err(Error::snapshot(format!("invalid WidgetKind tag {tag}"))),
    };

    let node = UiNode {
        id,
        parent,
        key,
        action,
        layout,
        width,
        height,
        padding,
        gap,
        align,
        justify,
        visible,
        enabled,
        focusable,
        clip_children,
        tab_order,
        fg,
        bg,
        border,
        border_width,
        radius,
        kind,
    };
    node.validate().map_err(|e| Error::snapshot(e.message))?;
    Ok(node)
}

struct Writer {
    buf: Vec<u8>,
}

impl Writer {
    fn new() -> Self {
        Self {
            buf: Vec::with_capacity(512),
        }
    }

    fn reserve_checked(&mut self, add: usize) -> Result<(), Error> {
        let next = self
            .buf
            .len()
            .checked_add(add)
            .ok_or_else(|| Error::snapshot("SUID writer length overflow"))?;
        if next > MAX_SNAPSHOT_BYTES {
            return Err(Error::snapshot(format!(
                "SUID encoded size {next} exceeds MAX_SNAPSHOT_BYTES ({MAX_SNAPSHOT_BYTES})"
            )));
        }
        Ok(())
    }

    fn write_bytes(&mut self, b: &[u8]) -> Result<(), Error> {
        self.reserve_checked(b.len())?;
        self.buf.extend_from_slice(b);
        Ok(())
    }

    fn write_u8(&mut self, v: u8) -> Result<(), Error> {
        self.write_bytes(&[v])
    }

    fn write_u16(&mut self, v: u16) -> Result<(), Error> {
        self.write_bytes(&v.to_le_bytes())
    }

    fn write_u32(&mut self, v: u32) -> Result<(), Error> {
        self.write_bytes(&v.to_le_bytes())
    }

    fn write_i32(&mut self, v: i32) -> Result<(), Error> {
        self.write_bytes(&v.to_le_bytes())
    }

    fn write_u64(&mut self, v: u64) -> Result<(), Error> {
        self.write_bytes(&v.to_le_bytes())
    }

    fn write_f32(&mut self, v: f32) -> Result<(), Error> {
        if !v.is_finite() {
            return Err(Error::snapshot("SUID encode encountered non-finite f32"));
        }
        self.write_u32(canon_f32(v).to_bits())
    }

    fn write_str(&mut self, s: &str) -> Result<(), Error> {
        self.write_u32(s.len() as u32)?;
        self.write_bytes(s.as_bytes())
    }
}

struct Reader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    #[inline]
    fn remaining(&self) -> usize {
        self.data.len().saturating_sub(self.pos)
    }

    fn take_slice(&mut self, len: usize) -> Result<&'a [u8], Error> {
        let end = self
            .pos
            .checked_add(len)
            .ok_or_else(|| Error::snapshot("SUID reader offset overflow"))?;
        if end > self.data.len() {
            return Err(Error::snapshot(format!(
                "SUID truncated: need {len} bytes at offset {}, only {} left",
                self.pos,
                self.remaining()
            )));
        }
        let s = &self.data[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    fn take_array<const N: usize>(&mut self) -> Result<[u8; N], Error> {
        let s = self.take_slice(N)?;
        let mut arr = [0u8; N];
        arr.copy_from_slice(s);
        Ok(arr)
    }

    fn take_u8(&mut self) -> Result<u8, Error> {
        Ok(self.take_array::<1>()?[0])
    }

    fn take_bool(&mut self, field: &str) -> Result<bool, Error> {
        match self.take_u8()? {
            0 => Ok(false),
            1 => Ok(true),
            v => Err(Error::snapshot(format!(
                "SUID invalid bool value {v} for `{field}`"
            ))),
        }
    }

    fn take_u16(&mut self) -> Result<u16, Error> {
        Ok(u16::from_le_bytes(self.take_array::<2>()?))
    }

    fn take_u32(&mut self) -> Result<u32, Error> {
        Ok(u32::from_le_bytes(self.take_array::<4>()?))
    }

    fn take_i32(&mut self) -> Result<i32, Error> {
        Ok(i32::from_le_bytes(self.take_array::<4>()?))
    }

    fn take_u64(&mut self) -> Result<u64, Error> {
        Ok(u64::from_le_bytes(self.take_array::<8>()?))
    }

    fn take_strict_f32(&mut self, field: &str) -> Result<f32, Error> {
        let bits = self.take_u32()?;
        if bits == 0x8000_0000 {
            return Err(Error::snapshot(format!(
                "SUID non-canonical -0.0 in `{field}`"
            )));
        }
        let v = f32::from_bits(bits);
        if !v.is_finite() {
            return Err(Error::snapshot(format!(
                "SUID non-finite float {v} in `{field}`"
            )));
        }
        Ok(v)
    }

    fn take_str(&mut self, max_bytes: usize, field: &str) -> Result<String, Error> {
        let len = self.take_u32()? as usize;
        if len > max_bytes {
            return Err(Error::snapshot(format!(
                "SUID string `{field}` length {len} exceeds max ({max_bytes})"
            )));
        }
        let bytes = self.take_slice(len)?;
        let s = std::str::from_utf8(bytes)
            .map_err(|e| Error::snapshot(format!("SUID string `{field}` invalid UTF-8: {e}")))?;
        Ok(s.to_owned())
    }
}
