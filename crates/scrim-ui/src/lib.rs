//! Clean-room, bit-exact cross-architecture (`x86_64 == arm64`, `dev == release`)
//! deterministic UI layout, zero-allocation steady-state dirty-flag display-list
//! pipeline, software RGBA8 rasterizer + PNG codec, 6-direction focus navigation,
//! `SUID` v1/v2 binary checkpoints, and agent-first WCAG 2.1 QA crate for **Scrim**.
//!
//! # Design, Scope & Guarantees
//! - `#![forbid(unsafe_code)]`, zero GPU/window/OS-thread/wall-clock dependencies,
//!   zero `HashMap`/`HashSet`, and zero mutable globals or `thread_local!` state.
//! - **12 widgets & 4 layouts ([`tree`], [`layout`]):** `Box`, `Label`, `Button`,
//!   `Choice`, `Chip`, `Check`, `Slider`, `Progress`, `Radial`, `Canvas`, `Image`,
//!   and `Scroll` arranged via `Column`, `Row`, `Stack`, and `Grid`.
//! - **Dirty-flag zero-alloc steady state ([`layout`], [`display`]):** Unchanged
//!   frames return `Ok(false)` with zero layout/paint work; paint-only updates
//!   (focus, slider, scroll offset, in-place canvas edits) skip layout and reuse
//!   display-list buffers; `TextWrapCache` avoids re-wrapping unchanged text.
//! - **Software rasterizer & PNG ([`raster`], [`font`]):** Zero-alloc `rasterize_rgba8`
//!   / `rasterize_rgba8_with_font` supporting SDF rounded rects, borders, built-in 5×7
//!   bitmap glyphs and opt-in caller-supplied `R8` coverage [`GlyphAtlas`]es, radial arcs,
//!   clipped image/canvas blits, and integer straight-alpha `src_over`, plus `UiImage`
//!   pure-Rust PNG I/O (`png = "0.18"`).
//! - **Canonical `SUID` v1/v2 checkpoints ([`checkpoint`]):** Strict DoS-guarded,
//!   `-0.0`/NaN-rejecting opaque `"ui::state"` persistence inside `Sim::snapshot()`
//!   (`SUID` v1 byte-exact for default 5×7; `SUID` v2 for authored [`GlyphAtlas`] with
//!   verified `content_hash` and explicit `decode_suid_with_font`).
//! - **Agent QA & introspection ([`qa`], [`plugin`]):** Exact WCAG 2.1 contrast,
//!   overlap/clip/bounds/hit-target/focus-reachability detectors, `ui::describe` /
//!   `ui::probe` / `ui::script` plugin methods, and 7 non-vacuous `ui::*` assertions.

#![forbid(unsafe_code)]

pub mod checkpoint;
pub mod display;
pub mod font;
pub mod font5x7;
pub mod input;
pub mod layout;
pub mod plugin;
pub mod qa;
pub mod raster;
pub mod theme;
pub mod tree;

pub use checkpoint::{
    MAX_SNAPSHOT_BYTES, SUID_MAGIC, SUID_VERSION, SUID_VERSION_FONT, decode_suid,
    decode_suid_with_font, encode_suid,
};
pub use display::{
    MAX_DISPLAY_BATCHES, MAX_DISPLAY_QUADS, QuadKind, TextureRef, UiBatch, UiDisplayList, UiQuad,
};
pub use font::{
    BUILTIN_FONT_HASH, BUILTIN_FONT_REVISION, GlyphAtlas, GlyphAtlasDesc, GlyphEntry, GlyphMetrics,
    MAX_FONT_ATLAS_BYTES, MAX_FONT_ATLAS_DIM, MAX_FONT_CMAP_ENTRIES, MAX_FONT_GLYPHS,
};
pub use font5x7::{
    ASCII_FIRST, ASCII_LAST, FontAtlas, GLYPH_COUNT, GLYPH_H, GLYPH_W, bake_r8_atlas, glyph_5x7,
    glyph_index, glyph_pixel,
};
pub use input::{
    FocusDir, MAX_SCRIPT_OPS, UiActionOutcome, UiScriptOp, UiScriptReport, activate_node,
    apply_script, auto_scroll_into_view, clamp_scroll, hit_test, move_focus,
};
pub use layout::{
    DIRTY_ALL, DIRTY_LAYOUT, DIRTY_PAINT, DIRTY_TREE, LayoutScratch, MAX_WRAP_CACHE_ENTRIES,
    MAX_WRAP_SPANS, TextWrapCache, UiEngine, UiPipelineStats, WrapEntry, WrapKey,
};
pub use plugin::{
    ASSERTIONS, METHODS, PLUGIN, UiConfig, UiEvent, UiEventKind, UiStore, UiTelemetry, step_ui,
};
pub use qa::{
    GEOM_EPS_PX, MAX_QA_WARNINGS, UiQaBudgets, UiQaReport, UiWarning, describe_ui_json,
    evaluate_qa, probe_ui_json, relative_luminance, srgb_to_linear_channel, wcag_contrast_ratio,
};
pub use raster::{
    MAX_PNG_DECODE_BYTES, MAX_PNG_INPUT_BYTES, MAX_RASTER_DIM, UiImage, UiRasterStats, decode_png,
    encode_png, rasterize_rgba8, rasterize_rgba8_with_font, src_over_rgba8, write_png,
};
pub use theme::{
    MAX_THEME_FILE_BYTES, ThemeContrast, ThemeFocus, ThemePalette, ThemeRadii, ThemeSpacing,
    ThemeTypography, UiTheme, parse_color_rgba,
};
pub use tree::{
    Align, Justify, Layout, MAX_ACTION_BYTES, MAX_ASSET_BYTES, MAX_ASSET_DIM,
    MAX_CHILDREN_PER_NODE, MAX_CHOICE_ITEMS, MAX_GRID_COLUMNS, MAX_KEY_BYTES, MAX_TEXT_BYTES,
    MAX_TOTAL_ASSET_BYTES, MAX_UI_DEPTH, MAX_UI_NODES, NodeId, SizeSpec, UiAssets, UiCanvasBuf,
    UiImageBuf, UiNode, UiRect, UiTree, WidgetKind,
};

use scrim_core::{Error, Value};

/// Constructs a prescriptive `E-UI` error.
#[inline]
pub fn ui_err(msg: impl Into<String>) -> Error {
    Error::new("E-UI", msg)
}

/// Canonicalizes `-0.0` to `+0.0` for bit-exact hashing and serialization.
#[inline]
pub fn canon_f32(x: f32) -> f32 {
    if x == 0.0 { 0.0 } else { x }
}

pub(crate) fn reject_unknown_params(
    name: &str,
    params: &Value,
    allowed: &[&str],
) -> Result<(), Error> {
    let Some(obj) = params.as_object() else {
        return Err(Error::path(format!(
            "{name} params must be a JSON object, got {params}"
        )));
    };
    for key in obj.keys() {
        if !allowed.contains(&key.as_str()) {
            return Err(Error::path(format!(
                "{name} received unknown parameter `{key}` (allowed: {allowed:?})"
            )));
        }
    }
    Ok(())
}

pub(crate) fn opt_f32_param(
    name: &str,
    params: &Value,
    key: &str,
    default: f32,
) -> Result<f32, Error> {
    let Some(v) = params.get(key) else {
        return Ok(canon_f32(default));
    };
    let Some(f) = v.as_f64() else {
        return Err(Error::path(format!(
            "{name} param `{key}` must be a finite number"
        )));
    };
    let f32v = f as f32;
    if !f32v.is_finite() {
        return Err(Error::path(format!("{name} param `{key}` must be finite")));
    }
    Ok(canon_f32(f32v))
}

pub(crate) fn opt_bool_param(
    name: &str,
    params: &Value,
    key: &str,
    default: bool,
) -> Result<bool, Error> {
    let Some(v) = params.get(key) else {
        return Ok(default);
    };
    v.as_bool()
        .ok_or_else(|| Error::path(format!("{name} param `{key}` must be a boolean")))
}
