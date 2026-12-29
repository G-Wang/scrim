//! Opt-in bounded WGSL `SurfaceShader` (`eval_surface`) validation, hashing, and splicing.
//!
//! Compiles with `--no-default-features` (zero `wgpu` dependency) so headless CPU IR
//! validation, serde bounds checking, and `Frame::ir_hash` work identically across
//! all feature sets.
//!
//! # Fixed Pure Contract
//!
//! Each registered snippet implements one pure WGSL function:
//!
//! ```wgsl
//! fn eval_surface(in: SurfaceInput) -> SurfaceOutput {
//!     var out = surface_output_from_input(in);
//!     // Modify out.albedo, out.roughness, out.metallic, out.emissive,
//!     // out.normal_offset, and/or out.alpha using `in` (pure math only).
//!     return out;
//! }
//! ```
//!
//! Snippets cannot declare bindings (`@group`/`@binding`), entry points
//! (`@vertex`/`@fragment`/`@compute`), module-scope `var` state, textures,
//! samplers, extensions, or `discard`, and cannot reference Scrim's internal
//! shader globals or pipeline helper functions.
//!
//! # Pass Scope
//!
//! `eval_surface` runs in the main and planar-reflection color passes. Directional/point
//! shadow maps and occluded-highlight depth silhouettes evaluate `alpha_cutoff` solely from
//! base `albedo[3] * base_color_texture.a` (set `cast_shadow = false` for procedural
//! dissolve effects or author shadow holes in `base_color_texture`).

use crate::ir::render_err;
use scrim_core::Error;
use serde::{Deserialize, Serialize};
use std::sync::Arc;

/// Maximum number of distinct [`SurfaceShaderData`] entries registered in [`crate::Frame::surface_shaders`].
pub const MAX_SURFACE_SHADERS: usize = 16;

/// Maximum UTF-8 byte length of a single [`SurfaceShaderData`] WGSL snippet (`16 KiB`).
pub const MAX_SURFACE_SHADER_BYTES: usize = 16 * 1024;

/// Role of a snippet-relative diagnostic span extracted from a WGSL `SurfaceShader`
/// compilation or validation error.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SurfaceDiagnosticSpanRole {
    /// Actionable innermost expression, statement, or syntax error inside the user snippet.
    Primary,
    /// Additional snippet-relative expression or statement span in the same diagnostic.
    Secondary,
    /// Broad enclosing function declaration span (such as `eval_surface` or a user helper
    /// function) reported by Naga validation.
    EnclosingFunction,
}

/// 1-based snippet-relative diagnostic span emitted alongside `SurfaceShader` `E-RENDER` errors.
///
/// Columns (`col`, `end`) are measured in **1-based Unicode scalar (`char`) positions** within
/// `line` (matching Naga/`codespan-reporting` locus columns without tab expansion).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SurfaceDiagnosticSpan {
    /// Whether this span pinpoints an actionable expression/statement or the enclosing function.
    pub role: SurfaceDiagnosticSpanRole,
    /// 1-based line number within the user's `SurfaceShaderData` snippet.
    pub line: u32,
    /// 1-based Unicode scalar (`char`) start column within `line`.
    pub col: u32,
    /// Optional 1-based exclusive Unicode scalar (`char`) end column within `line` when an
    /// underline range is available.
    pub end: Option<u32>,
}

/// Extracts structured [`SurfaceDiagnosticSpan`] entries from an `E-RENDER` surface shader
/// compilation error message (`spans: [...]` lines).
///
/// Spans are returned in deterministic diagnostic emission order; within each diagnostic,
/// actionable `Primary`/`Secondary` spans precede retained `EnclosingFunction` spans.
/// Returns an empty `Vec` if the message contains no snippet-relative spans (for example,
/// a hook-contract signature mismatch).
#[must_use]
pub fn parse_surface_diagnostic_spans(error_message: &str) -> Vec<SurfaceDiagnosticSpan> {
    let mut out = Vec::new();
    for line in error_message.lines() {
        if let Some(json_part) = line.trim().strip_prefix("spans:")
            && let Ok(spans) = serde_json::from_str::<Vec<SurfaceDiagnosticSpan>>(json_part.trim())
        {
            out.extend(spans);
        }
    }
    out
}

#[cfg(any(feature = "gpu", test))]
pub(crate) const HOOK_DECL_MARKER: &str = "// __SCRIM_SURFACE_HOOK_DECL__";
#[cfg(any(feature = "gpu", test))]
pub(crate) const HOOK_CALL_MARKER: &str = "// __SCRIM_SURFACE_HOOK_CALL__";
#[cfg(any(feature = "gpu", test))]
pub(crate) const EARLY_DISCARD_BEGIN_MARKER: &str = "// __SCRIM_SURFACE_EARLY_DISCARD_BEGIN__";
#[cfg(any(feature = "gpu", test))]
pub(crate) const EARLY_DISCARD_END_MARKER: &str = "// __SCRIM_SURFACE_EARLY_DISCARD_END__";

#[cfg(any(feature = "gpu", test))]
const BASE_SHADER_WGSL: &str = include_str!("shader.wgsl");

#[cfg(any(feature = "gpu", test))]
const SURFACE_ABI_DECL_WGSL: &str = r#"struct SurfaceInput {
    world_pos: vec3<f32>,
    local_pos: vec3<f32>,
    world_normal: vec3<f32>,
    view_dir: vec3<f32>,
    uv: vec2<f32>,
    elapsed_s: f32,
    base_albedo: vec3<f32>,
    base_roughness: f32,
    base_metallic: f32,
    base_emissive: vec3<f32>,
    base_alpha: f32,
    params: array<vec4<f32>, 4>,
}

struct SurfaceOutput {
    albedo: vec3<f32>,
    roughness: f32,
    metallic: f32,
    emissive: vec3<f32>,
    normal_offset: vec3<f32>,
    alpha: f32,
}

fn surface_output_from_input(in: SurfaceInput) -> SurfaceOutput {
    return SurfaceOutput(
        in.base_albedo,
        in.base_roughness,
        in.base_metallic,
        in.base_emissive,
        vec3<f32>(0.0),
        in.base_alpha,
    );
}
// __SCRIM_USER_SNIPPET_BEGIN__
"#;

#[cfg(any(feature = "gpu", test))]
const SURFACE_HOOK_CALL_WGSL: &str = r#"    {
        let scrim_hook_in = SurfaceInput(
            in.world_pos,
            in.local_pos,
            n,
            v,
            tex_uv,
            frame.time_params.x,
            albedo,
            roughness,
            metallic,
            emissive,
            alpha,
            inst.surface_params,
        );
        let scrim_hook_out = eval_surface(scrim_hook_in);
        let scrim_hook_alb = scrim_hook_out.albedo;
        albedo = clamp(
            vec3<f32>(
                select(albedo.x, scrim_hook_alb.x, (bitcast<u32>(scrim_hook_alb.x) & 0x7F800000u) != 0x7F800000u),
                select(albedo.y, scrim_hook_alb.y, (bitcast<u32>(scrim_hook_alb.y) & 0x7F800000u) != 0x7F800000u),
                select(albedo.z, scrim_hook_alb.z, (bitcast<u32>(scrim_hook_alb.z) & 0x7F800000u) != 0x7F800000u),
            ),
            vec3<f32>(0.0),
            vec3<f32>(1.0),
        );
        let scrim_hook_r = scrim_hook_out.roughness;
        roughness = clamp(
            select(roughness, scrim_hook_r, (bitcast<u32>(scrim_hook_r) & 0x7F800000u) != 0x7F800000u),
            0.04,
            1.0,
        );
        let scrim_hook_m = scrim_hook_out.metallic;
        metallic = clamp(
            select(metallic, scrim_hook_m, (bitcast<u32>(scrim_hook_m) & 0x7F800000u) != 0x7F800000u),
            0.0,
            1.0,
        );
        let scrim_hook_em = scrim_hook_out.emissive;
        emissive = sanitize_hdr(vec3<f32>(
            select(emissive.x, scrim_hook_em.x, (bitcast<u32>(scrim_hook_em.x) & 0x7F800000u) != 0x7F800000u),
            select(emissive.y, scrim_hook_em.y, (bitcast<u32>(scrim_hook_em.y) & 0x7F800000u) != 0x7F800000u),
            select(emissive.z, scrim_hook_em.z, (bitcast<u32>(scrim_hook_em.z) & 0x7F800000u) != 0x7F800000u),
        ));
        let scrim_hook_no = scrim_hook_out.normal_offset;
        let scrim_hook_no_fin = vec3<f32>(
            select(0.0, scrim_hook_no.x, (bitcast<u32>(scrim_hook_no.x) & 0x7F800000u) != 0x7F800000u),
            select(0.0, scrim_hook_no.y, (bitcast<u32>(scrim_hook_no.y) & 0x7F800000u) != 0x7F800000u),
            select(0.0, scrim_hook_no.z, (bitcast<u32>(scrim_hook_no.z) & 0x7F800000u) != 0x7F800000u),
        );
        let scrim_hook_no_clamped = clamp(scrim_hook_no_fin, vec3<f32>(-4.0), vec3<f32>(4.0));
        let scrim_hook_n_cand = n + scrim_hook_no_clamped;
        let scrim_hook_n_len = length(scrim_hook_n_cand);
        n = select(n, scrim_hook_n_cand / max(scrim_hook_n_len, 1e-6), scrim_hook_n_len > 1e-6);
        let scrim_hook_a = scrim_hook_out.alpha;
        alpha = clamp(
            select(alpha, scrim_hook_a, (bitcast<u32>(scrim_hook_a) & 0x7F800000u) != 0x7F800000u),
            0.0,
            1.0,
        );
        if abs(frame.refl_params.z) > 0.5 {
            let scrim_hook_signed_dist = (in.world_pos.y - frame.refl_params.x) * frame.refl_params.z;
            if scrim_hook_signed_dist + frame.refl_params.y < 0.0 {
                discard;
            }
        }
        if inst.pbr_ext.y >= 0.0 && alpha < inst.pbr_ext.y {
            discard;
        }
        // Solid opaque draws (not translucent, not alpha-cutout) always write alpha = 1.0
        // so returning a lower `alpha` cannot punch accidental holes in transparent-background PNGs.
        if inst.billboard.w < 0.5 && inst.pbr_ext.y < 0.0 {
            alpha = 1.0;
        }
    }"#;

/// Spliced WGSL source plus the 1-based line range of the user's snippet for
/// remapping Naga compilation diagnostics back to snippet-relative lines.
#[cfg(any(feature = "gpu", test))]
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct SplicedSurfaceWgsl {
    pub(crate) wgsl: String,
    pub(crate) snippet_start_line: u32,
    pub(crate) snippet_line_count: u32,
}

/// Immutable, validated opt-in WGSL surface shader snippet implementing
/// `fn eval_surface(in: SurfaceInput) -> SurfaceOutput`.
///
/// Cloning shares storage (`Arc<str>`). Construction normalizes line endings (`\r\n`/`\r` -> `\n`),
/// enforces [`MAX_SURFACE_SHADER_BYTES`], runs a deterministic comment-aware preflight check
/// rejecting forbidden declarations and internal symbol references, and computes a canonical
/// 128-bit dual-prime FNV-1a content hash.
///
/// `eval_surface` executes in main and planar-reflection color passes; shadow-map and
/// occluded-highlight cutouts follow base `albedo[3] * base_color_texture.a`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SurfaceShaderData {
    source: Arc<str>,
    content_hash: [u64; 2],
}

impl SurfaceShaderData {
    /// Validates, LF-normalizes, and stores a bounded WGSL `eval_surface` snippet.
    pub fn new(source: impl AsRef<str>) -> Result<Self, Error> {
        let raw = source.as_ref();
        if raw.len() > MAX_SURFACE_SHADER_BYTES {
            return Err(render_err(format!(
                "surface shader source ({} bytes) exceeds MAX_SURFACE_SHADER_BYTES ({MAX_SURFACE_SHADER_BYTES})",
                raw.len()
            )));
        }
        if let Some(bad) = raw.chars().find(|&c| {
            (c.is_control() && !matches!(c, '\n' | '\r' | '\t'))
                || matches!(
                    c,
                    '\u{000B}' | '\u{000C}' | '\u{0085}' | '\u{2028}' | '\u{2029}'
                )
        }) {
            return Err(render_err(format!(
                "surface shader source contains disallowed control or line-break character U+{:04X}",
                u32::from(bad)
            )));
        }
        let normalized = normalize_line_endings(raw);
        if normalized.len() > MAX_SURFACE_SHADER_BYTES {
            return Err(render_err(format!(
                "surface shader source ({} bytes) exceeds MAX_SURFACE_SHADER_BYTES ({MAX_SURFACE_SHADER_BYTES})",
                normalized.len()
            )));
        }
        if normalized.trim().is_empty() {
            return Err(render_err("surface shader source must not be empty"));
        }
        preflight_validate_wgsl(&normalized)?;
        let content_hash = hash_surface_source(&normalized);
        Ok(Self {
            source: Arc::from(normalized),
            content_hash,
        })
    }

    /// LF-normalized WGSL snippet source.
    #[inline]
    pub fn source(&self) -> &str {
        &self.source
    }

    /// Byte length of the LF-normalized WGSL source.
    #[inline]
    pub fn byte_size(&self) -> usize {
        self.source.len()
    }

    /// Canonical 128-bit dual-lane FNV-1a hash of the normalized WGSL source.
    #[inline]
    pub fn content_hash(&self) -> [u64; 2] {
        self.content_hash
    }
}

impl Serialize for SurfaceShaderData {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeStruct;
        let mut fields = s.serialize_struct("SurfaceShaderData", 1)?;
        fields.serialize_field("source", self.source())?;
        fields.end()
    }
}

impl<'de> Deserialize<'de> for SurfaceShaderData {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(rename = "SurfaceShaderData", deny_unknown_fields)]
        struct Raw {
            #[serde(deserialize_with = "bounded_shader_source")]
            source: String,
        }
        let raw = Raw::deserialize(d)?;
        Self::new(raw.source).map_err(serde::de::Error::custom)
    }
}

fn bounded_shader_source<'de, D: serde::Deserializer<'de>>(d: D) -> Result<String, D::Error> {
    struct BoundedStr;
    impl<'de> serde::de::Visitor<'de> for BoundedStr {
        type Value = String;
        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(
                f,
                "a WGSL source string of at most {MAX_SURFACE_SHADER_BYTES} bytes"
            )
        }
        fn visit_str<E: serde::de::Error>(self, v: &str) -> Result<Self::Value, E> {
            if v.len() > MAX_SURFACE_SHADER_BYTES {
                return Err(E::custom(format!(
                    "surface shader source ({} bytes) exceeds MAX_SURFACE_SHADER_BYTES ({MAX_SURFACE_SHADER_BYTES})",
                    v.len()
                )));
            }
            Ok(v.to_owned())
        }
        fn visit_string<E: serde::de::Error>(self, v: String) -> Result<Self::Value, E> {
            if v.len() > MAX_SURFACE_SHADER_BYTES {
                return Err(E::custom(format!(
                    "surface shader source ({} bytes) exceeds MAX_SURFACE_SHADER_BYTES ({MAX_SURFACE_SHADER_BYTES})",
                    v.len()
                )));
            }
            Ok(v)
        }
    }
    d.deserialize_string(BoundedStr)
}

/// Validates and splices `user_source` (already LF-normalized) into Scrim's base PBR WGSL template.
#[cfg(any(feature = "gpu", test))]
pub(crate) fn splice_surface_shader_wgsl(user_source: &str) -> Result<SplicedSurfaceWgsl, Error> {
    let decl_pos = BASE_SHADER_WGSL.find(HOOK_DECL_MARKER).ok_or_else(|| {
        render_err("internal error: missing surface shader decl marker in shader.wgsl")
    })?;
    let early_begin = BASE_SHADER_WGSL
        .find(EARLY_DISCARD_BEGIN_MARKER)
        .ok_or_else(|| {
            render_err("internal error: missing early-discard begin marker in shader.wgsl")
        })?;
    let early_end_marker_pos =
        BASE_SHADER_WGSL
            .find(EARLY_DISCARD_END_MARKER)
            .ok_or_else(|| {
                render_err("internal error: missing early-discard end marker in shader.wgsl")
            })?;
    let early_end = early_end_marker_pos + EARLY_DISCARD_END_MARKER.len();
    let call_pos = BASE_SHADER_WGSL.find(HOOK_CALL_MARKER).ok_or_else(|| {
        render_err("internal error: missing surface shader call marker in shader.wgsl")
    })?;

    if !(decl_pos < early_begin && early_begin < early_end && early_end < call_pos) {
        return Err(render_err(
            "internal error: surface shader markers out of order in shader.wgsl",
        ));
    }

    let mut out = String::with_capacity(
        BASE_SHADER_WGSL.len()
            + SURFACE_ABI_DECL_WGSL.len()
            + user_source.len()
            + SURFACE_HOOK_CALL_WGSL.len()
            + 64,
    );
    out.push_str(&BASE_SHADER_WGSL[..decl_pos]);
    out.push_str(SURFACE_ABI_DECL_WGSL);
    let snippet_start_line = (out.bytes().filter(|&b| b == b'\n').count() as u32) + 1;
    let snippet_line_count = user_source.split('\n').count() as u32;
    out.push_str(user_source);
    out.push_str("\n// __SCRIM_USER_SNIPPET_END__");
    out.push_str(&BASE_SHADER_WGSL[decl_pos + HOOK_DECL_MARKER.len()..early_begin]);
    out.push_str("    var alpha = inst.albedo.w * base_texel.a;");
    out.push_str(&BASE_SHADER_WGSL[early_end..call_pos]);
    out.push_str(SURFACE_HOOK_CALL_WGSL);
    out.push_str(&BASE_SHADER_WGSL[call_pos + HOOK_CALL_MARKER.len()..]);

    Ok(SplicedSurfaceWgsl {
        wgsl: out,
        snippet_start_line,
        snippet_line_count,
    })
}

/// Remaps a 1-based line number from a spliced WGSL module back to the user snippet's
/// 1-based line number, or returns `None` if the line lies outside the spliced snippet.
#[cfg(any(feature = "gpu", test))]
pub(crate) fn remap_spliced_line(
    spliced_line: u32,
    snippet_start_line: u32,
    snippet_line_count: u32,
) -> Option<u32> {
    let end_exclusive = snippet_start_line.saturating_add(snippet_line_count);
    if spliced_line >= snippet_start_line && spliced_line < end_exclusive {
        Some(spliced_line - snippet_start_line + 1)
    } else {
        None
    }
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
            // Safe because '\r' is single-byte ASCII; copy contiguous non-'\r' slices in UTF-8 chunks.
            let start = i;
            while i < bytes.len() && bytes[i] != b'\r' {
                i += 1;
            }
            out.push_str(&src[start..i]);
        }
    }
    out
}

fn hash_surface_source(src: &str) -> [u64; 2] {
    const OFFSET_A: u64 = 0xcbf2_9ce4_8422_2325;
    const OFFSET_B: u64 = 0x6a09_e667_f3bc_c909;
    const PRIME_A: u64 = 0x0000_0100_0000_01b3;
    const PRIME_B: u64 = 0x517c_c1b7_2722_0a95;

    let mut a = OFFSET_A;
    let mut b = OFFSET_B;
    for byte in (src.len() as u64).to_le_bytes() {
        a ^= u64::from(byte);
        a = a.wrapping_mul(PRIME_A);
        b ^= u64::from(byte);
        b = b.wrapping_mul(PRIME_B);
    }
    for &byte in src.as_bytes() {
        a ^= u64::from(byte);
        a = a.wrapping_mul(PRIME_A);
        b ^= u64::from(byte);
        b = b.wrapping_mul(PRIME_B);
    }
    [a, b]
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum TokenKind {
    Ident(String),
    At,
    LBrace,
    RBrace,
    LParen,
    RParen,
    LBracket,
    RBracket,
    LAngle,
    RAngle,
    Dot,
    Other,
}

#[derive(Clone, Debug)]
struct Token {
    kind: TokenKind,
    line: u32,
}

/// Comment-aware WGSL tokenizer (supports `//` line comments and nested `/* /* */ */` block
/// comments per the WGSL specification).
fn tokenize_wgsl(src: &str) -> Result<Vec<Token>, Error> {
    let mut tokens = Vec::new();
    let chars: Vec<char> = src.chars().collect();
    let n = chars.len();
    let mut i = 0usize;
    let mut line = 1u32;
    let mut block_comment_depth = 0usize;
    let mut block_comment_start_line = 1u32;

    while i < n {
        let ch = chars[i];
        if block_comment_depth > 0 {
            if ch == '/' && i + 1 < n && chars[i + 1] == '*' {
                block_comment_depth += 1;
                i += 2;
                continue;
            }
            if ch == '*' && i + 1 < n && chars[i + 1] == '/' {
                block_comment_depth -= 1;
                i += 2;
                continue;
            }
            if ch == '\n' {
                line = line.saturating_add(1);
            }
            i += 1;
            continue;
        }

        if ch == '/' && i + 1 < n && chars[i + 1] == '/' {
            i += 2;
            while i < n && chars[i] != '\n' {
                i += 1;
            }
            continue;
        }
        if ch == '/' && i + 1 < n && chars[i + 1] == '*' {
            block_comment_depth = 1;
            block_comment_start_line = line;
            i += 2;
            continue;
        }
        if ch == '\n' {
            line = line.saturating_add(1);
            i += 1;
            continue;
        }
        if ch.is_whitespace() {
            i += 1;
            continue;
        }

        if ch.is_ascii_alphabetic() || ch == '_' || (!ch.is_ascii() && ch.is_alphabetic()) {
            let start = i;
            i += 1;
            while i < n
                && (chars[i].is_ascii_alphanumeric()
                    || chars[i] == '_'
                    || (!chars[i].is_ascii() && chars[i].is_alphanumeric()))
            {
                i += 1;
            }
            let ident: String = chars[start..i].iter().collect();
            tokens.push(Token {
                kind: TokenKind::Ident(ident),
                line,
            });
            continue;
        }

        let kind = match ch {
            '@' => TokenKind::At,
            '{' => TokenKind::LBrace,
            '}' => TokenKind::RBrace,
            '(' => TokenKind::LParen,
            ')' => TokenKind::RParen,
            '[' => TokenKind::LBracket,
            ']' => TokenKind::RBracket,
            '<' => TokenKind::LAngle,
            '>' => TokenKind::RAngle,
            '.' => TokenKind::Dot,
            _ => TokenKind::Other,
        };
        tokens.push(Token { kind, line });
        i += 1;
    }

    if block_comment_depth > 0 {
        return Err(render_err(format!(
            "surface shader line {block_comment_start_line}: unclosed block comment '/*'"
        )));
    }
    Ok(tokens)
}

const FORBIDDEN_KEYWORDS: &[&str] = &[
    "enable",
    "requires",
    "diagnostic",
    "override",
    "alias",
    "const_assert",
    "ptr",
    "atomic",
    "discard",
    "sampler",
    "sampler_comparison",
    "workgroupBarrier",
    "storageBarrier",
    "textureBarrier",
    "workgroupUniformLoad",
];

const FORBIDDEN_ADDRESS_SPACES: &[&str] = &[
    "storage",
    "uniform",
    "workgroup",
    "private",
    "push_constant",
    "immediate",
];

/// Scrim internal module-scope bindings, types, constants, and functions in `shader.wgsl`.
/// Snippets may neither reference these directly nor redeclare them.
const RESERVED_SCRIM_SYMBOLS: &[&str] = &[
    // Bindings / globals
    "frame",
    "instances",
    "shadow_map",
    "shadow_sampler",
    "sss_lut_tex",
    "point_shadow_atlas",
    "point_shadows",
    "planar_reflection_tex",
    "ltc_lut_tex",
    "area_lights",
    "base_color_tex",
    "material_sampler",
    "normal_tex",
    "metallic_roughness_tex",
    "emissive_tex",
    "micro_detail_tex",
    "lightmap_tex",
    "lightmap_sampler",
    "skin_mats",
    // Internal structs & constants
    "SCRIM_PI",
    "PointLightGpu",
    "FrameUniforms",
    "InstanceGpu",
    "PointShadowLight",
    "PointShadowUniforms",
    "AreaLightGpu",
    "AreaLightUniforms",
    "VertexIn",
    "SkinIn",
    "LightmapUvIn",
    "BillboardBasis",
    "SkyOut",
    "MainOut",
    "LtcClippedPentagon",
    "LtcClipAccum",
    // Entry points & internal helpers
    "vs_shadow",
    "vs_sky",
    "fs_sky",
    "vs_main",
    "vs_main_skin",
    "fs_main",
    "fs_selected_depth",
    "safe_normalize_xz",
    "eval_upright_billboard",
    "sanitize_hdr",
    "tonemap_aces",
    "linear_to_srgb_channel",
    "encode_target",
    "eval_sky_radiance",
    "safe_normalize_normal",
    "distribution_ggx",
    "geometry_schlick_ggx",
    "geometry_smith",
    "fresnel_schlick",
    "env_brdf_approx",
    "sample_sss_delta",
    "motion_fold_slope",
    "eval_brdf",
    "eval_light_with_sss",
    "perturb_normal",
    "sample_shadow_pcf",
    "sample_point_shadow_pcf",
    "sample_planar_reflection_mip",
    "sample_planar_reflection",
    "duff_tangent_x",
    "ltc_safe_unit",
    "sample_ltc_band",
    "ltc_integrate_edge_z",
    "ltc_clip_horizon_edge",
    "clip_quad_horizon_unrolled",
    "eval_ltc_pentagon_unclipped",
    "ltc_accum_push",
    "ltc_accum_clip_edge",
    "eval_ltc_pentagon_clipped",
    "eval_ltc_area_light",
];

fn is_forbidden_texture_builtin(ident: &str) -> bool {
    ident.starts_with("texture_")
        || matches!(
            ident,
            "textureSample"
                | "textureSampleBias"
                | "textureSampleCompare"
                | "textureSampleCompareLevel"
                | "textureSampleGrad"
                | "textureSampleLevel"
                | "textureSampleBaseClampToEdge"
                | "textureLoad"
                | "textureStore"
                | "textureDimensions"
                | "textureGather"
                | "textureGatherCompare"
                | "textureNumLayers"
                | "textureNumLevels"
                | "textureNumSamples"
        )
}

fn is_forbidden_subgroup_builtin(ident: &str) -> bool {
    ident.starts_with("subgroup")
        || ident.starts_with("quadBroadcast")
        || ident.starts_with("quadSwap")
}

/// Deterministic comment-aware preflight check enforcing Scrim's pure `SurfaceShader` boundary.
pub(crate) fn preflight_validate_wgsl(normalized_src: &str) -> Result<(), Error> {
    let tokens = tokenize_wgsl(normalized_src)?;
    if tokens.is_empty() {
        return Err(render_err(
            "surface shader contains no WGSL declarations (must define 'fn eval_surface(in: SurfaceInput) -> SurfaceOutput')",
        ));
    }

    let mut delim_stack: Vec<(char, u32)> = Vec::new();
    let mut brace_depth = 0usize;
    let mut eval_surface_count = 0usize;

    let mut i = 0usize;
    while i < tokens.len() {
        let tok = &tokens[i];
        let prev_is_dot = i > 0 && tokens[i - 1].kind == TokenKind::Dot;
        let line = tok.line;

        match &tok.kind {
            TokenKind::At => {
                let next_name = tokens.get(i + 1).and_then(|t| match &t.kind {
                    TokenKind::Ident(s) => Some(s.as_str()),
                    _ => None,
                });
                let detail = next_name.map_or_else(
                    || "WGSL '@' attributes".to_string(),
                    |n| format!("attribute '@{n}'"),
                );
                return Err(render_err(format!(
                    "surface shader line {line}: {detail} is forbidden in SurfaceShader (no bindings, entry points, or pipeline attributes)"
                )));
            }
            TokenKind::LBrace => {
                delim_stack.push(('{', line));
                brace_depth += 1;
            }
            TokenKind::RBrace => match delim_stack.pop() {
                Some(('{', _)) => {
                    brace_depth -= 1;
                }
                Some((open, open_line)) => {
                    return Err(render_err(format!(
                        "surface shader line {line}: mismatched '}}' closing '{open}' opened on line {open_line}"
                    )));
                }
                None => {
                    return Err(render_err(format!(
                        "surface shader line {line}: unmatched closing '}}'"
                    )));
                }
            },
            TokenKind::LParen => delim_stack.push(('(', line)),
            TokenKind::RParen => match delim_stack.pop() {
                Some(('(', _)) => {}
                Some((open, open_line)) => {
                    return Err(render_err(format!(
                        "surface shader line {line}: mismatched ')' closing '{open}' opened on line {open_line}"
                    )));
                }
                None => {
                    return Err(render_err(format!(
                        "surface shader line {line}: unmatched closing ')'"
                    )));
                }
            },
            TokenKind::LBracket => delim_stack.push(('[', line)),
            TokenKind::RBracket => match delim_stack.pop() {
                Some(('[', _)) => {}
                Some((open, open_line)) => {
                    return Err(render_err(format!(
                        "surface shader line {line}: mismatched ']' closing '{open}' opened on line {open_line}"
                    )));
                }
                None => {
                    return Err(render_err(format!(
                        "surface shader line {line}: unmatched closing ']'"
                    )));
                }
            },
            TokenKind::Ident(ident) => {
                if ident.starts_with("scrim_hook_") || ident.starts_with("__") {
                    return Err(render_err(format!(
                        "surface shader line {line}: identifier '{ident}' uses reserved prefix"
                    )));
                }
                if !prev_is_dot && FORBIDDEN_KEYWORDS.contains(&ident.as_str()) {
                    let hint = if ident == "discard" {
                        " (return low `out.alpha` with `Material::alpha_cutoff` instead)"
                    } else {
                        ""
                    };
                    return Err(render_err(format!(
                        "surface shader line {line}: '{ident}' is forbidden in SurfaceShader{hint}"
                    )));
                }
                if !prev_is_dot && is_forbidden_texture_builtin(ident) {
                    return Err(render_err(format!(
                        "surface shader line {line}: texture access '{ident}' is forbidden in SurfaceShader (use Material texture channels passed via SurfaceInput)"
                    )));
                }
                if !prev_is_dot && is_forbidden_subgroup_builtin(ident) {
                    return Err(render_err(format!(
                        "surface shader line {line}: subgroup operation '{ident}' is forbidden in SurfaceShader"
                    )));
                }
                if !prev_is_dot && ident.starts_with("atomic") {
                    return Err(render_err(format!(
                        "surface shader line {line}: atomic operation '{ident}' is forbidden in SurfaceShader"
                    )));
                }
                if !prev_is_dot && RESERVED_SCRIM_SYMBOLS.contains(&ident.as_str()) {
                    return Err(render_err(format!(
                        "surface shader line {line}: reference to or shadowing of internal Scrim symbol '{ident}' is forbidden in SurfaceShader"
                    )));
                }
                if ident == "var" && !prev_is_dot {
                    if brace_depth == 0 {
                        return Err(render_err(format!(
                            "surface shader line {line}: module-scope 'var' is forbidden in SurfaceShader (pass parameters via Material::surface_params)"
                        )));
                    }
                    // Inside a function, reject `var<storage>`, `var<uniform>`, `var<workgroup>`,
                    // `var<private>`, `var<push_constant>`, `var<immediate>` (only plain `var` or `var<function>` allowed).
                    if matches!(tokens.get(i + 1).map(|t| &t.kind), Some(TokenKind::LAngle)) {
                        match tokens.get(i + 2).map(|t| &t.kind) {
                            Some(TokenKind::Ident(space)) if space == "function" => {}
                            Some(TokenKind::Ident(space)) => {
                                return Err(render_err(format!(
                                    "surface shader line {line}: 'var<{space}>' is forbidden in SurfaceShader (only function-local 'var' is allowed)"
                                )));
                            }
                            _ => {
                                return Err(render_err(format!(
                                    "surface shader line {line}: parameterized 'var<...>' is forbidden in SurfaceShader (only function-local 'var' is allowed)"
                                )));
                            }
                        }
                    }
                }
                if !prev_is_dot && FORBIDDEN_ADDRESS_SPACES.contains(&ident.as_str()) {
                    return Err(render_err(format!(
                        "surface shader line {line}: address space '{ident}' is forbidden in SurfaceShader"
                    )));
                }

                // Prevent redeclaring the fixed ABI structs or helper constructor.
                if brace_depth == 0 && !prev_is_dot {
                    if ident == "struct"
                        && let Some(TokenKind::Ident(name)) = tokens.get(i + 1).map(|t| &t.kind)
                        && matches!(name.as_str(), "SurfaceInput" | "SurfaceOutput")
                    {
                        return Err(render_err(format!(
                            "surface shader line {line}: cannot redeclare built-in struct '{name}'"
                        )));
                    }
                    if ident == "fn"
                        && let Some(TokenKind::Ident(name)) = tokens.get(i + 1).map(|t| &t.kind)
                    {
                        if name == "surface_output_from_input" {
                            return Err(render_err(format!(
                                "surface shader line {line}: cannot redeclare built-in helper 'surface_output_from_input'"
                            )));
                        }
                        if name == "eval_surface"
                            && matches!(tokens.get(i + 2).map(|t| &t.kind), Some(TokenKind::LParen))
                        {
                            eval_surface_count += 1;
                        }
                    }
                }
            }
            TokenKind::LAngle | TokenKind::RAngle | TokenKind::Dot | TokenKind::Other => {}
        }
        i += 1;
    }

    if let Some((open, open_line)) = delim_stack.pop() {
        return Err(render_err(format!(
            "surface shader line {open_line}: unclosed delimiter '{open}'"
        )));
    }
    if eval_surface_count == 0 {
        return Err(render_err(
            "surface shader must define top-level 'fn eval_surface(in: SurfaceInput) -> SurfaceOutput'",
        ));
    }
    if eval_surface_count > 1 {
        return Err(render_err(
            "surface shader defines 'fn eval_surface' more than once",
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const VALID_MINIMAL: &str = r#"
fn eval_surface(in: SurfaceInput) -> SurfaceOutput {
    var out = surface_output_from_input(in);
    let stripe = step(0.5, fract(in.uv.x * in.params[0].x + in.elapsed_s));
    out.albedo = mix(in.base_albedo, vec3<f32>(0.9, 0.2, 0.1), stripe);
    return out;
}
"#;

    #[test]
    fn valid_minimal_snippet_and_crlf_hash_equivalence() {
        let lf = SurfaceShaderData::new(VALID_MINIMAL).unwrap();
        let crlf_src = VALID_MINIMAL.replace('\n', "\r\n");
        let crlf = SurfaceShaderData::new(&crlf_src).unwrap();
        assert_eq!(lf.source(), crlf.source());
        assert_eq!(lf.content_hash(), crlf.content_hash());
        assert_eq!(lf, crlf);
    }

    #[test]
    fn valid_snippet_with_helpers_const_pi_and_nested_comments() {
        let src = r#"
/* outer /* nested @group(0) @binding(0) var<storage> */ still comment */
// @vertex fn vs_main() {}
const PI: f32 = 3.14159265;

struct LocalBand {
    weight: f32,
}

fn band_mask(x: f32, freq: f32) -> f32 {
    var<function> acc: f32 = sin(x * freq * PI);
    return clamp(acc * 0.5 + 0.5, 0.0, 1.0);
}

fn eval_surface(in: SurfaceInput) -> SurfaceOutput {
    var out = surface_output_from_input(in);
    let b = LocalBand(band_mask(in.local_pos.x, in.params[0].x));
    out.albedo = in.base_albedo * b.weight;
    return out;
}
"#;
        let data = SurfaceShaderData::new(src).unwrap();
        let spliced = splice_surface_shader_wgsl(data.source()).unwrap();
        assert!(spliced.wgsl.contains("struct SurfaceInput"));
        assert!(spliced.wgsl.contains("eval_surface(scrim_hook_in)"));
        assert_eq!(
            remap_spliced_line(
                spliced.snippet_start_line,
                spliced.snippet_start_line,
                spliced.snippet_line_count
            ),
            Some(1)
        );
        assert_eq!(
            remap_spliced_line(
                spliced.snippet_start_line + 2,
                spliced.snippet_start_line,
                spliced.snippet_line_count
            ),
            Some(3)
        );
        assert_eq!(
            remap_spliced_line(
                spliced.snippet_start_line - 1,
                spliced.snippet_start_line,
                spliced.snippet_line_count
            ),
            None
        );
        assert_eq!(
            remap_spliced_line(
                spliced.snippet_start_line + spliced.snippet_line_count,
                spliced.snippet_start_line,
                spliced.snippet_line_count
            ),
            None
        );
    }

    #[test]
    fn preflight_rejects_forbidden_tokens_and_breakouts() {
        let cases = [
            (
                "@group(0) @binding(9) var<uniform> bad: vec4<f32>; fn eval_surface(in: SurfaceInput) -> SurfaceOutput { return surface_output_from_input(in); }",
                "@group",
            ),
            (
                "@fragment fn evil() {} fn eval_surface(in: SurfaceInput) -> SurfaceOutput { return surface_output_from_input(in); }",
                "@fragment",
            ),
            (
                "@vertex fn evil() {} fn eval_surface(in: SurfaceInput) -> SurfaceOutput { return surface_output_from_input(in); }",
                "@vertex",
            ),
            (
                "@compute fn evil() {} fn eval_surface(in: SurfaceInput) -> SurfaceOutput { return surface_output_from_input(in); }",
                "@compute",
            ),
            (
                "var<private> leak: f32 = 1.0; fn eval_surface(in: SurfaceInput) -> SurfaceOutput { return surface_output_from_input(in); }",
                "module-scope 'var'",
            ),
            (
                "fn eval_surface(in: SurfaceInput) -> SurfaceOutput { var/*comment*/<storage> x: f32; return surface_output_from_input(in); }",
                "var<storage>",
            ),
            (
                "fn eval_surface(in: SurfaceInput) -> SurfaceOutput { var<uniform> x: f32; return surface_output_from_input(in); }",
                "var<uniform>",
            ),
            (
                "fn eval_surface(in: SurfaceInput) -> SurfaceOutput { let p = frame.camera_pos; return surface_output_from_input(in); }",
                "internal Scrim symbol 'frame'",
            ),
            (
                "fn eval_surface(in: SurfaceInput) -> SurfaceOutput { let t = textureSample(base_color_tex, material_sampler, in.uv); return surface_output_from_input(in); }",
                "textureSample",
            ),
            (
                "fn eval_surface(in: SurfaceInput) -> SurfaceOutput { discard; return surface_output_from_input(in); }",
                "discard",
            ),
            (
                "enable f16; fn eval_surface(in: SurfaceInput) -> SurfaceOutput { return surface_output_from_input(in); }",
                "enable",
            ),
            (
                "override k: f32 = 1.0; fn eval_surface(in: SurfaceInput) -> SurfaceOutput { return surface_output_from_input(in); }",
                "override",
            ),
            (
                "struct SurfaceInput { x: f32 } fn eval_surface(in: SurfaceInput) -> SurfaceOutput { return surface_output_from_input(in); }",
                "SurfaceInput",
            ),
            (
                "fn helper() -> f32 { return 1.0; }",
                "must define top-level 'fn eval_surface",
            ),
            (
                "fn eval_surface(in: SurfaceInput) -> SurfaceOutput { return surface_output_from_input(in); } }",
                "unmatched closing '}'",
            ),
            (
                "/* unclosed /* nested */ fn eval_surface(in: SurfaceInput) -> SurfaceOutput { return surface_output_from_input(in); }",
                "unclosed block comment",
            ),
            (
                "fn eval_surface(in: SurfaceInput) -> SurfaceOutput { let scrim_hook_x = 1.0; return surface_output_from_input(in); }",
                "reserved prefix",
            ),
            (
                "fn eval_surface(in: SurfaceInput) -> SurfaceOutput { let __bad = 1.0; return surface_output_from_input(in); }",
                "reserved prefix",
            ),
            (
                "// comment\u{2028}@group(0) @binding(0) var<uniform> x: f32;\nfn eval_surface(in: SurfaceInput) -> SurfaceOutput { return surface_output_from_input(in); }",
                "disallowed control or line-break",
            ),
            (
                "fn eval_surface(in: SurfaceInput) -> SurfaceOutput { let x = workgroupUniformLoad(0); return surface_output_from_input(in); }",
                "workgroupUniformLoad",
            ),
            (
                "fn eval_surface(in: SurfaceInput) -> SurfaceOutput { let x = atomicAdd(0, 1); return surface_output_from_input(in); }",
                "atomicAdd",
            ),
            (
                "const_assert false; fn eval_surface(in: SurfaceInput) -> SurfaceOutput { return surface_output_from_input(in); }",
                "const_assert",
            ),
        ];
        for (src, needle) in cases {
            let err =
                SurfaceShaderData::new(src).expect_err(&format!("expected rejection for: {src}"));
            assert!(
                err.message.contains(needle),
                "expected error containing {needle:?}, got {:?}",
                err.message
            );
        }
    }

    #[test]
    fn preflight_enforces_byte_cap_and_non_empty() {
        assert!(SurfaceShaderData::new("   \n\t ").is_err());
        let huge = format!(
            "fn eval_surface(in: SurfaceInput) -> SurfaceOutput {{\n//{}\nreturn surface_output_from_input(in);\n}}",
            "a".repeat(MAX_SURFACE_SHADER_BYTES)
        );
        let err = SurfaceShaderData::new(&huge).unwrap_err();
        assert!(err.message.contains("MAX_SURFACE_SHADER_BYTES"));
    }

    #[test]
    fn parse_surface_diagnostic_spans_round_trips_and_ignores_malformed_lines() {
        assert!(parse_surface_diagnostic_spans("plain error without spans").is_empty());
        let msg = concat!(
            "line 4, col 5: validation failed\n",
            "spans: not-json\n",
            "spans: [{\"role\": \"primary\", \"line\": 4, \"col\": 5, \"end\": 15}, {\"role\": \"enclosing_function\", \"line\": 1, \"col\": 1, \"end\": null}]\n",
        );
        assert_eq!(
            parse_surface_diagnostic_spans(msg),
            vec![
                SurfaceDiagnosticSpan {
                    role: SurfaceDiagnosticSpanRole::Primary,
                    line: 4,
                    col: 5,
                    end: Some(15),
                },
                SurfaceDiagnosticSpan {
                    role: SurfaceDiagnosticSpanRole::EnclosingFunction,
                    line: 1,
                    col: 1,
                    end: None,
                },
            ]
        );
    }
}
