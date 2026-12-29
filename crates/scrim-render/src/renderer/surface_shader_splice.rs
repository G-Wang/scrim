//! WGSL template splicing and diagnostic line remapping for opt-in
//! [`crate::surface_shader::SurfaceShaderData`] hooks (`eval_surface`).
//!
//! Kept under `renderer` (`feature = "gpu"`) so the CPU-only Render IR layer
//! (`surface_shader.rs`) never embeds `shader.wgsl`.

use crate::ir::render_err;
use scrim_core::Error;

const HOOK_DECL_MARKER: &str = "// __SCRIM_SURFACE_HOOK_DECL__";
const HOOK_CALL_MARKER: &str = "// __SCRIM_SURFACE_HOOK_CALL__";
const EARLY_DISCARD_BEGIN_MARKER: &str = "// __SCRIM_SURFACE_EARLY_DISCARD_BEGIN__";
const EARLY_DISCARD_END_MARKER: &str = "// __SCRIM_SURFACE_EARLY_DISCARD_END__";

const BASE_SHADER_WGSL: &str = include_str!("../shader.wgsl");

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
    field: vec4<f32>,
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
            sample_surface_field(in.world_pos),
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
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct SplicedSurfaceWgsl {
    pub(super) wgsl: String,
    pub(super) snippet_start_line: u32,
    pub(super) snippet_line_count: u32,
}

/// Validates and splices `user_source` (already LF-normalized) into Scrim's base PBR WGSL template.
pub(super) fn splice_surface_shader_wgsl(user_source: &str) -> Result<SplicedSurfaceWgsl, Error> {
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
pub(super) fn remap_spliced_line(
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::surface_shader::SurfaceShaderData;

    #[test]
    fn splice_inserts_abi_and_remaps_snippet_lines() {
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
}
