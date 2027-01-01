#![forbid(unsafe_code)]

use scrim_core::glam::Vec3;
use scrim_kit::surface_authoring::{
    SurfaceShaderFragment, build_surface_shader, build_surface_shader_from_fragments,
    compact_surface_fragments,
};
use scrim_render::{
    BackendPref, Camera, DirectionalLight, Frame, Instance, MAX_SURFACE_SHADER_BYTES, Material,
    Primitive, RenderConfig, RenderedImage, Renderer, SurfaceDiagnosticSpan,
    SurfaceDiagnosticSpanRole, SurfaceShaderData,
};

fn headless_renderer(width: u32, height: u32) -> Renderer {
    Renderer::new(RenderConfig {
        width,
        height,
        shadow_size: 256,
        backend: if cfg!(target_os = "macos") {
            BackendPref::Auto
        } else {
            BackendPref::Software
        },
    })
    .expect("headless Lavapipe/Metal renderer should initialize")
}

fn single_quad_frame(shader_key: u64, shader: SurfaceShaderData, param0_x: f32) -> Frame {
    let mut frame = Frame {
        camera: Camera {
            eye: Vec3::new(0.0, 1.1, 3.0),
            target: Vec3::new(0.0, 0.5, 0.0),
            up: Vec3::Y,
            fov_y_deg: 45.0,
            near: 0.1,
            far: 50.0,
        },
        sun: DirectionalLight {
            direction: Vec3::new(0.0, -0.35, -0.94).normalize(),
            color: [1.0, 0.98, 0.95],
            intensity: 3.0,
            casts_shadow: false,
            shadow_bounds: None,
            shadow_bias: None,
            shadow_cascade: None,
            light_filter: None,
        },
        ..Frame::default()
    };
    frame.surface_shaders.insert(shader_key, shader);
    let mut mat = Material::matte(0.55, 0.58, 0.62, 0.5);
    mat.metallic = 0.05;
    mat.surface_shader = Some(shader_key);
    mat.surface_params = [[param0_x, 0.0, 0.0, 0.0], [0.0; 4], [0.0; 4], [0.0; 4]];
    frame.instances.push(Instance::new(
        1,
        "panel",
        Primitive::cube(1.1, 0.9, 0.1),
        Vec3::new(0.0, 0.5, 0.0),
        mat,
    ));
    frame
}

fn center_rgb(img: &RenderedImage) -> [u8; 3] {
    let x = img.width() / 2;
    let y = img.height() / 2;
    let idx = ((y * img.width() + x) * 4) as usize;
    let px = img.rgba();
    [px[idx], px[idx + 1], px[idx + 2]]
}

#[test]
fn issue_312_140_band_annotated_shader_fits_budget_and_renders_on_gpu() {
    // Exact 140-band annotated repro from Issue #312 (18,370 bytes raw > 16,384 cap).
    let mut wgsl = String::from(
        "fn eval_surface(in:SurfaceInput)->SurfaceOutput{\n    var out=surface_output_from_input(in);\n",
    );
    for i in 0..140 {
        wgsl.push_str(&format!(
            "    // band {i:03} starts here and continues up to the next threshold\n    if in.params[0].x > {i}.0 {{ out.roughness = {i}.0 / 160.0; }}\n"
        ));
    }
    wgsl.push_str("    return out;\n}\n");
    assert_eq!(wgsl.len(), 18_370);

    // Raw render-IR constructor limit remains completely unchanged.
    let raw_err = SurfaceShaderData::new(&wgsl).expect_err("raw 18,370 B must exceed 16 KiB cap");
    assert_eq!(raw_err.code, "E-RENDER");
    assert!(raw_err.message.contains("MAX_SURFACE_SHADER_BYTES"));

    // Compaction fits well under budget deterministically.
    let built_a = build_surface_shader("bands.wgsl", &wgsl).expect("compacted shader must build");
    let built_b = build_surface_shader("bands.wgsl", &wgsl).expect("second build must match");
    assert_eq!(built_a, built_b, "compaction must be deterministic");
    assert!(built_a.report.is_within_budget());
    assert_eq!(built_a.report.raw_bytes, 18_370);
    assert_eq!(built_a.report.normalized_bytes, 18_370);
    assert_eq!(built_a.report.max_bytes, MAX_SURFACE_SHADER_BYTES);
    assert!(
        built_a.report.compact_bytes < 8_000,
        "expected < 8 KiB compact output (smaller than naive plain 8,561 B), got {}",
        built_a.report.compact_bytes
    );
    assert_eq!(
        built_a.report.remaining_bytes,
        MAX_SURFACE_SHADER_BYTES - built_a.report.compact_bytes
    );
    assert_eq!(built_a.report.excess_bytes, 0);
    assert_eq!(built_a.report.fragments.len(), 1);
    assert_eq!(built_a.report.fragments[0].name, "bands.wgsl");
    assert_eq!(
        built_a.report.fragments[0].compact_bytes,
        built_a.report.compact_bytes
    );
    assert_eq!(built_a.report.inter_fragment_bytes, 0);
    assert_eq!(
        built_a.shader.byte_size(),
        built_a.report.compact_bytes,
        "compiled SurfaceShaderData byte_size must match report.compact_bytes"
    );

    // Live GPU compilation & rendering check at two roughness thresholds.
    let mut renderer = headless_renderer(64, 64);
    let img_smooth = renderer
        .render(&single_quad_frame(3121, built_a.shader.clone(), 5.5))
        .expect("compacted 140-band shader must compile and render on GPU (smooth)");
    let img_rough = renderer
        .render(&single_quad_frame(3121, built_a.shader, 135.5))
        .expect("compacted 140-band shader must compile and render on GPU (rough)");
    assert_ne!(
        center_rgb(&img_smooth),
        center_rgb(&img_rough),
        "different threshold bands must produce distinct roughness shading on GPU"
    );
}

#[test]
fn issue_312_multi_fragment_naga_compile_error_remaps_to_exact_original_line_and_col() {
    let license = "/* Copyright header\r\n   /* nested comment block */\r\n   comment-only fragment\r\n*/\r\n// trailing line comment";
    let helpers = concat!(
        "// Helper math fragment\r\n",
        "/* nested /* block */ comment */\r\n",
        "fn band_weight(idx: f32) -> f32 {\r\n",
        "    return clamp(idx / 160.0, 0.04, 0.96);\r\n",
        "}\r\n",
    );

    // Build a 140-band main fragment with a deliberate WGSL compile error in band 120
    // preceded by multi-byte UTF-8 scalars in a comment on the exact same line.
    let mut main_src = String::from(
        "// Main procedural hook\nfn eval_surface(in: SurfaceInput) -> SurfaceOutput {\n    var out = surface_output_from_input(in);\n",
    );
    let mut error_orig_line: u32 = 0;
    let mut error_orig_col: u32 = 0;
    let bad_ident = "undefined_band_120_var";
    let mut cur_line: u32 = 4; // lines 1..=3 already emitted above
    for i in 0..140 {
        main_src.push_str(&format!(
            "    // band {i:03} starts here and continues up to the next threshold\n"
        ));
        cur_line += 1;
        if i == 120 {
            let prefix = "    /* αβγ */ if in.params[0].x > 120.0 { out.roughness = ";
            error_orig_line = cur_line;
            error_orig_col = (prefix.chars().count() as u32) + 1;
            main_src.push_str(&format!("{prefix}{bad_ident}; }}\n"));
        } else {
            main_src.push_str(&format!(
                "    if in.params[0].x > {i}.0 {{ out.roughness = band_weight({i}.0); }}\n"
            ));
        }
        cur_line += 1;
    }
    main_src.push_str("    return out;\n}\n");

    let built = build_surface_shader_from_fragments(&[
        SurfaceShaderFragment::new("license.wgsl", license),
        SurfaceShaderFragment::new("helpers.wgsl", helpers),
        SurfaceShaderFragment::new("bands_main.wgsl", &main_src),
    ])
    .expect("compaction + preflight must succeed so Naga compiles the shader");
    assert!(built.report.is_within_budget());
    assert_eq!(built.report.fragments[0].compact_bytes, 0);
    assert_eq!(built.report.fragments[0].non_empty_lines, 0);
    // Only 2 non-empty fragments (`helpers.wgsl` and `bands_main.wgsl`) -> 1 joining newline.
    assert_eq!(built.report.inter_fragment_bytes, 1);
    assert_eq!(
        built
            .report
            .fragments
            .iter()
            .map(|f| f.compact_bytes)
            .sum::<usize>()
            + built.report.inter_fragment_bytes,
        built.report.compact_bytes
    );

    let mut renderer = headless_renderer(32, 32);
    let err = renderer
        .render(&single_quad_frame(3122, built.shader, 125.0))
        .expect_err("unknown identifier in band 120 must fail Naga WGSL compilation");
    assert_eq!(err.code, "E-RENDER");

    let remapped = built.source_map.remap_error_message(&err.message);
    let primary = remapped
        .iter()
        .find(|s| s.role == SurfaceDiagnosticSpanRole::Primary)
        .unwrap_or_else(|| {
            panic!(
                "expected Primary remapped span in Naga error, got {remapped:?} from:\n{}",
                err.message
            )
        });
    assert_eq!(primary.origin.fragment_name, "bands_main.wgsl");
    assert_eq!(primary.origin.fragment_index, 2);
    assert_eq!(primary.origin.line, error_orig_line);
    assert_eq!(primary.origin.col, error_orig_col);
    assert_eq!(
        primary.end_col,
        Some(error_orig_col + bad_ident.chars().count() as u32),
        "Primary span end_col must match exact Unicode scalar end of {bad_ident}: {primary:?}"
    );

    // Also verify a live Naga validation error inside fragment 1 (`helpers.wgsl`) remaps
    // cleanly back to `helpers.wgsl`'s exact original line and column.
    let bad_helpers = concat!(
        "// comment 1\n",
        "// comment 2\n",
        "fn broken_helper() -> f32 {\n",
        "    /* δ */ var bad: f32 = vec2<f32>(1.0, 2.0);\n",
        "    return bad;\n",
        "}\n",
    );
    let minimal_main = concat!(
        "fn eval_surface(in: SurfaceInput) -> SurfaceOutput {\n",
        "    var out = surface_output_from_input(in);\n",
        "    out.roughness = broken_helper();\n",
        "    return out;\n",
        "}\n",
    );
    let built_helper_err = build_surface_shader_from_fragments(&[
        SurfaceShaderFragment::new("license.wgsl", license),
        SurfaceShaderFragment::new("helpers.wgsl", bad_helpers),
        SurfaceShaderFragment::new("main.wgsl", minimal_main),
    ])
    .expect("preflight must accept syntactically valid type mismatch");
    let helper_err = renderer
        .render(&single_quad_frame(3123, built_helper_err.shader, 0.0))
        .expect_err("type mismatch in helpers.wgsl must fail Naga validation");
    let helper_remapped = built_helper_err
        .source_map
        .remap_error_message(&helper_err.message);
    let helper_primary = helper_remapped
        .iter()
        .find(|s| s.role == SurfaceDiagnosticSpanRole::Primary)
        .unwrap_or_else(|| {
            panic!(
                "expected Primary remapped span in helpers.wgsl error, got {helper_remapped:?} from:\n{}",
                helper_err.message
            )
        });
    assert_eq!(helper_primary.origin.fragment_name, "helpers.wgsl");
    assert_eq!(helper_primary.origin.fragment_index, 1);
    assert_eq!(helper_primary.origin.line, 4);
    assert!(
        (13..=46).contains(&helper_primary.origin.col),
        "Primary col must land within code range 13..=46 past `/* δ */ `, got {helper_primary:?}"
    );

    // Also verify leading `\t` tabs + wide CJK + inserted space (`return/*c*/bad`) on a live
    // Naga error remap to exact 1-based Unicode scalar (`char`) columns (NOT visual columns).
    let tab_prefix = "\t/* 漢字 */\treturn/*c*/";
    let tab_bad_ident = "undefined_tab_cjk_ident";
    let tab_src = format!(
        "fn eval_surface(in: SurfaceInput) -> SurfaceOutput {{\n{tab_prefix}{tab_bad_ident};\n}}\n"
    );
    let expected_tab_col = (tab_prefix.chars().count() as u32) + 1;
    let built_tab =
        build_surface_shader("tabs.wgsl", &tab_src).expect("tabbed source must pass preflight");
    assert!(
        built_tab
            .compact_source()
            .contains(&format!("return {tab_bad_ident};")),
        "compactor must insert separator space in `return/*c*/{tab_bad_ident};`, got:\n{}",
        built_tab.compact_source()
    );
    let tab_err = renderer
        .render(&single_quad_frame(3125, built_tab.shader, 0.0))
        .expect_err("unknown identifier on tab+CJK+inserted-space line must fail Naga compilation");
    let tab_remapped = built_tab.source_map.remap_error_message(&tab_err.message);
    let tab_primary = tab_remapped
        .iter()
        .find(|s| s.role == SurfaceDiagnosticSpanRole::Primary)
        .unwrap_or_else(|| {
            panic!(
                "expected Primary remapped span for tab+CJK error, got {tab_remapped:?} from:\n{}",
                tab_err.message
            )
        });
    assert_eq!(tab_primary.origin.fragment_name, "tabs.wgsl");
    assert_eq!(tab_primary.origin.line, 2);
    assert_eq!(tab_primary.origin.col, expected_tab_col);
    assert_eq!(
        tab_primary.end_col,
        Some(expected_tab_col + tab_bad_ident.chars().count() as u32),
        "Primary end_col must use 1-based scalar columns across tabs + wide CJK + inserted space: {tab_primary:?}"
    );
}

#[test]
fn issue_312_oversized_compact_shader_reports_excess_and_largest_fragments() {
    let small_helpers = "fn tiny_helper(x: f32) -> f32 {\n    return clamp(x, 0.0, 1.0);\n}\n";

    let mut medium_noise = String::from("fn medium_bands(x: f32) -> f32 {\n    var v = x;\n");
    for i in 0..45 {
        medium_noise.push_str(&format!(
            "    if x > {i}.0 {{ v = tiny_helper(v + {i}.0 / 100.0); }}\n"
        ));
    }
    medium_noise.push_str("    return v;\n}\n");

    let mut huge_main = String::from(
        "fn eval_surface(in: SurfaceInput) -> SurfaceOutput {\n    var out = surface_output_from_input(in);\n",
    );
    for i in 0..340 {
        huge_main.push_str(&format!(
            "    // huge band {i:03}\n    if in.params[0].x > {i}.0 {{ out.roughness = medium_bands({i}.0 / 400.0); }}\n"
        ));
    }
    huge_main.push_str("    return out;\n}\n");

    let fragments = [
        SurfaceShaderFragment::new("small_helpers.wgsl", small_helpers),
        SurfaceShaderFragment::new("medium_noise.wgsl", &medium_noise),
        SurfaceShaderFragment::new("huge_lut_bands.wgsl", &huge_main),
    ];

    // Offline `compact_surface_fragments` still succeeds and exposes full per-fragment budget data.
    let compacted = compact_surface_fragments(&fragments)
        .expect("compact_surface_fragments must succeed up to MAX_AUTHORING_WGSL_BYTES");
    assert!(!compacted.report.is_within_budget());
    assert!(compacted.report.compact_bytes > MAX_SURFACE_SHADER_BYTES);
    assert_eq!(compacted.report.remaining_bytes, 0);
    assert_eq!(
        compacted.report.excess_bytes,
        compacted.report.compact_bytes - MAX_SURFACE_SHADER_BYTES
    );
    assert_eq!(compacted.report.inter_fragment_bytes, 2);
    assert_eq!(
        compacted
            .report
            .fragments
            .iter()
            .map(|f| f.compact_bytes)
            .sum::<usize>()
            + compacted.report.inter_fragment_bytes,
        compacted.report.compact_bytes
    );
    let top2 = compacted.report.largest_fragments(2);
    assert_eq!(top2.len(), 2);
    assert_eq!(top2[0].name, "huge_lut_bands.wgsl");
    assert_eq!(top2[1].name, "medium_noise.wgsl");
    assert!(top2[0].compact_bytes > top2[1].compact_bytes);

    // `build_surface_shader_from_fragments` rejects with exact excess and largest fragments ranked.
    let err = build_surface_shader_from_fragments(&fragments)
        .expect_err("compact WGSL over 16 KiB must be rejected");
    assert_eq!(err.code, "E-RENDER");
    let excess_str = format!("by {} bytes", compacted.report.excess_bytes);
    assert!(
        err.message.contains("MAX_SURFACE_SHADER_BYTES")
            && err.message.contains(&excess_str)
            && err.message.contains("huge_lut_bands.wgsl")
            && err.message.contains("medium_noise.wgsl"),
        "oversized error must report excess and top fragments, got: {}",
        err.message
    );
    let huge_pos = err.message.find("huge_lut_bands.wgsl").unwrap();
    let med_pos = err.message.find("medium_noise.wgsl").unwrap();
    assert!(
        huge_pos < med_pos,
        "largest fragment must be listed first: {}",
        err.message
    );

    // Comment-only shader compacts to 0 bytes and is rejected by `SurfaceShaderData::new`.
    let comment_only = "/* only comments /* nested */ */\n// nothing else\n";
    let empty_compacted =
        compact_surface_fragments(&[SurfaceShaderFragment::new("empty.wgsl", comment_only)])
            .expect("comment-only compaction reports 0 bytes");
    assert_eq!(empty_compacted.report.compact_bytes, 0);
    assert_eq!(empty_compacted.source_map.compact_line_count(), 0);
    let empty_err = build_surface_shader("empty.wgsl", comment_only)
        .expect_err("comment-only shader must fail SurfaceShaderData::new");
    assert_eq!(empty_err.code, "E-RENDER");
    assert!(empty_err.message.contains("must not be empty"));
}

#[test]
fn issue_312_tricky_wgsl_operators_compile_on_gpu_and_source_map_bounds_hold() {
    let tricky = concat!(
        "fn helper_div(d: f32) -> f32 {\n",
        "    return 1.0 / /* keep tokens clean */ max(d, 0.5);\n",
        "}\n",
        "fn eval_surface(in: SurfaceInput) -> SurfaceOutput {\n",
        "    var out = surface_output_from_input(in);\n",
        "    var denom = 2.0;\n",
        "    let hex_abs = 0x1.8 + 0x1.f + 0x.8 + 0x1.;\n",
        "    let a = 0x1.fp-2f + .25e+0f + 1. - -0.25 + hex_abs * 0.05;\n",
        "    let b = bitcast<f32>(0x3f800000u) / /* safe divide */ 2.0 + helper_div(denom);\n",
        "    let c = a - /* prevent -- fusion */ -b;\n",
        "    out.roughness = clamp(c * 0.25, 0.05, 0.95);\n",
        "    return /* keep space */ out;\n",
        "}\n",
    );
    let built = build_surface_shader("tricky.wgsl", tricky).expect("tricky WGSL must compact");
    assert!(
        built.compact_source().contains("0x1.8+0x1.f+0x.8+0x1.;")
            && built.compact_source().contains("- -b")
            && built.compact_source().contains("return out;"),
        "token-fusion guards must keep exponent-less hex floats, `- -b`, and `return out;` intact:\n{}",
        built.compact_source()
    );
    // Offline compactor also guards `/` followed by `*` against forming a `/*` block comment.
    let div_star = compact_surface_fragments(&[SurfaceShaderFragment::new(
        "div_star.wgsl",
        "let q = a / /* deref */ *p;\n",
    )])
    .expect("offline compaction must preserve `/` `*` separation");
    assert_eq!(div_star.compact_source, "let q=a/ *p;");

    let mut renderer = headless_renderer(32, 32);
    let img = renderer
        .render(&single_quad_frame(3124, built.shader.clone(), 1.0))
        .expect("tricky compacted WGSL must compile and render on GPU");
    assert_ne!(
        center_rgb(&img),
        [0, 0, 0],
        "rendered panel center pixel must be non-blank"
    );

    // Source-map boundary checks (0-based invalid, out-of-range line/col, exact EOL, zero-width span).
    let sm = &built.source_map;
    assert_eq!(sm.remap_line(0), None);
    assert_eq!(sm.remap_line((sm.compact_line_count() as u32) + 1), None);
    assert_eq!(sm.remap_location(1, 0), None);
    assert_eq!(sm.remap_location(0, 1), None);
    let line1_len = built
        .compact_source()
        .lines()
        .next()
        .unwrap()
        .chars()
        .count() as u32;
    assert!(
        sm.remap_location(1, line1_len + 1).is_some(),
        "exact EOL+1 column (line_len + 1) must map cleanly"
    );
    assert_eq!(
        sm.remap_location(1, line1_len + 2),
        None,
        "columns strictly past EOL+1 must return None"
    );
    let zero_width = sm
        .remap_span(&SurfaceDiagnosticSpan {
            role: SurfaceDiagnosticSpanRole::Primary,
            line: 1,
            col: 1,
            end: Some(1),
        })
        .expect("zero-width span must remap cleanly");
    assert_eq!(zero_width.end_col, Some(zero_width.origin.col));
}
