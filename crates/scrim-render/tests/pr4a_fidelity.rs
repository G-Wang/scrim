//! CPU validation, serde backward compatibility, gated `ir_hash()` parity,
//! and deterministic SSS LUT verification for M7c PR 4a (compiles with or
//! without `gpu` / `cli` features, including `wasm32-unknown-unknown`).

use scrim_core::glam::Vec3;
use scrim_render::{
    ContactAoConfig, DofConfig, Frame, Instance, MAX_FRAME_TEXTURES, Material, MeshData,
    PostFxConfig, Primitive, SSS_LUT_BYTES, SSS_LUT_HEIGHT, SSS_LUT_WIDTH, SpatialAaConfig,
    SsgiConfig, TextureData, Vertex, build_sss_lut_rgba16f, eval_sss_delta, f32_to_f16_bits,
    sss_lut_hash,
};

#[test]
fn sss_lut_is_deterministic_physical_and_ieee754_exact() {
    let bytes_a = build_sss_lut_rgba16f();
    let bytes_b = build_sss_lut_rgba16f();
    assert_eq!(bytes_a.len(), SSS_LUT_BYTES);
    assert_eq!(bytes_a.len(), (SSS_LUT_WIDTH * SSS_LUT_HEIGHT * 8) as usize);
    assert_eq!(bytes_a, bytes_b);
    assert_eq!(sss_lut_hash(), sss_lut_hash());

    // Zero curvature => exact zero delta everywhere.
    for ndl in [-1.0_f32, -0.5, 0.0, 0.5, 1.0] {
        assert_eq!(eval_sss_delta(ndl, 0.0), [0.0, 0.0, 0.0]);
    }

    // Terminator (N·L = 0) exhibits warm subsurface bleed: R > G > B > 0.
    let [dr, dg, db] = eval_sss_delta(0.0, 0.6);
    assert!(
        dr > dg && dg > db && db > 0.0,
        "expected warm terminator wrap R > G > B > 0, got [{dr}, {dg}, {db}]"
    );

    // Higher curvature wraps more energy across the terminator.
    let [dr_flat, _, _] = eval_sss_delta(0.0, 0.2);
    let [dr_tight, _, _] = eval_sss_delta(0.0, 0.95);
    assert!(dr_tight > dr_flat, "{dr_tight} <= {dr_flat}");

    // Deep back-face (N·L = -1) stays bounded and non-negative.
    let back = eval_sss_delta(-1.0, 1.0);
    for c in back {
        assert!(c.is_finite() && (0.0..=0.5).contains(&c), "back={back:?}");
    }

    // Binary16 encoder spot checks including subnormals, rounding ties, and non-finite clamps.
    assert_eq!(f32_to_f16_bits(0.0), 0x0000);
    assert_eq!(f32_to_f16_bits(-0.0), 0x8000);
    assert_eq!(f32_to_f16_bits(1.0), 0x3C00);
    assert_eq!(f32_to_f16_bits(-2.0), 0xC000);
    assert_eq!(f32_to_f16_bits(65504.0), 0x7BFF);
    assert_eq!(f32_to_f16_bits(f32::INFINITY), 0x7BFF);
    assert_eq!(f32_to_f16_bits(f32::NEG_INFINITY), 0xFBFF);
    assert_eq!(f32_to_f16_bits(f32::NAN), 0x0000);
    // Exact half-way to smallest subnormal (2^-25) rounds to even (0); slightly above rounds to 0x0001.
    let half_ulp = scrim_math::dmath::powi(2.0, -25);
    assert_eq!(f32_to_f16_bits(half_ulp), 0x0000);
    assert_eq!(f32_to_f16_bits(half_ulp * 1.1), 0x0001);
    // Subnormal -> normal carry: largest subnormal (2^-14 - 2^-24) + half subnormal ULP (2^-25) rounds to 0x0400 (2^-14).
    let subnormal_carry = scrim_math::dmath::powi(2.0, -14) - half_ulp;
    assert_eq!(f32_to_f16_bits(subnormal_carry), 0x0400);
    // Normal tie-to-even around 1.0 (ULP = 2^-10, half-ULP = 2^-11):
    // 1.0 + 2^-11 ties to even (0x3C00); 1.0 + 3*2^-11 ties to even (0x3C02).
    let half_one = scrim_math::dmath::powi(2.0, -11);
    assert_eq!(f32_to_f16_bits(1.0 + half_one), 0x3C00);
    assert_eq!(f32_to_f16_bits(1.0 + 3.0 * half_one), 0x3C02);
}

#[test]
fn serde_backward_compatibility_and_deny_unknown_fields() {
    // Default Material and PostFxConfig omit all PR 4a fields on the wire.
    let frame = Frame {
        instances: vec![Instance::new(
            1,
            "plain",
            Primitive::sphere(0.5),
            Vec3::ZERO,
            Material::matte(0.8, 0.7, 0.6, 0.5),
        )],
        ..Frame::default()
    };
    let wire = serde_json::to_string(&frame).unwrap();
    for omitted in [
        "sss_strength",
        "sss_curvature",
        "fuzz_color",
        "fuzz_strength",
        "micro_detail_texture",
        "micro_detail_scale",
        "micro_detail_strength",
        "post_fx",
        "contact_ao",
        "ssgi",
        "dof",
        "spatial_aa",
        "tint_key",
        "dither",
    ] {
        assert!(
            !wire.contains(omitted),
            "default frame wire JSON should omit `{omitted}`: {wire}"
        );
    }

    // Legacy PR #47 PostFxConfig JSON deserializes cleanly with default quality settings.
    let pr47_json = r#"{
        "hdr_pipeline": true,
        "tonemap": "agx",
        "exposure": 1.25,
        "depth_fog": true
    }"#;
    let parsed: PostFxConfig = serde_json::from_str(pr47_json).unwrap();
    assert!(parsed.hdr_pipeline);
    assert!(parsed.is_quality_default());
    assert!(!parsed.is_v2_default());

    // Strict deny_unknown_fields on every new config struct.
    assert!(serde_json::from_str::<ContactAoConfig>(r#"{"bogus": 1}"#).is_err());
    assert!(serde_json::from_str::<SsgiConfig>(r#"{"bogus": 1}"#).is_err());
    assert!(serde_json::from_str::<DofConfig>(r#"{"bogus": 1}"#).is_err());
    assert!(serde_json::from_str::<SpatialAaConfig>(r#"{"bogus": 1}"#).is_err());
    assert!(serde_json::from_str::<PostFxConfig>(r#"{"bogus": 1}"#).is_err());
}

#[test]
fn pr4a_validation_rejects_every_out_of_range_and_wrong_color_space_input() {
    let base_mat = Material::matte(0.8, 0.6, 0.5, 0.5);
    let mut bad_mats: Vec<(String, Material)> = vec![
        ("sss_strength_neg".into(), base_mat.with_sss(-0.01, 0.5)),
        ("sss_strength_hi".into(), base_mat.with_sss(1.01, 0.5)),
        ("sss_curvature_neg".into(), base_mat.with_sss(0.5, -0.01)),
        ("sss_curvature_hi".into(), base_mat.with_sss(0.5, 1.01)),
        (
            "fuzz_color_neg".into(),
            base_mat.with_fuzz([-0.1, 0.0, 0.0], 0.5),
        ),
        (
            "fuzz_strength_neg".into(),
            base_mat.with_fuzz([1.0; 3], -0.01),
        ),
        (
            "fuzz_strength_hi".into(),
            base_mat.with_fuzz([1.0; 3], 1.01),
        ),
        (
            "micro_scale_zero".into(),
            base_mat.with_micro_detail_texture(1, 0.0, 0.5),
        ),
        (
            "micro_scale_hi".into(),
            base_mat.with_micro_detail_texture(1, 1024.1, 0.5),
        ),
        (
            "micro_strength_neg".into(),
            base_mat.with_micro_detail_texture(1, 4.0, -0.01),
        ),
        (
            "micro_strength_hi".into(),
            base_mat.with_micro_detail_texture(1, 4.0, 2.01),
        ),
    ];
    for (tag, bad) in [
        ("nan", f32::NAN),
        ("pos_inf", f32::INFINITY),
        ("neg_inf", f32::NEG_INFINITY),
    ] {
        bad_mats.push((format!("sss_strength_{tag}"), base_mat.with_sss(bad, 0.5)));
        bad_mats.push((format!("sss_curvature_{tag}"), base_mat.with_sss(0.5, bad)));
        bad_mats.push((
            format!("fuzz_color0_{tag}"),
            base_mat.with_fuzz([bad, 0.0, 0.0], 0.5),
        ));
        bad_mats.push((
            format!("fuzz_color1_{tag}"),
            base_mat.with_fuzz([0.0, bad, 0.0], 0.5),
        ));
        bad_mats.push((
            format!("fuzz_color2_{tag}"),
            base_mat.with_fuzz([0.0, 0.0, bad], 0.5),
        ));
        bad_mats.push((
            format!("fuzz_strength_{tag}"),
            base_mat.with_fuzz([1.0; 3], bad),
        ));
        bad_mats.push((
            format!("micro_scale_{tag}"),
            base_mat.with_micro_detail_texture(1, bad, 0.5),
        ));
        bad_mats.push((
            format!("micro_strength_{tag}"),
            base_mat.with_micro_detail_texture(1, 4.0, bad),
        ));
    }
    for (name, mat) in bad_mats.drain(..) {
        let err = mat.validate("m").expect_err(&name);
        assert_eq!(err.code, "E-RENDER", "{name}");
    }

    // micro_detail_texture must exist and must be TextureColorSpace::Linear.
    let mut f = Frame::default();
    f.instances.push(Instance::new(
        1,
        "micro",
        Primitive::plane(1.0, 1.0),
        Vec3::ZERO,
        base_mat.with_micro_detail_texture(99, 4.0, 0.5),
    ));
    assert_eq!(f.validate().unwrap_err().code, "E-RENDER"); // missing key
    f.textures.insert(
        99,
        TextureData::from_rgba_srgb(1, 1, [128, 128, 255, 255]).unwrap(),
    );
    assert_eq!(f.validate().unwrap_err().code, "E-RENDER"); // wrong Srgb color space
    f.textures.insert(
        99,
        TextureData::from_rgba_linear(1, 1, [128, 128, 255, 255]).unwrap(),
    );
    f.validate().expect("linear micro_detail_texture passes");

    // World-space triplanar micro_detail_texture does not sample mesh UVs, so a custom
    // mesh with large UVs must still validate cleanly when no UV texture slot is bound.
    let mut custom_f = Frame::default();
    custom_f.custom_meshes.insert(
        "big_uv".into(),
        MeshData {
            vertices: vec![
                Vertex {
                    position: [0.0, 0.0, 0.0],
                    normal: [0.0, 1.0, 0.0],
                    uv: [1e6, 0.0],
                },
                Vertex {
                    position: [1.0, 0.0, 0.0],
                    normal: [0.0, 1.0, 0.0],
                    uv: [0.0, 1e6],
                },
                Vertex {
                    position: [0.0, 0.0, 1.0],
                    normal: [0.0, 1.0, 0.0],
                    uv: [0.0, 0.0],
                },
            ],
            indices: vec![0, 1, 2],
        },
    );
    custom_f.textures.insert(
        1,
        TextureData::from_rgba_linear(1, 1, [128, 128, 255, 255]).unwrap(),
    );
    custom_f.instances.push(Instance::new(
        1,
        "triplanar_only",
        Primitive::Custom("big_uv".into()),
        Vec3::ZERO,
        base_mat.with_micro_detail_texture(1, 4.0, 0.5),
    ));
    custom_f
        .validate()
        .expect("triplanar-only micro_detail_texture must not fail UV magnitude check");

    // micro_detail_texture counts toward MAX_FRAME_TEXTURES.
    let mut over_f = Frame::default();
    let lin = TextureData::from_rgba_linear(1, 1, [128, 128, 255, 255]).unwrap();
    for k in 0..=(MAX_FRAME_TEXTURES as u64) {
        over_f.textures.insert(k, lin.clone());
        over_f.instances.push(Instance::new(
            k,
            format!("m{k}"),
            Primitive::plane(1.0, 1.0),
            Vec3::ZERO,
            base_mat.with_micro_detail_texture(k, 4.0, 0.5),
        ));
    }
    assert_eq!(over_f.validate().unwrap_err().code, "E-RENDER");

    // PostFxConfig quality field negative validation (validated unconditionally even when disabled).
    let mut bad_postfx: Vec<(String, PostFxConfig)> = vec![
        (
            "ao_radius_lo".into(),
            PostFxConfig {
                contact_ao: ContactAoConfig {
                    radius_px: 0.5,
                    ..ContactAoConfig::default()
                },
                ..PostFxConfig::default()
            },
        ),
        (
            "ao_world_r_hi".into(),
            PostFxConfig {
                contact_ao: ContactAoConfig {
                    world_radius: 10.5,
                    ..ContactAoConfig::default()
                },
                ..PostFxConfig::default()
            },
        ),
        (
            "ao_bias_neg".into(),
            PostFxConfig {
                contact_ao: ContactAoConfig {
                    bias: -0.01,
                    ..ContactAoConfig::default()
                },
                ..PostFxConfig::default()
            },
        ),
        (
            "ao_strength_hi".into(),
            PostFxConfig {
                contact_ao: ContactAoConfig {
                    strength: 2.5,
                    ..ContactAoConfig::default()
                },
                ..PostFxConfig::default()
            },
        ),
        (
            "ssgi_radius_hi".into(),
            PostFxConfig {
                ssgi: SsgiConfig {
                    radius_px: 65.0,
                    ..SsgiConfig::default()
                },
                ..PostFxConfig::default()
            },
        ),
        (
            "ssgi_falloff_lo".into(),
            PostFxConfig {
                ssgi: SsgiConfig {
                    depth_falloff: 0.01,
                    ..SsgiConfig::default()
                },
                ..PostFxConfig::default()
            },
        ),
        (
            "dof_dist_zero".into(),
            PostFxConfig {
                dof: DofConfig {
                    focus_dist: 0.0,
                    ..DofConfig::default()
                },
                ..PostFxConfig::default()
            },
        ),
        (
            "dof_range_lo".into(),
            PostFxConfig {
                dof: DofConfig {
                    focus_range: 0.01,
                    ..DofConfig::default()
                },
                ..PostFxConfig::default()
            },
        ),
        (
            "dof_blur_hi".into(),
            PostFxConfig {
                dof: DofConfig {
                    max_blur_px: 25.0,
                    ..DofConfig::default()
                },
                ..PostFxConfig::default()
            },
        ),
        (
            "aa_strength_hi".into(),
            PostFxConfig {
                spatial_aa: SpatialAaConfig {
                    strength: 1.1,
                    ..SpatialAaConfig::default()
                },
                ..PostFxConfig::default()
            },
        ),
        (
            "aa_thresh_lo".into(),
            PostFxConfig {
                spatial_aa: SpatialAaConfig {
                    edge_threshold: 0.001,
                    ..SpatialAaConfig::default()
                },
                ..PostFxConfig::default()
            },
        ),
        (
            "tint_neg".into(),
            PostFxConfig {
                tint_key: [-0.1, 1.0, 1.0],
                ..PostFxConfig::default()
            },
        ),
        (
            "tint_hi".into(),
            PostFxConfig {
                tint_key: [1.0, 4.1, 1.0],
                ..PostFxConfig::default()
            },
        ),
    ];
    for (tag, bad) in [
        ("nan", f32::NAN),
        ("pos_inf", f32::INFINITY),
        ("neg_inf", f32::NEG_INFINITY),
    ] {
        let mut add = |label: &str, f_edit: &dyn Fn(&mut PostFxConfig)| {
            let mut p = PostFxConfig::default();
            f_edit(&mut p);
            bad_postfx.push((format!("{label}_{tag}"), p));
        };
        add("ao_radius_px", &|p| p.contact_ao.radius_px = bad);
        add("ao_world_radius", &|p| p.contact_ao.world_radius = bad);
        add("ao_bias", &|p| p.contact_ao.bias = bad);
        add("ao_strength", &|p| p.contact_ao.strength = bad);
        add("ssgi_radius_px", &|p| p.ssgi.radius_px = bad);
        add("ssgi_intensity", &|p| p.ssgi.intensity = bad);
        add("ssgi_depth_falloff", &|p| p.ssgi.depth_falloff = bad);
        add("dof_focus_dist", &|p| p.dof.focus_dist = bad);
        add("dof_focus_range", &|p| p.dof.focus_range = bad);
        add("dof_max_blur_px", &|p| p.dof.max_blur_px = bad);
        add("aa_strength", &|p| p.spatial_aa.strength = bad);
        add("aa_edge_threshold", &|p| p.spatial_aa.edge_threshold = bad);
        add("tint_key_0", &|p| p.tint_key[0] = bad);
        add("tint_key_1", &|p| p.tint_key[1] = bad);
        add("tint_key_2", &|p| p.tint_key[2] = bad);
    }
    for (name, pfx) in bad_postfx {
        let err = pfx.validate().expect_err(&name);
        assert_eq!(err.code, "E-RENDER", "{name}");
    }
}

#[test]
fn gated_ir_hash_preserves_baselines_distinguishes_every_pr4a_field_and_canonicalizes_zero() {
    use std::collections::BTreeSet;

    let mut base = Frame {
        instances: vec![Instance::new(
            1,
            "skin",
            Primitive::sphere(0.5),
            Vec3::ZERO,
            Material::matte(0.8, 0.6, 0.5, 0.45),
        )],
        ..Frame::default()
    };
    base.textures.insert(
        7,
        TextureData::from_rgba_linear(1, 1, [128, 128, 255, 255]).unwrap(),
    );
    base.textures.insert(
        8,
        TextureData::from_rgba_linear(1, 1, [140, 120, 240, 255]).unwrap(),
    );
    let h_base = base.ir_hash().unwrap();

    // 1. Negative zero in default-equivalent PR 4a fields must hash identically to +0.0.
    let mut neg_default = base.clone();
    neg_default.instances[0].material.sss_strength = -0.0;
    neg_default.instances[0].material.fuzz_strength = -0.0;
    neg_default.instances[0].material.fuzz_color = [-0.0, -0.0, -0.0];
    neg_default.instances[0].material.micro_detail_strength = -0.0;
    assert_eq!(neg_default.ir_hash().unwrap(), h_base);

    // 2. Negative zero in active PR 4a extension state (every zero-allowing field set to -0.0 vs +0.0).
    let mut pos_active = base.clone();
    pos_active.instances[0].material.sss_strength = 0.0;
    pos_active.instances[0].material.sss_curvature = 0.0;
    pos_active.instances[0].material.fuzz_strength = 0.0;
    pos_active.instances[0].material.fuzz_color = [0.0, 0.0, 0.0];
    pos_active.instances[0].material.micro_detail_texture = Some(7);
    pos_active.instances[0].material.micro_detail_strength = 0.0;
    pos_active.post_fx.contact_ao.enabled = true;
    pos_active.post_fx.contact_ao.bias = 0.0;
    pos_active.post_fx.contact_ao.strength = 0.0;
    pos_active.post_fx.ssgi.intensity = 0.0;
    pos_active.post_fx.dof.max_blur_px = 0.0;
    pos_active.post_fx.spatial_aa.strength = 0.0;
    pos_active.post_fx.tint_key = [0.0, 0.0, 0.0];
    let mut neg_active = pos_active.clone();
    neg_active.instances[0].material.sss_strength = -0.0;
    neg_active.instances[0].material.sss_curvature = -0.0;
    neg_active.instances[0].material.fuzz_strength = -0.0;
    neg_active.instances[0].material.fuzz_color = [-0.0, -0.0, -0.0];
    neg_active.instances[0].material.micro_detail_strength = -0.0;
    neg_active.post_fx.contact_ao.bias = -0.0;
    neg_active.post_fx.contact_ao.strength = -0.0;
    neg_active.post_fx.ssgi.intensity = -0.0;
    neg_active.post_fx.dof.max_blur_px = -0.0;
    neg_active.post_fx.spatial_aa.strength = -0.0;
    neg_active.post_fx.tint_key = [-0.0, -0.0, -0.0];
    assert_eq!(
        pos_active.ir_hash().unwrap(),
        neg_active.ir_hash().unwrap(),
        "-0.0 must canonicalize identically to +0.0 across every active PR 4a field"
    );

    // 3. Every individual PR 4a field mutator must yield a pairwise-unique ir_hash().
    let mut seen = BTreeSet::new();
    seen.insert(h_base.clone());
    type FrameMutator = (&'static str, fn(&mut Frame));
    let mutators: &[FrameMutator] = &[
        ("sss_strength", |f| {
            f.instances[0].material.sss_strength = 0.8
        }),
        ("sss_curvature", |f| {
            f.instances[0].material.sss_curvature = 0.75
        }),
        ("fuzz_color_r", |f| {
            f.instances[0].material.fuzz_color[0] = 0.5
        }),
        ("fuzz_color_g", |f| {
            f.instances[0].material.fuzz_color[1] = 0.5
        }),
        ("fuzz_color_b", |f| {
            f.instances[0].material.fuzz_color[2] = 0.5
        }),
        ("fuzz_strength", |f| {
            f.instances[0].material.fuzz_strength = 0.4
        }),
        ("micro_detail_tex_7", |f| {
            f.instances[0].material.micro_detail_texture = Some(7)
        }),
        ("micro_detail_tex_8", |f| {
            f.instances[0].material.micro_detail_texture = Some(8)
        }),
        ("micro_detail_scale", |f| {
            f.instances[0].material.micro_detail_scale = 12.0
        }),
        ("micro_detail_strength", |f| {
            f.instances[0].material.micro_detail_strength = 0.7
        }),
        ("ao_enabled", |f| f.post_fx.contact_ao.enabled = true),
        ("ao_radius_px", |f| f.post_fx.contact_ao.radius_px = 18.0),
        ("ao_world_radius", |f| {
            f.post_fx.contact_ao.world_radius = 1.2
        }),
        ("ao_bias", |f| f.post_fx.contact_ao.bias = 0.08),
        ("ao_strength", |f| f.post_fx.contact_ao.strength = 1.1),
        ("ssgi_enabled", |f| f.post_fx.ssgi.enabled = true),
        ("ssgi_radius_px", |f| f.post_fx.ssgi.radius_px = 24.0),
        ("ssgi_intensity", |f| f.post_fx.ssgi.intensity = 0.6),
        ("ssgi_depth_falloff", |f| f.post_fx.ssgi.depth_falloff = 2.0),
        ("dof_enabled", |f| f.post_fx.dof.enabled = true),
        ("dof_focus_dist", |f| f.post_fx.dof.focus_dist = 4.5),
        ("dof_focus_range", |f| f.post_fx.dof.focus_range = 3.0),
        ("dof_max_blur_px", |f| f.post_fx.dof.max_blur_px = 10.0),
        ("aa_enabled", |f| f.post_fx.spatial_aa.enabled = true),
        ("aa_strength", |f| f.post_fx.spatial_aa.strength = 0.5),
        ("aa_edge_threshold", |f| {
            f.post_fx.spatial_aa.edge_threshold = 0.2
        }),
        ("tint_key_r", |f| f.post_fx.tint_key[0] = 1.2),
        ("tint_key_g", |f| f.post_fx.tint_key[1] = 1.2),
        ("tint_key_b", |f| f.post_fx.tint_key[2] = 0.8),
        ("dither", |f| f.post_fx.dither = true),
    ];
    for (name, edit) in mutators {
        let mut mutated = base.clone();
        edit(&mut mutated);
        let h = mutated.ir_hash().expect(name);
        assert!(
            seen.insert(h.clone()),
            "ir_hash collision for PR 4a field `{name}` ({h})"
        );
    }

    // 4. to_inspect_json surfaces every PR 4a material field including fuzz_color.
    let mut insp_f = base.clone();
    insp_f.instances[0].material = insp_f.instances[0]
        .material
        .with_sss(0.8, 0.6)
        .with_fuzz([0.9, 0.75, 0.5], 0.35);
    let inspect = insp_f.to_inspect_json(128, 96).unwrap();
    assert_eq!(inspect["instances"][0]["sss_strength"], f64::from(0.8_f32));
    assert_eq!(inspect["instances"][0]["sss_curvature"], f64::from(0.6_f32));
    assert_eq!(
        inspect["instances"][0]["fuzz_strength"],
        f64::from(0.35_f32)
    );
    assert_eq!(
        inspect["instances"][0]["fuzz_color"],
        serde_json::json!([f64::from(0.9_f32), f64::from(0.75_f32), f64::from(0.5_f32)])
    );
}
