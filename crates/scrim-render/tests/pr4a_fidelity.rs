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
    let mut bad_mats: Vec<(&str, Material)> = vec![
        ("sss_strength_neg", base_mat.with_sss(-0.01, 0.5)),
        ("sss_strength_hi", base_mat.with_sss(1.01, 0.5)),
        ("sss_strength_nan", base_mat.with_sss(f32::NAN, 0.5)),
        ("sss_curvature_neg", base_mat.with_sss(0.5, -0.01)),
        ("sss_curvature_hi", base_mat.with_sss(0.5, 1.01)),
        ("fuzz_color_neg", base_mat.with_fuzz([-0.1, 0.0, 0.0], 0.5)),
        (
            "fuzz_color_inf",
            base_mat.with_fuzz([f32::INFINITY, 0.0, 0.0], 0.5),
        ),
        ("fuzz_strength_neg", base_mat.with_fuzz([1.0; 3], -0.01)),
        ("fuzz_strength_hi", base_mat.with_fuzz([1.0; 3], 1.01)),
        (
            "micro_scale_zero",
            base_mat.with_micro_detail_texture(1, 0.0, 0.5),
        ),
        (
            "micro_scale_hi",
            base_mat.with_micro_detail_texture(1, 1024.1, 0.5),
        ),
        (
            "micro_strength_neg",
            base_mat.with_micro_detail_texture(1, 4.0, -0.01),
        ),
        (
            "micro_strength_hi",
            base_mat.with_micro_detail_texture(1, 4.0, 2.01),
        ),
    ];
    for (name, mat) in bad_mats.drain(..) {
        let err = mat.validate("m").expect_err(name);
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
    let bad_postfx: Vec<(&str, PostFxConfig)> = vec![
        (
            "ao_radius_lo",
            PostFxConfig {
                contact_ao: ContactAoConfig {
                    radius_px: 0.5,
                    ..ContactAoConfig::default()
                },
                ..PostFxConfig::default()
            },
        ),
        (
            "ao_world_r_hi",
            PostFxConfig {
                contact_ao: ContactAoConfig {
                    world_radius: 10.5,
                    ..ContactAoConfig::default()
                },
                ..PostFxConfig::default()
            },
        ),
        (
            "ao_bias_neg",
            PostFxConfig {
                contact_ao: ContactAoConfig {
                    bias: -0.01,
                    ..ContactAoConfig::default()
                },
                ..PostFxConfig::default()
            },
        ),
        (
            "ao_strength_hi",
            PostFxConfig {
                contact_ao: ContactAoConfig {
                    strength: 2.5,
                    ..ContactAoConfig::default()
                },
                ..PostFxConfig::default()
            },
        ),
        (
            "ssgi_radius_hi",
            PostFxConfig {
                ssgi: SsgiConfig {
                    radius_px: 65.0,
                    ..SsgiConfig::default()
                },
                ..PostFxConfig::default()
            },
        ),
        (
            "ssgi_intensity_nan",
            PostFxConfig {
                ssgi: SsgiConfig {
                    intensity: f32::NAN,
                    ..SsgiConfig::default()
                },
                ..PostFxConfig::default()
            },
        ),
        (
            "ssgi_falloff_lo",
            PostFxConfig {
                ssgi: SsgiConfig {
                    depth_falloff: 0.01,
                    ..SsgiConfig::default()
                },
                ..PostFxConfig::default()
            },
        ),
        (
            "dof_dist_zero",
            PostFxConfig {
                dof: DofConfig {
                    focus_dist: 0.0,
                    ..DofConfig::default()
                },
                ..PostFxConfig::default()
            },
        ),
        (
            "dof_range_lo",
            PostFxConfig {
                dof: DofConfig {
                    focus_range: 0.01,
                    ..DofConfig::default()
                },
                ..PostFxConfig::default()
            },
        ),
        (
            "dof_blur_hi",
            PostFxConfig {
                dof: DofConfig {
                    max_blur_px: 25.0,
                    ..DofConfig::default()
                },
                ..PostFxConfig::default()
            },
        ),
        (
            "aa_strength_hi",
            PostFxConfig {
                spatial_aa: SpatialAaConfig {
                    strength: 1.1,
                    ..SpatialAaConfig::default()
                },
                ..PostFxConfig::default()
            },
        ),
        (
            "aa_thresh_lo",
            PostFxConfig {
                spatial_aa: SpatialAaConfig {
                    edge_threshold: 0.001,
                    ..SpatialAaConfig::default()
                },
                ..PostFxConfig::default()
            },
        ),
        (
            "tint_neg",
            PostFxConfig {
                tint_key: [-0.1, 1.0, 1.0],
                ..PostFxConfig::default()
            },
        ),
        (
            "tint_hi",
            PostFxConfig {
                tint_key: [1.0, 4.1, 1.0],
                ..PostFxConfig::default()
            },
        ),
    ];
    for (name, pfx) in bad_postfx {
        let err = pfx.validate().expect_err(name);
        assert_eq!(err.code, "E-RENDER", "{name}");
    }
}

#[test]
fn gated_ir_hash_preserves_baselines_distinguishes_every_pr4a_field_and_canonicalizes_zero() {
    let base = Frame {
        instances: vec![Instance::new(
            1,
            "skin",
            Primitive::sphere(0.5),
            Vec3::ZERO,
            Material::matte(0.8, 0.6, 0.5, 0.45),
        )],
        ..Frame::default()
    };
    let h_base = base.ir_hash().unwrap();

    // Negative zero in new fields must hash identically to +0.0.
    let mut neg_zero = base.clone();
    neg_zero.instances[0].material.sss_strength = -0.0;
    neg_zero.instances[0].material.fuzz_strength = -0.0;
    neg_zero.instances[0].material.fuzz_color = [-0.0, -0.0, -0.0];
    neg_zero.instances[0].material.micro_detail_strength = -0.0;
    neg_zero.post_fx.contact_ao.strength = 0.6;
    neg_zero.post_fx.contact_ao.bias = 0.05;
    assert_eq!(neg_zero.ir_hash().unwrap(), h_base);

    // Every PR 4a toggle must perturb ir_hash().
    let mut sss = base.clone();
    sss.instances[0].material = sss.instances[0].material.with_sss(0.8, 0.6);
    assert_ne!(sss.ir_hash().unwrap(), h_base);

    let mut fuzz = base.clone();
    fuzz.instances[0].material = fuzz.instances[0].material.with_fuzz([0.9, 0.8, 0.7], 0.5);
    assert_ne!(fuzz.ir_hash().unwrap(), h_base);

    let mut ao = base.clone();
    ao.post_fx.contact_ao.enabled = true;
    assert_ne!(ao.ir_hash().unwrap(), h_base);

    let mut ssgi = base.clone();
    ssgi.post_fx.ssgi.enabled = true;
    assert_ne!(ssgi.ir_hash().unwrap(), h_base);

    let mut dof = base.clone();
    dof.post_fx.dof.enabled = true;
    assert_ne!(dof.ir_hash().unwrap(), h_base);

    let mut aa = base.clone();
    aa.post_fx.spatial_aa.enabled = true;
    assert_ne!(aa.ir_hash().unwrap(), h_base);

    let mut tint = base.clone();
    tint.post_fx.tint_key = [1.2, 1.0, 0.85];
    assert_ne!(tint.ir_hash().unwrap(), h_base);

    let mut dither = base.clone();
    dither.post_fx.dither = true;
    assert_ne!(dither.ir_hash().unwrap(), h_base);

    // to_inspect_json surfaces the new fields cleanly.
    let inspect = sss.to_inspect_json(128, 96).unwrap();
    assert_eq!(inspect["instances"][0]["sss_strength"], f64::from(0.8_f32));
    assert_eq!(inspect["instances"][0]["sss_curvature"], f64::from(0.6_f32));
}
