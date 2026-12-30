use scrim_core::glam::Vec3;
use scrim_render::{
    BloomConfig, Frame, Instance, Material, OutlineConfig, PostFxConfig, Primitive, TextureData,
    TonemapMode,
};

#[test]
fn legacy_json_without_post_fx_deserializes_default_and_preserves_ir_hashes() {
    let mut base = Frame::default();
    base.instances.push(Instance::new(
        1,
        "box",
        Primitive::cube(0.5, 0.5, 0.5),
        Vec3::new(0.0, 0.5, 0.0),
        Material::matte(0.7, 0.3, 0.2, 0.6),
    ));
    let default_hash = base.ir_hash().expect("default frame hashes");

    // Default post_fx is omitted on the wire for byte-exact pre-PR-2 JSON compatibility.
    let json = serde_json::to_value(&base).expect("serialize frame");
    assert!(
        !json
            .as_object()
            .expect("frame JSON object")
            .contains_key("post_fx"),
        "default post_fx must be omitted from serialized Frame JSON"
    );
    let decoded: Frame = serde_json::from_value(json).expect("legacy JSON deserializes");
    assert_eq!(decoded.post_fx, PostFxConfig::default());
    assert!(decoded.post_fx.is_default());
    assert_eq!(decoded.ir_hash().unwrap(), default_hash);

    // Also ensure textured v1 and PBR v2 frames preserve exact digests when post_fx is default.
    let mut tex_frame = base.clone();
    tex_frame.textures.insert(
        1,
        TextureData::from_rgba_srgb(1, 1, [200, 120, 40, 255]).unwrap(),
    );
    tex_frame.instances[0].material.base_color_texture = Some(1);
    let tex_hash = tex_frame.ir_hash().unwrap();
    let tex_json = serde_json::to_value(&tex_frame).unwrap();
    assert!(!tex_json.as_object().unwrap().contains_key("post_fx"));
    let tex_decoded: Frame = serde_json::from_value(tex_json).unwrap();
    assert_eq!(tex_decoded.ir_hash().unwrap(), tex_hash);

    let mut pbr_frame = tex_frame.clone();
    pbr_frame.textures.insert(
        2,
        TextureData::from_rgba_linear(1, 1, [128, 128, 255, 255]).unwrap(),
    );
    pbr_frame.instances[0].material.normal_texture = Some(2);
    pbr_frame.instances[0].material.alpha_cutoff = Some(0.5);
    let pbr_hash = pbr_frame.ir_hash().unwrap();
    let pbr_json = serde_json::to_value(&pbr_frame).unwrap();
    assert!(!pbr_json.as_object().unwrap().contains_key("post_fx"));
    let pbr_decoded: Frame = serde_json::from_value(pbr_json).unwrap();
    assert_eq!(pbr_decoded.ir_hash().unwrap(), pbr_hash);
}

#[test]
fn post_fx_ir_hash_is_sensitive_to_every_field_and_canonicalizes_neg_zero() {
    let base = Frame::default();
    let base_hash = base.ir_hash().unwrap();

    // Negative zero in default-equivalent fields must not change hash or trigger postfx-v2 block.
    let mut neg_default = base.clone();
    neg_default.post_fx.outline.color = [-0.0, -0.0, -0.0];
    assert!(neg_default.post_fx.is_default());
    assert_eq!(neg_default.ir_hash().unwrap(), base_hash);

    let mut hdr = base.clone();
    hdr.post_fx.hdr_pipeline = true;
    let hdr_hash = hdr.ir_hash().unwrap();
    assert_ne!(hdr_hash, base_hash);

    // Every individual PostFxConfig field must alter ir_hash.
    type PostFxMutator = fn(&mut PostFxConfig);
    let mutations: [(&str, PostFxMutator); 14] = [
        ("tonemap_reinhard", |p| p.tonemap = TonemapMode::Reinhard),
        ("tonemap_agx", |p| p.tonemap = TonemapMode::AgX),
        ("exposure", |p| p.exposure = 1.5),
        ("depth_fog", |p| p.depth_fog = true),
        ("bloom_enabled", |p| p.bloom.enabled = true),
        ("bloom_threshold", |p| p.bloom.threshold = 1.5),
        ("bloom_soft_knee", |p| p.bloom.soft_knee = 0.2),
        ("bloom_intensity", |p| p.bloom.intensity = 0.8),
        ("bloom_mip_levels", |p| p.bloom.mip_levels = 3),
        ("bloom_spread", |p| p.bloom.spread = 2.0),
        ("outline_enabled", |p| p.outline.enabled = true),
        ("outline_color", |p| p.outline.color = [0.2, 0.1, 0.05]),
        ("outline_strength", |p| p.outline.strength = 0.4),
        ("outline_depth_threshold", |p| {
            p.outline.depth_threshold = 0.25
        }),
    ];
    let mut seen = std::collections::BTreeSet::new();
    seen.insert(base_hash.clone());
    seen.insert(hdr_hash.clone());
    for (name, mutate) in mutations {
        let mut f = hdr.clone();
        mutate(&mut f.post_fx);
        let h = f.ir_hash().unwrap_or_else(|e| panic!("{name} failed: {e}"));
        assert_ne!(h, hdr_hash, "{name} must change ir_hash");
        assert!(
            seen.insert(h),
            "{name} collided with another PostFxConfig hash"
        );
    }

    // Mutating only bloom.spread on an otherwise default Frame must mark post_fx non-default
    // and perturb ir_hash, while default spread=1.0 is omitted on the wire and round-trips cleanly.
    let mut spread_only = base.clone();
    spread_only.post_fx.bloom.spread = 1.75;
    assert!(!spread_only.post_fx.is_default());
    assert!(spread_only.post_fx.is_v2_default());
    assert_ne!(spread_only.ir_hash().unwrap(), base_hash);
    let spread_json = serde_json::to_value(&spread_only).unwrap();
    assert_eq!(spread_json["post_fx"]["bloom"]["spread"], 1.75);
    let spread_round: Frame = serde_json::from_value(spread_json).unwrap();
    assert_eq!(spread_round, spread_only);

    let legacy_bloom: BloomConfig = serde_json::from_str(
        r#"{"enabled":true,"threshold":1.0,"soft_knee":0.5,"intensity":0.4,"mip_levels":4}"#,
    )
    .expect("legacy BloomConfig JSON without spread deserializes");
    assert_eq!(legacy_bloom.spread, 1.0);
    let legacy_bloom_json = serde_json::to_value(legacy_bloom).unwrap();
    assert!(
        !legacy_bloom_json
            .as_object()
            .unwrap()
            .contains_key("spread"),
        "default bloom.spread=1.0 must be omitted on serialization"
    );

    // Negative zero in active post_fx fields must canonicalize identically to +0.0.
    let mut pos_zero = hdr.clone();
    pos_zero.post_fx.bloom.threshold = 0.0;
    pos_zero.post_fx.bloom.soft_knee = 0.0;
    pos_zero.post_fx.bloom.intensity = 0.0;
    pos_zero.post_fx.outline.color = [0.0, 0.0, 0.0];
    pos_zero.post_fx.outline.strength = 0.0;
    let mut neg_zero = hdr.clone();
    neg_zero.post_fx.bloom.threshold = -0.0;
    neg_zero.post_fx.bloom.soft_knee = -0.0;
    neg_zero.post_fx.bloom.intensity = -0.0;
    neg_zero.post_fx.outline.color = [-0.0, -0.0, -0.0];
    neg_zero.post_fx.outline.strength = -0.0;
    assert_eq!(pos_zero.ir_hash().unwrap(), neg_zero.ir_hash().unwrap());

    // Inspect JSON exposes post_fx fields cleanly with canonical `"agx"` tonemap spelling.
    let mut inspect_frame = hdr.clone();
    inspect_frame.post_fx.tonemap = TonemapMode::AgX;
    inspect_frame.post_fx.bloom.enabled = true;
    let inspect = inspect_frame.to_inspect_json(160, 90).unwrap();
    assert_eq!(inspect["post_fx"]["hdr_pipeline"], true);
    assert_eq!(inspect["post_fx"]["tonemap"], "agx");
    assert_eq!(inspect["post_fx"]["bloom"]["enabled"], true);

    // Verify canonical `"agx"` wire spelling and strict `deny_unknown_fields` on config structs.
    let parsed_agx: TonemapMode = serde_json::from_str("\"agx\"").expect("agx deserializes");
    assert_eq!(parsed_agx, TonemapMode::AgX);
    assert_eq!(serde_json::to_string(&TonemapMode::AgX).unwrap(), "\"agx\"");
    assert!(serde_json::from_str::<TonemapMode>("\"ag_x\"").is_err());
    assert!(serde_json::from_str::<PostFxConfig>(r#"{"hdr": true}"#).is_err());
    assert!(serde_json::from_str::<BloomConfig>(r#"{"radius": 2.0}"#).is_err());
    assert!(serde_json::from_str::<OutlineConfig>(r#"{"width": 1.0}"#).is_err());
}

#[test]
fn post_fx_validation_rejects_invalid_configs_and_accepts_bounds() {
    let invalid_cases: Vec<(&str, PostFxConfig)> = vec![
        (
            "exposure_zero",
            PostFxConfig {
                exposure: 0.0,
                ..Default::default()
            },
        ),
        (
            "exposure_neg",
            PostFxConfig {
                exposure: -0.5,
                ..Default::default()
            },
        ),
        (
            "exposure_high",
            PostFxConfig {
                exposure: 64.01,
                ..Default::default()
            },
        ),
        (
            "exposure_nan",
            PostFxConfig {
                exposure: f32::NAN,
                ..Default::default()
            },
        ),
        (
            "exposure_inf",
            PostFxConfig {
                exposure: f32::INFINITY,
                ..Default::default()
            },
        ),
        (
            "exposure_neg_inf",
            PostFxConfig {
                exposure: f32::NEG_INFINITY,
                ..Default::default()
            },
        ),
        (
            "bloom_threshold_neg",
            PostFxConfig {
                bloom: BloomConfig {
                    threshold: -0.01,
                    ..Default::default()
                },
                ..Default::default()
            },
        ),
        (
            "bloom_threshold_above_f16_max",
            PostFxConfig {
                bloom: BloomConfig {
                    threshold: 65504.5,
                    ..Default::default()
                },
                ..Default::default()
            },
        ),
        (
            "bloom_threshold_huge_overflow",
            PostFxConfig {
                bloom: BloomConfig {
                    threshold: 3e38,
                    ..Default::default()
                },
                ..Default::default()
            },
        ),
        (
            "bloom_threshold_nan",
            PostFxConfig {
                bloom: BloomConfig {
                    threshold: f32::NAN,
                    ..Default::default()
                },
                ..Default::default()
            },
        ),
        (
            "bloom_threshold_inf",
            PostFxConfig {
                bloom: BloomConfig {
                    threshold: f32::INFINITY,
                    ..Default::default()
                },
                ..Default::default()
            },
        ),
        (
            "bloom_threshold_neg_inf",
            PostFxConfig {
                bloom: BloomConfig {
                    threshold: f32::NEG_INFINITY,
                    ..Default::default()
                },
                ..Default::default()
            },
        ),
        (
            "bloom_soft_knee_neg",
            PostFxConfig {
                bloom: BloomConfig {
                    soft_knee: -0.01,
                    ..Default::default()
                },
                ..Default::default()
            },
        ),
        (
            "bloom_soft_knee_high",
            PostFxConfig {
                bloom: BloomConfig {
                    soft_knee: 1.01,
                    ..Default::default()
                },
                ..Default::default()
            },
        ),
        (
            "bloom_soft_knee_nan",
            PostFxConfig {
                bloom: BloomConfig {
                    soft_knee: f32::NAN,
                    ..Default::default()
                },
                ..Default::default()
            },
        ),
        (
            "bloom_soft_knee_neg_inf",
            PostFxConfig {
                bloom: BloomConfig {
                    soft_knee: f32::NEG_INFINITY,
                    ..Default::default()
                },
                ..Default::default()
            },
        ),
        (
            "bloom_intensity_neg",
            PostFxConfig {
                bloom: BloomConfig {
                    intensity: -0.01,
                    ..Default::default()
                },
                ..Default::default()
            },
        ),
        (
            "bloom_intensity_high",
            PostFxConfig {
                bloom: BloomConfig {
                    intensity: 4.01,
                    ..Default::default()
                },
                ..Default::default()
            },
        ),
        (
            "bloom_intensity_nan",
            PostFxConfig {
                bloom: BloomConfig {
                    intensity: f32::NAN,
                    ..Default::default()
                },
                ..Default::default()
            },
        ),
        (
            "bloom_intensity_neg_inf",
            PostFxConfig {
                bloom: BloomConfig {
                    intensity: f32::NEG_INFINITY,
                    ..Default::default()
                },
                ..Default::default()
            },
        ),
        (
            "bloom_mip_levels_zero",
            PostFxConfig {
                bloom: BloomConfig {
                    mip_levels: 0,
                    ..Default::default()
                },
                ..Default::default()
            },
        ),
        (
            "bloom_mip_levels_six",
            PostFxConfig {
                bloom: BloomConfig {
                    mip_levels: 6,
                    ..Default::default()
                },
                ..Default::default()
            },
        ),
        (
            "bloom_spread_zero",
            PostFxConfig {
                bloom: BloomConfig {
                    spread: 0.0,
                    ..Default::default()
                },
                ..Default::default()
            },
        ),
        (
            "bloom_spread_below_min",
            PostFxConfig {
                bloom: BloomConfig {
                    spread: 0.24,
                    ..Default::default()
                },
                ..Default::default()
            },
        ),
        (
            "bloom_spread_above_max",
            PostFxConfig {
                bloom: BloomConfig {
                    spread: 4.01,
                    ..Default::default()
                },
                ..Default::default()
            },
        ),
        (
            "bloom_spread_nan",
            PostFxConfig {
                bloom: BloomConfig {
                    spread: f32::NAN,
                    ..Default::default()
                },
                ..Default::default()
            },
        ),
        (
            "bloom_spread_inf",
            PostFxConfig {
                bloom: BloomConfig {
                    spread: f32::INFINITY,
                    ..Default::default()
                },
                ..Default::default()
            },
        ),
        (
            "bloom_spread_neg_inf",
            PostFxConfig {
                bloom: BloomConfig {
                    spread: f32::NEG_INFINITY,
                    ..Default::default()
                },
                ..Default::default()
            },
        ),
        (
            "outline_color_neg",
            PostFxConfig {
                outline: OutlineConfig {
                    color: [-0.01, 0.0, 0.0],
                    ..Default::default()
                },
                ..Default::default()
            },
        ),
        (
            "outline_color_nan",
            PostFxConfig {
                outline: OutlineConfig {
                    color: [0.0, f32::NAN, 0.0],
                    ..Default::default()
                },
                ..Default::default()
            },
        ),
        (
            "outline_color_inf",
            PostFxConfig {
                outline: OutlineConfig {
                    color: [0.0, 0.0, f32::INFINITY],
                    ..Default::default()
                },
                ..Default::default()
            },
        ),
        (
            "outline_strength_neg",
            PostFxConfig {
                outline: OutlineConfig {
                    strength: -0.01,
                    ..Default::default()
                },
                ..Default::default()
            },
        ),
        (
            "outline_strength_high",
            PostFxConfig {
                outline: OutlineConfig {
                    strength: 1.01,
                    ..Default::default()
                },
                ..Default::default()
            },
        ),
        (
            "outline_strength_nan",
            PostFxConfig {
                outline: OutlineConfig {
                    strength: f32::NAN,
                    ..Default::default()
                },
                ..Default::default()
            },
        ),
        (
            "outline_depth_threshold_zero",
            PostFxConfig {
                outline: OutlineConfig {
                    depth_threshold: 0.0,
                    ..Default::default()
                },
                ..Default::default()
            },
        ),
        (
            "outline_depth_threshold_subnormal",
            PostFxConfig {
                outline: OutlineConfig {
                    depth_threshold: 1e-40,
                    ..Default::default()
                },
                ..Default::default()
            },
        ),
        (
            "outline_depth_threshold_below_min",
            PostFxConfig {
                outline: OutlineConfig {
                    depth_threshold: 5e-5,
                    ..Default::default()
                },
                ..Default::default()
            },
        ),
        (
            "outline_depth_threshold_neg",
            PostFxConfig {
                outline: OutlineConfig {
                    depth_threshold: -0.1,
                    ..Default::default()
                },
                ..Default::default()
            },
        ),
        (
            "outline_depth_threshold_high",
            PostFxConfig {
                outline: OutlineConfig {
                    depth_threshold: 10.01,
                    ..Default::default()
                },
                ..Default::default()
            },
        ),
        (
            "outline_depth_threshold_nan",
            PostFxConfig {
                outline: OutlineConfig {
                    depth_threshold: f32::NAN,
                    ..Default::default()
                },
                ..Default::default()
            },
        ),
        (
            "outline_depth_threshold_inf",
            PostFxConfig {
                outline: OutlineConfig {
                    depth_threshold: f32::INFINITY,
                    ..Default::default()
                },
                ..Default::default()
            },
        ),
        (
            "outline_depth_threshold_neg_inf",
            PostFxConfig {
                outline: OutlineConfig {
                    depth_threshold: f32::NEG_INFINITY,
                    ..Default::default()
                },
                ..Default::default()
            },
        ),
    ];

    for (name, cfg) in invalid_cases {
        let f = Frame {
            post_fx: cfg,
            ..Frame::default()
        };
        let err = f
            .validate()
            .expect_err(&format!("{name} must be rejected by Frame::validate()"));
        assert_eq!(err.code, "E-RENDER", "{name} must return E-RENDER");
    }

    // Extreme valid bounds must pass.
    let valid_low = Frame {
        post_fx: PostFxConfig {
            hdr_pipeline: true,
            tonemap: TonemapMode::Reinhard,
            exposure: 1e-4,
            depth_fog: true,
            bloom: BloomConfig {
                enabled: true,
                threshold: 0.0,
                soft_knee: 0.0,
                intensity: 0.0,
                mip_levels: 1,
                spread: 0.25,
            },
            outline: OutlineConfig {
                enabled: true,
                color: [0.0, 0.0, 0.0],
                strength: 0.0,
                depth_threshold: 1e-4,
            },
            ..PostFxConfig::default()
        },
        ..Frame::default()
    };
    valid_low.validate().expect("valid lower bounds pass");

    let valid_high = Frame {
        post_fx: PostFxConfig {
            hdr_pipeline: true,
            tonemap: TonemapMode::AgX,
            exposure: 64.0,
            depth_fog: false,
            bloom: BloomConfig {
                enabled: true,
                threshold: 65504.0,
                soft_knee: 1.0,
                intensity: 4.0,
                mip_levels: 5,
                spread: 4.0,
            },
            outline: OutlineConfig {
                enabled: true,
                color: [10.0, 5.0, 0.0],
                strength: 1.0,
                depth_threshold: 10.0,
            },
            ..PostFxConfig::default()
        },
        ..Frame::default()
    };
    valid_high.validate().expect("valid upper bounds pass");
}

#[test]
fn post_fx_msaa_samples_validation_serde_and_gated_ir_hash() {
    let base = Frame::default();
    assert_eq!(base.post_fx.msaa_samples, 1);
    assert!(base.post_fx.is_default());
    let base_hash = base.ir_hash().expect("default frame hashes");

    // Explicit msaa_samples = 1 preserves bit-identical ir_hash and omits msaa_samples on wire.
    let mut explicit_1x = base.clone();
    explicit_1x.post_fx.hdr_pipeline = true;
    explicit_1x.post_fx.msaa_samples = 1;
    let hdr_1x_hash = explicit_1x.ir_hash().expect("hdr 1x hash");
    let hdr_json = serde_json::to_value(&explicit_1x).expect("serialize hdr 1x");
    assert!(
        !hdr_json["post_fx"]
            .as_object()
            .expect("post_fx object")
            .contains_key("msaa_samples"),
        "default msaa_samples=1 must be omitted from serialized PostFxConfig JSON"
    );
    let legacy_post_fx: PostFxConfig = serde_json::from_str(
        r#"{"hdr_pipeline":true,"tonemap":"agx","exposure":1.0,"bloom":{"enabled":false,"threshold":1.0,"soft_knee":0.5,"intensity":0.25,"mip_levels":4},"outline":{"enabled":false,"color":[0.0,0.0,0.0],"strength":0.85,"depth_threshold":0.08},"depth_fog":false}"#,
    )
    .expect("legacy PostFxConfig JSON without msaa_samples deserializes");
    assert_eq!(legacy_post_fx.msaa_samples, 1);
    let legacy_post_fx_json = serde_json::to_value(legacy_post_fx).unwrap();
    assert!(
        !legacy_post_fx_json
            .as_object()
            .unwrap()
            .contains_key("msaa_samples"),
        "deserialized default msaa_samples=1 must stay omitted on re-serialization"
    );

    // Explicit default SDR Frame with msaa_samples = 1 matches default hash bit-for-bit.
    let mut sdr_1x = base.clone();
    sdr_1x.post_fx.msaa_samples = 1;
    assert_eq!(sdr_1x.ir_hash().unwrap(), base_hash);

    // Valid values 1 and 4 pass validation; 4 changes ir_hash and serializes explicitly.
    let mut sdr_4x = base.clone();
    sdr_4x.post_fx.msaa_samples = 4;
    assert!(!sdr_4x.post_fx.is_default());
    sdr_4x.validate().expect("SDR msaa_samples=4 passes");
    let sdr_4x_hash = sdr_4x.ir_hash().expect("SDR 4x hash");
    assert_ne!(sdr_4x_hash, base_hash);
    let sdr_4x_json = serde_json::to_value(&sdr_4x).expect("serialize SDR 4x");
    assert_eq!(sdr_4x_json["post_fx"]["msaa_samples"], 4);
    let decoded_4x: Frame = serde_json::from_value(sdr_4x_json).expect("deserialize SDR 4x");
    assert_eq!(decoded_4x, sdr_4x);
    assert_eq!(decoded_4x.ir_hash().unwrap(), sdr_4x_hash);

    let mut hdr_4x = explicit_1x.clone();
    hdr_4x.post_fx.msaa_samples = 4;
    hdr_4x.validate().expect("HDR msaa_samples=4 passes");
    assert_ne!(hdr_4x.ir_hash().unwrap(), hdr_1x_hash);

    // Invalid sample counts fail Frame::validate() with E-RENDER.
    for bad in [0_u32, 2, 3, 8] {
        let mut f = base.clone();
        f.post_fx.msaa_samples = bad;
        let err = f
            .validate()
            .expect_err(&format!("msaa_samples={bad} must be rejected"));
        assert_eq!(
            err.code, "E-RENDER",
            "msaa_samples={bad} must return E-RENDER"
        );
    }
}
