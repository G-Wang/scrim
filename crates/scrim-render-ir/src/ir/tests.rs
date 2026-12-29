use super::*;
use crate::mesh::{Aabb, MeshData};
use scrim_core::Value;
use scrim_core::glam::Vec3;

#[test]
fn fixed_sun_bounds_are_optional_inspectable_and_hashed() {
    let mut f = Frame::default();
    let automatic = f.ir_hash().unwrap();
    let legacy = serde_json::to_value(&f).unwrap();
    assert!(legacy["sun"].get("shadow_bounds").is_none());
    let old: Frame = serde_json::from_value(legacy).unwrap();
    assert_eq!(old.sun.shadow_bounds, None);
    assert_eq!(old.ir_hash().unwrap(), automatic);
    let bounds = Aabb {
        min: Vec3::new(-5.0, -1.0, -5.0),
        max: Vec3::new(11.0, 4.0, 5.0),
    };
    f.sun = f.sun.with_shadow_bounds(bounds);
    let fixed = f.ir_hash().unwrap();
    assert_ne!(fixed, automatic);
    let mut signed = f.clone();
    signed.sun.shadow_bounds.as_mut().unwrap().min.y = -0.;
    let neg = PreparedFrame::prepare(&signed).unwrap().ir_hash();
    signed.sun.shadow_bounds.as_mut().unwrap().min.y = 0.;
    assert_eq!(neg, signed.ir_hash().unwrap());
    let json = f.to_inspect_json(320, 200).unwrap();
    assert_eq!(
        json["sun"]["shadow_bounds"],
        serde_json::to_value(bounds).unwrap()
    );
    let stored: Frame = serde_json::from_slice(&serde_json::to_vec(&f).unwrap()).unwrap();
    assert_eq!(stored.sun.shadow_bounds, Some(bounds));
    assert_eq!(stored.ir_hash().unwrap(), fixed);
    for axis in 0..3 {
        for min in [false, true] {
            let mut moved = bounds;
            if min {
                moved.min[axis] -= 0.25;
            } else {
                moved.max[axis] += 0.25;
            }
            f.sun.shadow_bounds = Some(moved);
            assert_ne!(f.ir_hash().unwrap(), fixed);
        }
    }
    f.sun.shadow_bounds = None;
    assert_eq!(f.ir_hash().unwrap(), automatic);
}

#[test]
fn invalid_fixed_sun_bounds_fail_in_ir_even_if_shadows_are_off() {
    let mut f = Frame::default();
    f.sun.casts_shadow = false;
    for axis in 0..3 {
        for (lo, hi) in [
            (f32::NAN, 1.0),
            (0.0, f32::NAN),
            (f32::NEG_INFINITY, 1.0),
            (0.0, f32::INFINITY),
            (1.0, 0.0),
            (-0.0, 0.0),
            (f32::MAX * 0.75, f32::MAX),
            (-f32::MAX, f32::MAX),
            (-1.0e20, 1.0e20),
        ] {
            let mut bounds = Aabb {
                min: Vec3::ZERO,
                max: Vec3::ONE,
            };
            bounds.min[axis] = lo;
            bounds.max[axis] = hi;
            f.sun.shadow_bounds = Some(bounds);
            let error = f.validate().unwrap_err();
            assert_eq!(error.code, "E-RENDER");
            assert!(error.message.contains("sun.shadow_bounds"));
            assert!(f.ir_hash().is_err());
        }
    }
}

#[test]
fn sun_shadow_bias_hash_serde_and_validation_rules() {
    let mut f = Frame::default();
    let baseline = f.ir_hash().unwrap();
    let baseline_json = serde_json::to_string(&f).unwrap();
    assert!(
        !baseline_json.contains("shadow_bias"),
        "default frame JSON must omit shadow_bias"
    );

    let texel = DirectionalShadowBias::texel_default();
    f.sun = f.sun.with_shadow_bias(texel);
    let h_texel = f.ir_hash().unwrap();
    assert_ne!(h_texel, baseline);

    // Round-trip JSON + inspect JSON exposure.
    let decoded: Frame = serde_json::from_slice(&serde_json::to_vec(&f).unwrap()).unwrap();
    assert_eq!(decoded.sun.shadow_bias, Some(texel));
    assert_eq!(decoded.ir_hash().unwrap(), h_texel);
    let inspect = f.to_inspect_json(320, 200).unwrap();
    assert_eq!(
        inspect["sun"]["shadow_bias"],
        serde_json::to_value(texel).unwrap()
    );

    // Fixed mode hashes distinctly from TexelScaled even for identical floats, and -0.0 canonicalizes.
    let mut a = Frame::default();
    a.sun.shadow_bias = Some(DirectionalShadowBias::texel_scaled(-0.0, 0.0));
    let mut b = Frame::default();
    b.sun.shadow_bias = Some(DirectionalShadowBias::texel_scaled(0.0, -0.0));
    assert_eq!(a.ir_hash().unwrap(), b.ir_hash().unwrap());
    let mut c = Frame::default();
    c.sun.shadow_bias = Some(DirectionalShadowBias::fixed(0.0, 0.0));
    assert_ne!(a.ir_hash().unwrap(), c.ir_hash().unwrap());

    // Resetting back to None restores exact baseline hash.
    f.sun.shadow_bias = None;
    assert_eq!(f.ir_hash().unwrap(), baseline);

    // Reject invalid bias parameters even when casts_shadow == false.
    let invalid_cases = [
        DirectionalShadowBias::texel_scaled(-0.1, 1.0),
        DirectionalShadowBias::texel_scaled(16.1, 1.0),
        DirectionalShadowBias::texel_scaled(f32::NAN, 1.0),
        DirectionalShadowBias::texel_scaled(1.0, -0.01),
        DirectionalShadowBias::texel_scaled(1.0, 16.5),
        DirectionalShadowBias::texel_scaled(1.0, f32::INFINITY),
        DirectionalShadowBias::fixed(-0.001, 0.001),
        DirectionalShadowBias::fixed(10.5, 0.001),
        DirectionalShadowBias::fixed(f32::NAN, 0.001),
        DirectionalShadowBias::fixed(0.01, -0.0001),
        DirectionalShadowBias::fixed(0.01, 0.11),
        DirectionalShadowBias::fixed(0.01, f32::INFINITY),
    ];
    let mut bad = Frame::default();
    bad.sun.casts_shadow = false;
    for (idx, bias) in invalid_cases.into_iter().enumerate() {
        bad.sun.shadow_bias = Some(bias);
        let err = bad
            .validate()
            .expect_err(&format!("invalid shadow_bias case {idx} must fail"));
        assert_eq!(err.code, "E-RENDER");
        assert!(err.message.contains("sun.shadow_bias"), "{err}");
        assert!(bad.ir_hash().is_err());
    }
}

#[test]
fn prepared_bounds_handle_unused_meshes_and_world_overflow() {
    let mut frame = Frame::default();
    frame
        .custom_meshes
        .insert("box".into(), crate::mesh::build_cube(Vec3::splat(2.)));
    let empty = PreparedFrame::prepare(&frame).unwrap();
    assert!(empty.custom_bounds.is_empty());
    assert_eq!(empty.scene_aabb().unwrap(), frame.scene_aabb().unwrap());
    assert_eq!(
        empty.to_inspect_json(100, 100).unwrap()["ir_hash"],
        empty.ir_hash()
    );
    let mut inst = Instance::new(
        1,
        "wide",
        Primitive::Custom("box".into()),
        Vec3::ZERO,
        Material::default(),
    );
    inst.scale.x = f32::MAX;
    frame.instances.push(inst);
    let wide = PreparedFrame::prepare(&frame).unwrap();
    assert_eq!(wide.custom_bounds.len(), 1);
    assert!(wide.scene_aabb().is_err());
    let overflow = frame
        .instance_world_aabb(&frame.instances[0])
        .unwrap_err()
        .message;
    assert!(overflow.contains("world_aabb overflowed"));
    assert_eq!(
        wide.project_instances(100, 100).unwrap_err().message,
        overflow
    );
    assert_eq!(
        wide.to_inspect_json(100, 100).unwrap_err().message,
        overflow
    );
    assert!(frame.scene_aabb().is_err());
    // The geometry-only query keeps its original validation surface.
    frame.instances[0].scale = Vec3::ONE;
    frame.camera.eye = frame.camera.target;
    assert!(PreparedFrame::prepare(&frame).is_err());
    assert!(frame.scene_aabb().is_ok());
}

#[test]
fn srgb_to_linear_handles_boundaries_neg_zero_and_invalid_inputs() {
    assert_eq!(srgb_to_linear_channel(0.0).to_bits(), 0.0_f32.to_bits());
    assert_eq!(srgb_to_linear_channel(-0.0).to_bits(), 0.0_f32.to_bits());
    assert_eq!(srgb_to_linear_channel(1.0), 1.0);

    // IEC 61966-2-1 linear/power piecewise continuity around 0.04045.
    let lo = srgb_to_linear_channel(0.04045);
    let hi = srgb_to_linear_channel(0.04046);
    assert!((lo - (0.04045 / 12.92)).abs() < 1e-7);
    assert!(hi > lo && (hi - lo) < 1e-4, "lo={lo} hi={hi}");

    // Invalid values pass through unchanged so Material::validate rejects them.
    assert_eq!(srgb_to_linear_channel(-0.01), -0.01);
    assert_eq!(srgb_to_linear_channel(1.01), 1.01);
    assert!(srgb_to_linear_channel(f32::NAN).is_nan());
    assert!(srgb_to_linear_channel(f32::from_bits(0x7f80_0001)).is_nan());
    assert_eq!(srgb_to_linear_channel(f32::INFINITY), f32::INFINITY);
    assert_eq!(srgb_to_linear_channel(f32::NEG_INFINITY), f32::NEG_INFINITY);

    // Bit-exact repeatability.
    assert_eq!(
        Material::matte_srgb(0.92, 0.34, 0.14, 0.38),
        Material::matte_srgb(0.92, 0.34, 0.14, 0.38)
    );
    assert_eq!(
        Material::metal_srgb(0.80, 0.85, 0.92, 0.22),
        Material::metal_srgb(0.80, 0.85, 0.92, 0.22)
    );
}

#[test]
fn transparent_background_ir_serde_hash_inspect_and_hdr_rejection() {
    let default_env = Environment::default();
    assert!(!default_env.transparent_background);
    let json_default = serde_json::to_value(&default_env).unwrap();
    assert!(json_default.get("transparent_background").is_none());

    let legacy: Environment = serde_json::from_str(
        r#"{"sky_top":[0.1,0.2,0.3],"sky_horizon":[0.4,0.5,0.6],"ground_color":[0.1,0.1,0.1],"ambient_intensity":0.3,"fog_color":[0.2,0.2,0.2],"fog_density":0.01}"#,
    )
    .unwrap();
    assert!(!legacy.transparent_background);

    let f_opaque = Frame::default();
    let mut f_trans = Frame::default();
    f_trans.environment = f_trans.environment.with_transparent_background(true);
    assert_ne!(f_opaque.ir_hash().unwrap(), f_trans.ir_hash().unwrap());
    assert_eq!(
        f_opaque.to_inspect_json(64, 64).unwrap()["environment"]["transparent_background"],
        false
    );
    assert_eq!(
        f_trans.to_inspect_json(64, 64).unwrap()["environment"]["transparent_background"],
        true
    );

    let mut f_invalid = f_trans;
    f_invalid.post_fx.hdr_pipeline = true;
    let err = f_invalid.validate().unwrap_err();
    assert_eq!(err.code, "E-RENDER");
    assert!(err.message.contains("transparent_background"));
    assert_eq!(f_invalid.ir_hash().unwrap_err().code, "E-RENDER");
}

#[cfg(test)]
mod highlight_ir_tests {
    use super::*;
    use crate::mesh::skin::SkinInfluence;
    use scrim_core::glam::Mat4;
    use serde_json::json;

    fn cue() -> OccludedHighlightConfig {
        OccludedHighlightConfig {
            ids: vec![4, 5],
            color: [0.1, 0.4, 0.9],
            opacity: 0.6,
            depth_threshold: 0.01,
        }
    }

    #[test]
    fn highlight_is_opt_in_inspectable_and_hashed_only_when_present() {
        let mut frame = Frame::default();
        let original = frame.ir_hash().unwrap();
        assert!(
            frame
                .to_inspect_json(90, 75)
                .unwrap()
                .get("occluded_highlight")
                .is_none()
        );
        let json = serde_json::to_value(&frame).unwrap();
        assert!(json.get("occluded_highlight").is_none());
        let old: Frame = serde_json::from_value(json).unwrap();
        assert_eq!(old.occluded_highlight, None);
        assert_eq!(old.ir_hash().unwrap(), original);
        frame.occluded_highlight = Some(cue());
        let hash = frame.ir_hash().unwrap();
        assert_ne!(hash, original);
        let copy: Frame = serde_json::from_slice(&serde_json::to_vec(&frame).unwrap()).unwrap();
        assert_eq!(copy, frame);
        assert_eq!(
            copy.to_inspect_json(90, 75).unwrap()["occluded_highlight"],
            serde_json::to_value(cue()).unwrap()
        );
        for c in [
            OccludedHighlightConfig {
                ids: vec![5],
                ..cue()
            },
            OccludedHighlightConfig {
                color: [0.1, 0.5, 0.9],
                ..cue()
            },
            OccludedHighlightConfig {
                opacity: 0.7,
                ..cue()
            },
            OccludedHighlightConfig {
                depth_threshold: 0.0,
                ..cue()
            },
        ] {
            frame.occluded_highlight = Some(c);
            assert_ne!(frame.ir_hash().unwrap(), hash);
        }
        let zero = frame.ir_hash().unwrap();
        frame.occluded_highlight.as_mut().unwrap().depth_threshold = -0.;
        assert_eq!(frame.ir_hash().unwrap(), zero);
        frame.occluded_highlight = None;
        assert_eq!(frame.ir_hash().unwrap(), original);
    }

    #[test]
    fn highlight_rejects_invalid_values_even_on_an_empty_frame() {
        let mut f = Frame {
            occluded_highlight: Some(OccludedHighlightConfig {
                ids: (0..64).collect(),
                ..cue()
            }),
            ..Frame::default()
        };
        f.validate().unwrap();
        for ids in [vec![], vec![2, 1, 2], (0..65).collect()] {
            f.occluded_highlight = Some(OccludedHighlightConfig { ids, ..cue() });
            assert_eq!(PreparedFrame::prepare(&f).err().unwrap().code, "E-RENDER");
        }
        assert!(serde_json::from_slice::<Frame>(&serde_json::to_vec(&f).unwrap()).is_err());
        for n in [-0.01, f32::INFINITY, f32::NEG_INFINITY, f32::NAN, 1.01] {
            for c in [
                OccludedHighlightConfig {
                    color: [1., n, 0.],
                    ..cue()
                },
                OccludedHighlightConfig {
                    opacity: n,
                    ..cue()
                },
            ] {
                f.occluded_highlight = Some(c);
                assert_eq!(f.validate().unwrap_err().code, "E-RENDER");
            }
            f.occluded_highlight = Some(OccludedHighlightConfig {
                depth_threshold: n,
                ..cue()
            });
            assert_eq!(f.ir_hash().is_ok(), n.is_finite() && n >= 0.);
        }
    }

    #[test]
    fn prepared_mesh_and_prepared_frame_hash_caching_contract() {
        use crate::mesh::build_cube;

        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<PreparedFrame<'_>>();
        assert_send_sync::<PreparedMesh>();

        // 1. PreparedMesh::new rejects invalid meshes with E-RENDER.
        let empty = MeshData {
            vertices: vec![],
            indices: vec![],
        };
        assert_eq!(PreparedMesh::new(empty).unwrap_err().code, "E-RENDER");

        let mut bad_idx = build_cube(Vec3::splat(0.5));
        bad_idx.indices[0] = 9999;
        assert_eq!(PreparedMesh::new(bad_idx).unwrap_err().code, "E-RENDER");

        let mut zero_norm = build_cube(Vec3::splat(0.5));
        zero_norm.vertices[0].normal = [0.0, 0.0, 0.0];
        assert_eq!(PreparedMesh::new(zero_norm).unwrap_err().code, "E-RENDER");

        // 2. Accessors, PartialEq (-0.0 vs +0.0), content_hash vs ir_content_hash, and Arc sharing.
        let cube = build_cube(Vec3::splat(0.5));
        let pm1 = PreparedMesh::new(cube.clone()).unwrap();
        let pm2 = PreparedMesh::new(cube.clone()).unwrap();
        assert_eq!(pm1, pm1.clone());
        assert_eq!(pm1, pm2);
        assert_eq!(pm1.vertex_count(), cube.vertices.len());
        assert_eq!(pm1.index_count(), cube.indices.len());
        assert_eq!(pm1.byte_size(), cube.raw_byte_size());
        assert_eq!(pm1.local_aabb(), cube.local_aabb().unwrap());
        assert_eq!(pm1.content_hash(), cube.content_hash());

        let mut neg_zero_cube = cube.clone();
        neg_zero_cube.vertices[0].position[0] = -0.0;
        let mut pos_zero_cube = cube.clone();
        pos_zero_cube.vertices[0].position[0] = 0.0;
        let pm_neg = PreparedMesh::new(neg_zero_cube).unwrap();
        let pm_pos = PreparedMesh::new(pos_zero_cube).unwrap();
        // PartialEq and ir_content_hash follow canonical IEEE-754 equality (-0.0 == +0.0),
        // while raw GPU content_hash distinguishes exact vertex bytes.
        assert_eq!(pm_neg, pm_pos);
        assert_eq!(pm_neg.ir_content_hash(), pm_pos.ir_content_hash());
        assert_ne!(pm_neg.content_hash(), pm_pos.content_hash());

        // 3. Serde round-trip omits hashes/bounds, rejects forged fields and invalid meshes.
        let pm_json = serde_json::to_string(&pm1).unwrap();
        assert!(!pm_json.contains("content_hash"));
        assert!(!pm_json.contains("local_aabb"));
        let pm_rt: PreparedMesh = serde_json::from_str(&pm_json).unwrap();
        assert_eq!(pm_rt, pm1);
        assert_eq!(pm_rt.content_hash(), pm1.content_hash());

        let forged = format!(r#"{{"content_hash":[0,0],{}"#, &pm_json[1..]);
        assert!(serde_json::from_str::<PreparedMesh>(&forged).is_err());

        // Duplicate JSON keys in Frame::prepared_meshes are rejected at deserialize time.
        let dup_json = format!(r#"{{"a":{pm_json},"a":{pm_json}}}"#);
        let frame_json: Value = serde_json::to_value(Frame::default()).unwrap();
        assert!(frame_json.get("prepared_meshes").is_none());
        let dup_frame_str = format!(
            r#"{{"prepared_meshes":{dup_json},{}"#,
            &serde_json::to_string(&frame_json).unwrap()[1..]
        );
        assert!(serde_json::from_str::<Frame>(&dup_frame_str).is_err());

        // 4. Frame validation: duplicate key across custom_meshes & prepared_meshes, empty key,
        //    combined MAX_CUSTOM_MESHES cap, and O(1) UV magnitude check.
        let mut f = Frame::default();
        let baseline_hash = f.ir_hash().unwrap();
        f.custom_meshes.insert("dup".into(), cube.clone());
        f.prepared_meshes.insert("dup".into(), pm1.clone());
        assert_eq!(f.validate().unwrap_err().code, "E-RENDER");

        let mut f_empty_key = Frame::default();
        f_empty_key
            .prepared_meshes
            .insert("   ".into(), pm1.clone());
        assert_eq!(f_empty_key.validate().unwrap_err().code, "E-RENDER");

        let mut f_cap = Frame::default();
        for i in 0..MAX_CUSTOM_MESHES {
            f_cap.prepared_meshes.insert(format!("p{i}"), pm1.clone());
        }
        f_cap.custom_meshes.insert("overflow".into(), cube.clone());
        assert_eq!(f_cap.validate().unwrap_err().code, "E-RENDER");

        // O(1) UV bounds rejection on textured PreparedMesh.
        let mut bad_uv_mesh = cube.clone();
        bad_uv_mesh.vertices[0].uv[0] = MAX_UV_MAGNITUDE + 1.0;
        let bad_uv_pm = PreparedMesh::new(bad_uv_mesh).unwrap();
        let mut f_uv = Frame::default();
        f_uv.textures.insert(
            1,
            TextureData::from_rgba_srgb(1, 1, vec![255, 255, 255, 255]).unwrap(),
        );
        f_uv.prepared_meshes.insert("bad_uv".into(), bad_uv_pm);
        f_uv.instances.push(Instance::new(
            1,
            "bad_uv",
            Primitive::Custom("bad_uv".into()),
            Vec3::ZERO,
            Material {
                base_color_texture: Some(1),
                ..Material::default()
            },
        ));
        assert_eq!(f_uv.validate().unwrap_err().code, "E-RENDER");

        // 5. Gated ir_hash & combined inspect custom_mesh_count + canonical -0.0 == +0.0.
        assert_eq!(Frame::default().ir_hash().unwrap(), baseline_hash);
        let mut f_pm_neg = Frame::default();
        f_pm_neg.prepared_meshes.insert("room".into(), pm_neg);
        f_pm_neg.instances.push(Instance::new(
            1,
            "room",
            Primitive::Custom("room".into()),
            Vec3::ZERO,
            Material::default(),
        ));
        let mut f_pm_pos = f_pm_neg.clone();
        f_pm_pos.prepared_meshes.insert("room".into(), pm_pos);
        let h_neg = f_pm_neg.ir_hash().unwrap();
        let h_pos = f_pm_pos.ir_hash().unwrap();
        assert_eq!(h_neg, h_pos);
        assert_ne!(h_neg, baseline_hash);

        let inspect = f_pm_neg.to_inspect_json(64, 64).unwrap();
        assert_eq!(inspect["custom_mesh_count"], json!(1));
        assert_eq!(inspect["ir_hash"], json!(h_neg));

        // 6. PreparedFrame lazy hash caching: first raw lookup hashes exact bytes, repeat hashes 0;
        //    PreparedMesh lookup hashes 0 on the very first call; skinned raw mesh caches too.
        let mut f_mix = Frame::default();
        f_mix.custom_meshes.insert("raw".into(), cube.clone());
        f_mix.custom_meshes.insert("sk".into(), cube.clone());
        f_mix.prepared_meshes.insert("prep".into(), pm1.clone());
        f_mix.skin_influences.insert(
            "sk".into(),
            SkinInfluenceData::new(vec![SkinInfluence::rigid(0); cube.vertices.len()]).unwrap(),
        );
        f_mix.skin_palettes.insert(
            1,
            SkinPaletteData::new(vec![Mat4::IDENTITY.to_cols_array()]).unwrap(),
        );
        f_mix.instances.push(Instance::new(
            1,
            "raw",
            Primitive::Custom("raw".into()),
            Vec3::ZERO,
            Material::default(),
        ));
        f_mix.instances.push(
            Instance::new(
                2,
                "sk",
                Primitive::Custom("sk".into()),
                Vec3::X,
                Material::default(),
            )
            .with_skin_palette(1),
        );
        f_mix.instances.push(Instance::new(
            3,
            "prep",
            Primitive::Custom("prep".into()),
            Vec3::NEG_X,
            Material::default(),
        ));
        let pf = PreparedFrame::prepare(&f_mix).unwrap();
        assert_eq!(pf.custom_mesh_hash("prep"), Some((pm1.content_hash(), 0)));
        assert_eq!(
            pf.custom_mesh_hash("raw"),
            Some((cube.content_hash(), cube.raw_byte_size()))
        );
        assert_eq!(pf.custom_mesh_hash("raw"), Some((cube.content_hash(), 0)));
        assert_eq!(
            pf.custom_mesh_hash("sk"),
            Some((cube.content_hash(), cube.raw_byte_size()))
        );
        assert_eq!(pf.custom_mesh_hash("sk"), Some((cube.content_hash(), 0)));
    }

    #[test]
    fn directional_shadow_cascade_ir_validation_serde_and_gated_hash() {
        let base = Frame::default();
        assert_eq!(base.sun.shadow_cascade, None);
        let base_hash = base.ir_hash().unwrap();
        let base_inspect = base.to_inspect_json(640, 360).unwrap();
        assert!(
            base_inspect["sun"].get("shadow_cascade").is_none(),
            "shadow_cascade must be omitted from inspect JSON when None"
        );

        // Serde defaults & unknown-field rejection.
        let parsed_default: DirectionalShadowCascadeConfig =
            serde_json::from_str(r#"{"near_split_distance_m": 1.25}"#).unwrap();
        assert_eq!(parsed_default, DirectionalShadowCascadeConfig::new(1.25));
        assert!((parsed_default.blend_fraction - 0.15).abs() < 1e-6);
        assert!(
            serde_json::from_str::<DirectionalShadowCascadeConfig>(
                r#"{"near_split_distance_m": 1.25, "extra": 1}"#
            )
            .is_err(),
            "unknown field must be rejected by deny_unknown_fields"
        );

        // Valid inclusive boundaries.
        for cfg in [
            DirectionalShadowCascadeConfig::new(
                DirectionalShadowCascadeConfig::MIN_NEAR_SPLIT_DISTANCE_M,
            )
            .with_blend_fraction(0.0),
            DirectionalShadowCascadeConfig::new(
                DirectionalShadowCascadeConfig::MAX_NEAR_SPLIT_DISTANCE_M,
            )
            .with_blend_fraction(DirectionalShadowCascadeConfig::MAX_BLEND_FRACTION),
        ] {
            cfg.validate().unwrap();
            let mut f = Frame::default();
            f.sun = f.sun.with_shadow_cascade(cfg);
            f.validate().unwrap();
        }

        // Invalid boundary & non-finite rejections.
        for bad in [
            DirectionalShadowCascadeConfig::new(0.0),
            DirectionalShadowCascadeConfig::new(0.049),
            DirectionalShadowCascadeConfig::new(200.01),
            DirectionalShadowCascadeConfig::new(-1.0),
            DirectionalShadowCascadeConfig::new(f32::NAN),
            DirectionalShadowCascadeConfig::new(f32::INFINITY),
            DirectionalShadowCascadeConfig::new(f32::NEG_INFINITY),
            DirectionalShadowCascadeConfig::new(1.0).with_blend_fraction(-0.001),
            DirectionalShadowCascadeConfig::new(1.0).with_blend_fraction(0.501),
            DirectionalShadowCascadeConfig::new(1.0).with_blend_fraction(f32::NAN),
            DirectionalShadowCascadeConfig::new(1.0).with_blend_fraction(f32::INFINITY),
        ] {
            let err = bad.validate().unwrap_err();
            assert_eq!(err.code, "E-RENDER");
            let mut f = Frame::default();
            f.sun.shadow_cascade = Some(bad);
            assert_eq!(f.validate().unwrap_err().code, "E-RENDER");
        }

        // Gated ir_hash, sensitivity, -0.0 canonicalization, serde round-trip, and inspect JSON.
        let mut f_pos = Frame::default();
        f_pos.sun = f_pos
            .sun
            .with_shadow_cascade(DirectionalShadowCascadeConfig::new(0.8).with_blend_fraction(0.0));
        let mut f_neg = f_pos.clone();
        f_neg.sun.shadow_cascade =
            Some(DirectionalShadowCascadeConfig::new(0.8).with_blend_fraction(-0.0));
        let h_pos = f_pos.ir_hash().unwrap();
        let h_neg = f_neg.ir_hash().unwrap();
        assert_eq!(
            h_pos, h_neg,
            "-0.0 blend_fraction must canonicalize to +0.0"
        );
        assert_ne!(h_pos, base_hash);

        let mut f_blend = f_pos.clone();
        f_blend.sun.shadow_cascade =
            Some(DirectionalShadowCascadeConfig::new(0.8).with_blend_fraction(0.2));
        let h_blend = f_blend.ir_hash().unwrap();
        assert_ne!(h_blend, h_pos);

        let mut f_dist = f_pos.clone();
        f_dist.sun.shadow_cascade =
            Some(DirectionalShadowCascadeConfig::new(1.2).with_blend_fraction(0.0));
        assert_ne!(f_dist.ir_hash().unwrap(), h_pos);

        let rt: Frame = serde_json::from_str(&serde_json::to_string(&f_blend).unwrap()).unwrap();
        assert_eq!(rt.ir_hash().unwrap(), h_blend);

        let inspect = f_blend.to_inspect_json(640, 360).unwrap();
        assert_eq!(
            inspect["sun"]["shadow_cascade"]["near_split_distance_m"],
            json!(0.8_f32)
        );
        assert_eq!(
            inspect["sun"]["shadow_cascade"]["blend_fraction"],
            json!(0.2_f32)
        );

        // Removing shadow_cascade restores the exact baseline ir_hash.
        let mut f_off = f_blend.clone();
        f_off.sun.shadow_cascade = None;
        assert_eq!(f_off.ir_hash().unwrap(), base_hash);
    }

    #[test]
    fn reflection_probe_f16_octahedral_and_cube_face_roundtrip() {
        // 1. IEEE-754 f16 encode/decode vectors + non-negative canonicalization.
        assert_eq!(f32_to_f16_nonneg_bits(0.0), 0x0000);
        assert_eq!(f32_to_f16_nonneg_bits(-0.0), 0x0000);
        assert_eq!(f32_to_f16_nonneg_bits(-5.0), 0x0000);
        assert_eq!(f32_to_f16_nonneg_bits(f32::NAN), 0x0000);
        assert_eq!(f32_to_f16_nonneg_bits(f32::NEG_INFINITY), 0x0000);
        assert_eq!(f32_to_f16_nonneg_bits(f32::INFINITY), 0x7BFF);
        assert_eq!(f32_to_f16_nonneg_bits(1.0), 0x3C00);
        assert_eq!(f32_to_f16_nonneg_bits(6.0), 0x4600);
        assert_eq!(f32_to_f16_nonneg_bits(65504.0), 0x7BFF);
        assert_eq!(f32_to_f16_nonneg_bits(1e9), 0x7BFF);
        assert_eq!(f16_bits_to_f32(0x0000), 0.0);
        assert_eq!(f16_bits_to_f32(0x3C00), 1.0);
        assert_eq!(f16_bits_to_f32(0x4600), 6.0);
        assert_eq!(f16_bits_to_f32(0x7BFF), 65504.0);
        // Smallest positive f16 subnormal: 2^-24, plus subnormal/normal round-to-even & carry boundaries.
        assert_eq!(f16_bits_to_f32(0x0001), 5.960_464_5e-8);
        assert!(f16_bits_to_f32(0x7C00).is_infinite());
        assert!(f16_bits_to_f32(0x7E00).is_nan());
        // Extreme underflow & f32 subnormal flush to +0.0.
        let pow2 = |exp: i32| f32::from_bits(((127 + exp) as u32) << 23);
        assert_eq!(f32_to_f16_nonneg_bits(f32::MIN_POSITIVE * 0.5), 0x0000);
        assert_eq!(f32_to_f16_nonneg_bits(pow2(-30)), 0x0000);
        // Subnormal half-way tie-to-even: 2^-25 -> 0 (even), just above 2^-25 -> 0x0001.
        let half_sub = pow2(-25);
        assert_eq!(f32_to_f16_nonneg_bits(half_sub), 0x0000);
        assert_eq!(
            f32_to_f16_nonneg_bits(f32::from_bits(half_sub.to_bits() + 1)),
            0x0001
        );
        // Subnormal ties: 1.5 * 2^-24 -> 0x0002 (odd rounds up), 2.5 * 2^-24 -> 0x0002 (even stays).
        assert_eq!(f32_to_f16_nonneg_bits(3.0 * half_sub), 0x0002);
        assert_eq!(f32_to_f16_nonneg_bits(5.0 * half_sub), 0x0002);
        // Subnormal carry into smallest normal (0x03FF + 0.5 ULP -> 0x0400 = 2^-14).
        assert_eq!(f32_to_f16_nonneg_bits(2047.0 * half_sub), 0x0400);
        assert_eq!(f16_bits_to_f32(0x0400), pow2(-14));
        // Normal round-to-nearest-even & exponent carry (1.0 + 1023.5/1024 -> 2.0 = 0x4000).
        let half_ulp_one = pow2(-11);
        assert_eq!(f32_to_f16_nonneg_bits(1.0 + half_ulp_one), 0x3C00);
        assert_eq!(f32_to_f16_nonneg_bits(1.0 + 3.0 * half_ulp_one), 0x3C02);
        assert_eq!(f32_to_f16_nonneg_bits(2.0 - half_ulp_one), 0x4000);
        // Max finite f16 saturation boundary (65504 -> 0x7BFF; 65519.996 and 65520.0 saturate cleanly).
        assert_eq!(f32_to_f16_nonneg_bits(65519.996), 0x7BFF);
        assert_eq!(f32_to_f16_nonneg_bits(65520.0), 0x7BFF);

        // 2. +Y-up octahedral encode/decode round-trip on axes, diagonals, and degenerates.
        for raw in [
            Vec3::X,
            Vec3::NEG_X,
            Vec3::Y,
            Vec3::NEG_Y,
            Vec3::Z,
            Vec3::NEG_Z,
            Vec3::new(1.0, 1.0, 1.0),
            Vec3::new(-1.0, 1.0, -1.0),
            Vec3::new(1.0, -1.0, 1.0),
            Vec3::new(-0.3, -0.8, 0.5),
            Vec3::new(0.7, -0.1, -0.7),
        ] {
            let d = raw.normalize();
            let uv = octahedral_encode(d);
            assert!((0.0..=1.0).contains(&uv[0]) && (0.0..=1.0).contains(&uv[1]));
            let back = octahedral_decode(uv);
            assert!(
                d.dot(back) > 0.999_99,
                "octahedral round-trip failed for {d:?} -> {uv:?} -> {back:?}"
            );
        }
        assert_eq!(octahedral_encode(Vec3::ZERO), [0.5, 0.5]);
        assert_eq!(octahedral_encode(Vec3::splat(f32::NAN)), [0.5, 0.5]);
        assert_eq!(octahedral_decode([f32::NAN, f32::INFINITY]), Vec3::Y);

        // 3. Seamless octahedral border wrap across all 4 edges & all 4 -Y corners.
        let n = 16u32;
        let last = (n - 1) as i32;
        assert_eq!(octahedral_wrap_texel(-1, -1, n), (n - 1, n - 1));
        assert_eq!(octahedral_wrap_texel(n as i32, n as i32, n), (0, 0));
        assert_eq!(octahedral_wrap_texel(-1, n as i32, n), (n - 1, 0));
        assert_eq!(octahedral_wrap_texel(n as i32, -1, n), (0, n - 1));
        for k in 0..n as i32 {
            let edge_cases = [
                ("left", (0, k), (-1, k)),
                ("right", (last, k), (n as i32, k)),
                ("top", (k, 0), (k, -1)),
                ("bottom", (k, last), (k, n as i32)),
            ];
            for (edge, (ix, iy), (ox, oy)) in edge_cases {
                let uv_in = [
                    ((ix as f32) + 0.5) / (n as f32),
                    ((iy as f32) + 0.5) / (n as f32),
                ];
                let (wx, wy) = octahedral_wrap_texel(ox, oy, n);
                assert!(wx < n && wy < n, "{edge} wrap out of bounds: ({wx}, {wy})");
                let uv_wrap = [
                    ((wx as f32) + 0.5) / (n as f32),
                    ((wy as f32) + 0.5) / (n as f32),
                ];
                let d_in = octahedral_decode(uv_in);
                let d_wrap = octahedral_decode(uv_wrap);
                assert!(
                    d_in.dot(d_wrap) > 0.9,
                    "{edge}-edge wrap seam at k={k}: {d_in:?} vs {d_wrap:?}"
                );
            }
        }

        // 4. Shared 6-face basis orthonormality + un-mirrored off-center cube-face impulse lookup.
        for &(fwd, right_s, up_u) in &CUBE_FACE_BASES {
            assert!((fwd.cross(up_u) - right_s).length() < 1e-6);
            assert!((right_s.cross(fwd) - up_u).length() < 1e-6);
            assert!((up_u.cross(right_s) - fwd).length() < 1e-6);
        }
        let cams = cube_face_cameras(Vec3::new(1.0, 2.0, -3.0), 0.05, 50.0).unwrap();
        assert_eq!(cams.len(), 6);
        // Place an off-center impulse at (ndc_x = +0.5, ndc_y = +0.25) on each cube face and
        // confirm `from_cube_faces_linear` maps it to the exact world direction `fwd + 0.5*s + 0.25*u`.
        let face_dim = 32u32;
        for (face_idx, &(fwd, right_s, up_u)) in CUBE_FACE_BASES.iter().enumerate() {
            let mut faces = vec![vec![[0.0f32; 3]; (face_dim * face_dim) as usize]; 6];
            // Paint a small 5x5 patch around ndc_x = +0.5 (u = 0.75), ndc_y = +0.25 (v = 0.375).
            let cx = (0.75 * face_dim as f32) as i32;
            let cy = (0.375 * face_dim as f32) as i32;
            for dy in -2..=2 {
                for dx in -2..=2 {
                    let px = (cx + dx).clamp(0, face_dim as i32 - 1) as usize;
                    let py = (cy + dy).clamp(0, face_dim as i32 - 1) as usize;
                    faces[face_idx][py * face_dim as usize + px] = [5.0, 2.0, 0.5];
                }
            }
            let refs: [&[[f32; 3]]; 6] = [
                &faces[0], &faces[1], &faces[2], &faces[3], &faces[4], &faces[5],
            ];
            let probe = ReflectionProbeData::from_cube_faces_linear(face_dim, &refs, 64, 1)
                .expect("cube face probe");
            let expected_dir = (fwd + right_s * 0.5 + up_u * 0.25).normalize();
            let hit = probe.sample_linear(expected_dir, 0.04);
            let mirrored =
                probe.sample_linear((fwd - right_s * 0.5 + up_u * 0.25).normalize(), 0.04);
            assert!(
                hit[0] > 3.0 && mirrored[0] < 0.1,
                "cube face {face_idx} axis mismatch: hit={hit:?}, mirrored={mirrored:?}"
            );
        }
    }

    #[test]
    fn reflection_probe_ggx_prefilter_energy_validation_serde_and_gated_hash() {
        // 1. Constant linear HDR environment conserves energy across all GGX mip levels.
        let uniform = ReflectionProbeData::from_linear_env_fn(32, 4, |_| [2.5, 1.25, 0.5])
            .expect("uniform probe");
        for &r in &[0.04_f32, 0.35, 0.7, 1.0] {
            let s = uniform.sample_linear(Vec3::new(0.4, -0.7, 0.5).normalize(), r);
            assert!(
                (s[0] - 2.5).abs() < 0.02
                    && (s[1] - 1.25).abs() < 0.02
                    && (s[2] - 0.5).abs() < 0.02,
                "uniform env energy drift at r={r}: {s:?}"
            );
        }

        // 2. Sharp HDR lobe on +X softens at center and spreads to 25-degree off-axis as roughness rises.
        let lobe = ReflectionProbeData::from_linear_env_fn(32, 4, |d| {
            if d.x > 0.96 {
                [8.0, 0.5, 0.1]
            } else {
                [0.0, 0.0, 0.0]
            }
        })
        .expect("lobe probe");
        let peak_sharp = lobe.sample_linear(Vec3::X, 0.04)[0];
        let peak_mid = lobe.sample_linear(Vec3::X, 0.5)[0];
        let peak_rough = lobe.sample_linear(Vec3::X, 1.0)[0];
        assert!(
            peak_sharp > peak_mid && peak_mid > peak_rough && peak_rough > 0.05,
            "GGX prefilter peak must soften monotonically: {peak_sharp} -> {peak_mid} -> {peak_rough}"
        );
        let off_dir = Vec3::new(0.90, 0.435, 0.0).normalize();
        assert!(
            lobe.sample_linear(off_dir, 0.7)[0] > lobe.sample_linear(off_dir, 0.04)[0] + 0.05,
            "GGX prefilter must spread energy into off-axis lobe"
        );

        // 3. Raw Rgba16Float validation: -0.0 canonicalizes; NaN, Inf, negative, bad dims rejected.
        let raw_pos = vec![0u8; 16 * 16 * 8];
        let mut raw_neg0 = raw_pos.clone();
        raw_neg0[0] = 0x00;
        raw_neg0[1] = 0x80; // -0.0 in LE f16
        let p_pos = ReflectionProbeData::from_rgba16f_mips(16, 1, raw_pos.clone()).unwrap();
        let p_neg0 = ReflectionProbeData::from_rgba16f_mips(16, 1, raw_neg0).unwrap();
        assert_eq!(p_pos, p_neg0);
        assert_eq!(p_pos.content_hash(), p_neg0.content_hash());

        for (label, bad_bits) in [
            ("NaN", 0x7E00_u16),
            ("+Inf", 0x7C00_u16),
            ("-Inf", 0xFC00_u16),
            ("-1.0", 0xBC00_u16),
        ] {
            let mut bad = raw_pos.clone();
            let le = bad_bits.to_le_bytes();
            bad[0] = le[0];
            bad[1] = le[1];
            let err = ReflectionProbeData::from_rgba16f_mips(16, 1, bad).unwrap_err();
            assert_eq!(err.code, "E-RENDER", "{label} must return E-RENDER");
        }
        assert!(ReflectionProbeData::from_rgba16f_mips(24, 1, vec![0; 24 * 24 * 8]).is_err());
        assert!(ReflectionProbeData::from_rgba16f_mips(8, 1, vec![0; 8 * 8 * 8]).is_err());
        assert!(ReflectionProbeData::from_rgba16f_mips(16, 4, vec![0; 3000]).is_err()); // min mip 2 < 4
        assert!(ReflectionProbeData::from_rgba16f_mips(16, 1, vec![0; 16 * 16 * 8 - 8]).is_err());

        // 4. ReflectionProbeConfig & ReflectionProbeBakeSpec validation, bounds & unknown fields.
        let room = Aabb {
            min: Vec3::new(-4.0, 0.0, -4.0),
            max: Vec3::new(4.0, 3.0, 4.0),
        };
        let valid_cfg = ReflectionProbeConfig::new(Vec3::new(0.0, 1.0, 0.0), uniform.clone())
            .with_box_bounds(room)
            .with_intensity(1.5);
        valid_cfg.validate().unwrap();
        // Invalid intensity, position outside box, degenerate box, non-finite pos.
        assert!(valid_cfg.clone().with_intensity(-0.01).validate().is_err());
        assert!(
            valid_cfg
                .clone()
                .with_intensity(MAX_REFLECTION_PROBE_INTENSITY + 0.1)
                .validate()
                .is_err()
        );
        assert!(
            ReflectionProbeConfig::new(Vec3::new(5.0, 1.0, 0.0), uniform.clone())
                .with_box_bounds(room)
                .validate()
                .is_err()
        );
        assert!(
            ReflectionProbeConfig::new(Vec3::ZERO, uniform.clone())
                .with_box_bounds(Aabb {
                    min: Vec3::ZERO,
                    max: Vec3::ZERO,
                })
                .validate()
                .is_err()
        );
        assert!(
            ReflectionProbeBakeSpec::new(Vec3::ZERO)
                .with_face_size(8)
                .validate()
                .is_err()
        );
        assert!(
            ReflectionProbeBakeSpec::new(Vec3::ZERO)
                .with_clip(1.0, 1.0)
                .validate()
                .is_err()
        );
        assert!(
            ReflectionProbeBakeSpec::new(Vec3::ZERO)
                .with_exclude_ids(vec![1u64; MAX_INSTANCES + 1])
                .validate()
                .is_err()
        );
        assert!(
            serde_json::from_str::<ReflectionProbeBakeSpec>(
                r#"{"position":[0,0,0],"near":0.1,"far":10.0,"face_size":64,"probe_size":64,"mip_levels":5,"extra":1}"#
            )
            .is_err()
        );
        // Bounded deserializers must fail eagerly when payloads exceed engine caps.
        let mut oversized_ids = String::with_capacity((MAX_INSTANCES + 1) * 2 + 128);
        oversized_ids.push_str(
            r#"{"position":[0,0,0],"near":0.1,"far":10.0,"face_size":64,"probe_size":64,"mip_levels":5,"exclude_ids":["#,
        );
        for i in 0..=MAX_INSTANCES {
            if i > 0 {
                oversized_ids.push(',');
            }
            oversized_ids.push('0');
        }
        oversized_ids.push_str("]}");
        let ids_err = serde_json::from_str::<ReflectionProbeBakeSpec>(&oversized_ids)
            .unwrap_err()
            .to_string();
        assert!(
            ids_err.contains("MAX_INSTANCES"),
            "expected MAX_INSTANCES bound error, got: {ids_err}"
        );
        let mut oversized_bytes = String::with_capacity((MAX_REFLECTION_PROBE_BYTES + 1) * 2 + 64);
        oversized_bytes.push_str(r#"{"base_size":16,"mip_levels":1,"rgba16f":["#);
        for i in 0..=MAX_REFLECTION_PROBE_BYTES {
            if i > 0 {
                oversized_bytes.push(',');
            }
            oversized_bytes.push('0');
        }
        oversized_bytes.push_str("]}");
        let bytes_err = serde_json::from_str::<ReflectionProbeData>(&oversized_bytes)
            .unwrap_err()
            .to_string();
        assert!(
            bytes_err.contains("MAX_REFLECTION_PROBE_BYTES") || bytes_err.contains("exceed"),
            "expected MAX_REFLECTION_PROBE_BYTES bound error, got: {bytes_err}"
        );

        // 5. Gated ir_hash, serde round-trip, and conditional to_inspect_json.
        let base = Frame::default();
        let base_hash = base.ir_hash().unwrap();
        let base_inspect = base.to_inspect_json(640, 360).unwrap();
        assert!(base_inspect.get("reflection_probe").is_none());

        let mut probed = base.clone();
        probed.reflection_probe = Some(valid_cfg.clone());
        let probed_hash = probed.ir_hash().unwrap();
        assert_ne!(probed_hash, base_hash);

        let rt: Frame = serde_json::from_str(&serde_json::to_string(&probed).unwrap()).unwrap();
        assert_eq!(rt.ir_hash().unwrap(), probed_hash);

        let inspect = probed.to_inspect_json(640, 360).unwrap();
        assert_eq!(inspect["reflection_probe"]["base_size"], json!(32));
        assert_eq!(inspect["reflection_probe"]["mip_levels"], json!(4));
        assert_eq!(inspect["reflection_probe"]["intensity"], json!(1.5));

        let mut cleared = probed.clone();
        cleared.reflection_probe = None;
        assert_eq!(cleared.ir_hash().unwrap(), base_hash);
    }

    #[test]
    fn transmission_config_validation_serde_inspect_and_gated_hash() {
        use crate::ir::{MAX_TRANSMISSION_IOR, MAX_TRANSMISSION_THICKNESS, TransmissionConfig};

        // 1. Default config is inactive, valid, skipped during serde, and preserves baseline hash.
        assert!(TransmissionConfig::DEFAULT.is_default());
        assert!(!TransmissionConfig::DEFAULT.is_active());
        assert!(TransmissionConfig::DEFAULT.validate("test").is_ok());

        let mut base = Frame::default();
        base.instances.push(Instance::new(
            1,
            "sheet",
            Primitive::Cube {
                half_extents: Vec3::new(0.5, 0.5, 0.01),
            },
            Vec3::ZERO,
            Material::matte(0.1, 0.2, 0.3, 0.2),
        ));
        let base_hash = base.ir_hash().unwrap();
        let base_json = serde_json::to_string(&base.instances[0].material).unwrap();
        assert!(
            !base_json.contains("transmission"),
            "default transmission must be omitted from JSON: {base_json}"
        );
        let base_inspect = base.to_inspect_json(640, 360).unwrap();
        assert!(base_inspect.get("transmission_instances").is_none());

        // 2. Active transmission changes hash per parameter, canonicalizes -0.0, round-trips, and inspects.
        let mut trans_frame = base.clone();
        let cfg =
            TransmissionConfig::new(0.85, 1.333, 0.25).with_attenuation_color([0.75, 0.92, 1.0]);
        assert!(cfg.is_active());
        assert!(!cfg.is_default());
        assert!(cfg.validate("test").is_ok());
        trans_frame.instances[0].material =
            trans_frame.instances[0].material.with_transmission(cfg);
        assert!(trans_frame.instances[0].material.has_transmission());
        let h_trans = trans_frame.ir_hash().unwrap();
        assert_ne!(h_trans, base_hash);

        let rt: Frame =
            serde_json::from_str(&serde_json::to_string(&trans_frame).unwrap()).unwrap();
        assert_eq!(rt.ir_hash().unwrap(), h_trans);

        let inspect = trans_frame.to_inspect_json(640, 360).unwrap();
        assert_eq!(inspect["transmission_instances"], json!(1));

        // Perturbing each field produces a distinct hash.
        let mut f_ior = trans_frame.clone();
        f_ior.instances[0].material.transmission.ior = 1.5;
        assert_ne!(f_ior.ir_hash().unwrap(), h_trans);

        let mut f_thick = trans_frame.clone();
        f_thick.instances[0].material.transmission.thickness = 0.0;
        let h_zero_thick = f_thick.ir_hash().unwrap();
        assert_ne!(h_zero_thick, h_trans);

        // -0.0 canonicalization across all zeroable fields (`factor`, `thickness`, `attenuation_color`).
        let mut f_neg_zero = f_thick.clone();
        f_neg_zero.instances[0].material.transmission.thickness = -0.0;
        assert_eq!(f_neg_zero.ir_hash().unwrap(), h_zero_thick);

        let mut f_zero_tint = trans_frame.clone();
        f_zero_tint.instances[0]
            .material
            .transmission
            .attenuation_color = [0.0, 0.0, 0.0];
        let h_zero_tint = f_zero_tint.ir_hash().unwrap();
        let mut f_neg_zero_tint = f_zero_tint.clone();
        f_neg_zero_tint.instances[0]
            .material
            .transmission
            .attenuation_color = [-0.0, -0.0, -0.0];
        assert_eq!(f_neg_zero_tint.ir_hash().unwrap(), h_zero_tint);

        // Inactive (`factor == 0.0`) with non-default ior/thickness/tint:
        // !is_active(), !is_default(), has_transmission() == true, distinct ir_hash, omitted in inspect JSON.
        let inactive_non_default =
            TransmissionConfig::new(0.0, 1.333, 0.25).with_attenuation_color([0.5, 0.8, 1.0]);
        assert!(!inactive_non_default.is_active());
        assert!(!inactive_non_default.is_default());
        assert!(inactive_non_default.validate("test").is_ok());
        let mut f_inactive = base.clone();
        f_inactive.instances[0].material = f_inactive.instances[0]
            .material
            .with_transmission(inactive_non_default);
        assert!(f_inactive.instances[0].material.has_transmission());
        let h_inactive = f_inactive.ir_hash().unwrap();
        assert_ne!(h_inactive, base_hash);
        assert!(
            f_inactive
                .to_inspect_json(640, 360)
                .unwrap()
                .get("transmission_instances")
                .is_none(),
            "factor == 0.0 must not be counted in transmission_instances"
        );
        let mut f_inactive_neg = f_inactive.clone();
        f_inactive_neg.instances[0].material.transmission.factor = -0.0;
        assert_eq!(f_inactive_neg.ir_hash().unwrap(), h_inactive);

        // All-default with -0.0 still satisfies is_default() and matches base_hash.
        let mut f_default_neg = base.clone();
        f_default_neg.instances[0].material.transmission = TransmissionConfig {
            factor: -0.0,
            ior: 1.5,
            thickness: -0.0,
            attenuation_color: [1.0; 3],
        };
        assert!(
            f_default_neg.instances[0]
                .material
                .transmission
                .is_default()
        );
        assert_eq!(f_default_neg.ir_hash().unwrap(), base_hash);

        let mut f_tint = trans_frame.clone();
        f_tint.instances[0].material.transmission.attenuation_color = [1.0, 0.5, 0.5];
        assert_ne!(f_tint.ir_hash().unwrap(), h_trans);

        // Clearing back to default restores exact baseline hash.
        let mut cleared = trans_frame.clone();
        cleared.instances[0].material.transmission = TransmissionConfig::DEFAULT;
        assert_eq!(cleared.ir_hash().unwrap(), base_hash);

        // 3. Negative bounds and invariant rejections (including alpha_cutoff + transmission).
        let bad_configs = [
            TransmissionConfig::new(-0.01, 1.5, 0.1),
            TransmissionConfig::new(1.01, 1.5, 0.1),
            TransmissionConfig::new(f32::NAN, 1.5, 0.1),
            TransmissionConfig::new(f32::INFINITY, 1.5, 0.1),
            TransmissionConfig::new(0.5, 0.99, 0.1),
            TransmissionConfig::new(0.5, MAX_TRANSMISSION_IOR + 0.01, 0.1),
            TransmissionConfig::new(0.5, f32::NAN, 0.1),
            TransmissionConfig::new(0.5, 1.5, -0.01),
            TransmissionConfig::new(0.5, 1.5, MAX_TRANSMISSION_THICKNESS + 0.01),
            TransmissionConfig::new(0.5, 1.5, f32::INFINITY),
            TransmissionConfig::new(0.5, 1.5, 0.1).with_attenuation_color([-0.01, 1.0, 1.0]),
            TransmissionConfig::new(0.5, 1.5, 0.1).with_attenuation_color([1.0, 1.01, 1.0]),
            TransmissionConfig::new(0.5, 1.5, 0.1).with_attenuation_color([1.0, 1.0, f32::NAN]),
        ];
        for bad in bad_configs {
            assert!(
                bad.validate("test").is_err(),
                "expected TransmissionConfig::validate failure for {bad:?}"
            );
            let mut f = base.clone();
            f.instances[0].material.transmission = bad;
            assert!(f.validate().is_err(), "Frame::validate must reject {bad:?}");
        }

        // Unknown fields rejected (`deny_unknown_fields`).
        assert!(
            serde_json::from_str::<TransmissionConfig>(
                r#"{"factor":0.5,"ior":1.5,"thickness":0.1,"extra":1}"#
            )
            .is_err()
        );

        // alpha_cutoff + active transmission must be rejected; alpha_cutoff + default transmission is allowed.
        let cutout_ok = Material {
            alpha_cutoff: Some(0.5),
            ..Material::default()
        };
        assert!(cutout_ok.validate("test").is_ok());

        let mut cutout_bad = cutout_ok.with_transmission(TransmissionConfig::new(0.5, 1.5, 0.1));
        let err = cutout_bad.validate("test").unwrap_err();
        assert!(
            err.message.contains("alpha_cutoff") && err.message.contains("transmission"),
            "unexpected error: {}",
            err.message
        );
        cutout_bad.transmission = TransmissionConfig::DEFAULT;
        assert!(cutout_bad.validate("test").is_ok());
    }

    #[test]
    fn owned_prepared_frame_matches_borrowed_and_frame_clear_for_reuse_retains_capacity() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<OwnedPreparedFrame>();

        let cube = crate::generate_primitive(&Primitive::cube(1.0, 1.0, 1.0)).unwrap();
        let pm = PreparedMesh::new(cube.clone()).unwrap();
        let inf = SkinInfluenceData::new(vec![
            crate::mesh::SkinInfluence {
                joints: [0, 0, 0, 0],
                weights: [1.0, 0.0, 0.0, 0.0],
            };
            cube.vertices.len()
        ])
        .unwrap();
        let pal =
            SkinPaletteData::new(vec![scrim_core::glam::Mat4::IDENTITY.to_cols_array()]).unwrap();

        let mut frame = Frame {
            tick: 42,
            elapsed_s: 0.7,
            ..Frame::default()
        };
        frame.custom_meshes.insert("raw".into(), cube.clone());
        frame.custom_meshes.insert("sk".into(), cube.clone());
        frame.prepared_meshes.insert("prep".into(), pm.clone());
        frame.skin_influences.insert("sk".into(), inf);
        frame.skin_palettes.insert(1, pal);
        frame.point_lights.push(PointLight {
            position: Vec3::new(0.0, 2.0, 0.0),
            color: [1.0, 1.0, 1.0],
            intensity: 2.0,
            range: 6.0,
            casts_shadow: false,
        });
        frame.area_lights.push(AreaLight::default());
        frame.local_fog_volumes.push(LocalFogVolume::default());
        frame.instances.push(Instance::new(
            1,
            "raw",
            Primitive::Custom("raw".into()),
            Vec3::ZERO,
            Material::default(),
        ));
        frame.instances.push(
            Instance::new(
                2,
                "sk",
                Primitive::Custom("sk".into()),
                Vec3::X,
                Material::default(),
            )
            .with_skin_palette(1),
        );
        frame.instances.push(Instance::new(
            3,
            "prep",
            Primitive::Custom("prep".into()),
            Vec3::NEG_X,
            Material::default(),
        ));

        let borrowed = PreparedFrame::prepare(&frame).unwrap();
        let borrowed_hash = borrowed.ir_hash();
        let borrowed_inspect = borrowed.to_inspect_json(320, 180).unwrap();
        let borrowed_aabb = borrowed.scene_aabb().unwrap();
        let borrowed_stats = borrowed.skin_stats();

        let owned = OwnedPreparedFrame::prepare(frame.clone()).unwrap();
        assert_eq!(owned.ir_hash(), borrowed_hash);
        assert_eq!(owned.skin_stats(), borrowed_stats);
        assert_eq!(owned.to_inspect_json(320, 180).unwrap(), borrowed_inspect);
        assert_eq!(owned.as_prepared().scene_aabb().unwrap(), borrowed_aabb);

        // Lazy custom mesh hash caching persists across independent `as_prepared()` borrows.
        assert_eq!(
            owned.as_prepared().custom_mesh_hash("prep"),
            Some((pm.content_hash(), 0))
        );
        assert_eq!(
            owned.as_prepared().custom_mesh_hash("raw"),
            Some((cube.content_hash(), cube.raw_byte_size()))
        );
        assert_eq!(
            owned.as_prepared().custom_mesh_hash("raw"),
            Some((cube.content_hash(), 0))
        );

        // Reclaim frame and verify `clear_for_reuse` resets every field to default while keeping Vec capacity.
        let mut reclaimed = owned.into_frame();
        let inst_cap = reclaimed.instances.capacity();
        let pl_cap = reclaimed.point_lights.capacity();
        let al_cap = reclaimed.area_lights.capacity();
        let fog_cap = reclaimed.local_fog_volumes.capacity();
        assert!(inst_cap >= 3 && pl_cap >= 1 && al_cap >= 1 && fog_cap >= 1);

        reclaimed.clear_for_reuse();
        assert_eq!(reclaimed, Frame::default());
        assert_eq!(reclaimed.instances.capacity(), inst_cap);
        assert_eq!(reclaimed.point_lights.capacity(), pl_cap);
        assert_eq!(reclaimed.area_lights.capacity(), al_cap);
        assert_eq!(reclaimed.local_fog_volumes.capacity(), fog_cap);

        // `prepare_or_return` returns the frame buffer intact on validation failure.
        reclaimed.elapsed_s = -1.0;
        let (mut returned, err) = OwnedPreparedFrame::prepare_or_return(reclaimed).unwrap_err();
        assert_eq!(err.code, "E-RENDER");
        assert_eq!(returned.instances.capacity(), inst_cap);

        // `reset_from_sim` matches `Frame::from_sim` while preserving Vec capacities.
        let mut app = scrim_core::App::new();
        app.tick_hz = 60;
        let mut sim = app.build(&scrim_core::Config::default()).unwrap();
        sim.step().unwrap();
        sim.step().unwrap();
        returned.reset_from_sim(&sim).unwrap();
        assert_eq!(returned, Frame::from_sim(&sim).unwrap());
        assert_eq!(returned.tick, 2);
        assert_eq!(returned.instances.capacity(), inst_cap);
    }

    #[test]
    fn directional_light_filter_hash_serde_inspect_and_clear_for_reuse() {
        let mut frame = Frame::default();
        let baseline = frame.ir_hash().unwrap();
        let baseline_json = serde_json::to_string(&frame).unwrap();
        assert!(
            !baseline_json.contains("light_filter"),
            "default frame JSON must omit sun.light_filter"
        );
        let baseline_inspect = frame.to_inspect_json(320, 180).unwrap();
        assert!(baseline_inspect["sun"].get("light_filter").is_none());

        let tex_srgb = TextureData::from_rgba_srgb(2, 2, [255, 0, 0, 255].repeat(4)).unwrap();
        frame.textures.insert(77, tex_srgb);
        let filter = DirectionalLightFilter::new(
            77,
            Vec3::new(0.0, 2.0, 0.0),
            Vec3::new(2.0, 0.0, 0.0),
            Vec3::new(0.0, 2.0, 0.0),
        );
        frame.sun = frame.sun.with_light_filter(filter);
        let h_filter = frame.ir_hash().unwrap();
        assert_ne!(h_filter, baseline);

        // JSON round-trip and inspect output.
        let round_trip: Frame =
            serde_json::from_slice(&serde_json::to_vec(&frame).unwrap()).unwrap();
        assert_eq!(round_trip.sun.light_filter, Some(filter));
        assert_eq!(round_trip.ir_hash().unwrap(), h_filter);
        let inspect = frame.to_inspect_json(320, 180).unwrap();
        assert_eq!(
            inspect["sun"]["light_filter"],
            serde_json::to_value(filter).unwrap()
        );

        // Omitted `one_sided` defaults to `true`, and unknown fields are rejected.
        let minimal_json = serde_json::json!({
            "texture": 77,
            "center": [0.0, 2.0, 0.0],
            "u_axis": [2.0, 0.0, 0.0],
            "v_axis": [0.0, 2.0, 0.0],
        });
        let parsed: DirectionalLightFilter = serde_json::from_value(minimal_json).unwrap();
        assert!(parsed.one_sided);
        assert_eq!(parsed, filter);
        let unknown_json = serde_json::json!({
            "texture": 77,
            "center": [0.0, 2.0, 0.0],
            "u_axis": [2.0, 0.0, 0.0],
            "v_axis": [0.0, 2.0, 0.0],
            "extra_field": 123,
        });
        assert!(serde_json::from_value::<DirectionalLightFilter>(unknown_json).is_err());

        // -0.0 canonicalization across center, u_axis, v_axis.
        let mut neg_zero = frame.clone();
        neg_zero.sun.light_filter = Some(DirectionalLightFilter::new(
            77,
            Vec3::new(-0.0, 2.0, -0.0),
            Vec3::new(2.0, -0.0, -0.0),
            Vec3::new(-0.0, 2.0, -0.0),
        ));
        assert_eq!(neg_zero.ir_hash().unwrap(), h_filter);

        // Every field perturbs ir_hash, including texture content & color space.
        let mut alt_tex_id = frame.clone();
        alt_tex_id
            .textures
            .insert(78, alt_tex_id.textures[&77].clone());
        alt_tex_id.sun.light_filter.as_mut().unwrap().texture = 78;
        assert_ne!(alt_tex_id.ir_hash().unwrap(), h_filter);

        let mut alt_center = frame.clone();
        alt_center.sun.light_filter.as_mut().unwrap().center.x += 0.25;
        assert_ne!(alt_center.ir_hash().unwrap(), h_filter);

        let mut alt_u = frame.clone();
        alt_u.sun.light_filter.as_mut().unwrap().u_axis.x += 0.25;
        assert_ne!(alt_u.ir_hash().unwrap(), h_filter);

        let mut alt_v = frame.clone();
        alt_v.sun.light_filter.as_mut().unwrap().v_axis.y += 0.25;
        assert_ne!(alt_v.ir_hash().unwrap(), h_filter);

        let mut alt_sided = frame.clone();
        alt_sided.sun.light_filter = Some(filter.with_one_sided(false));
        assert_ne!(alt_sided.ir_hash().unwrap(), h_filter);

        // Linear textures are also accepted and hash distinctly from Srgb.
        let mut alt_linear = frame.clone();
        alt_linear.textures.insert(
            77,
            TextureData::from_rgba_linear(2, 2, [255, 0, 0, 255].repeat(4)).unwrap(),
        );
        assert_ne!(alt_linear.ir_hash().unwrap(), h_filter);

        // Clearing back to default restores exact baseline hash.
        let mut cleared = frame.clone();
        cleared.clear_for_reuse();
        assert_eq!(cleared.sun.light_filter, None);
        assert_eq!(cleared.ir_hash().unwrap(), baseline);
    }

    #[test]
    fn directional_light_filter_validation_rejects_degenerate_and_missing_textures() {
        let tex = TextureData::from_rgba_srgb(1, 1, [255, 255, 255, 255]).unwrap();
        let valid = DirectionalLightFilter::new(
            1,
            Vec3::new(0.0, 2.0, 0.0),
            Vec3::new(2.0, 0.0, 0.0),
            Vec3::new(0.0, 2.0, 0.0),
        );

        // Missing texture key rejected even when textures map is non-empty.
        let mut missing = Frame::default();
        missing.textures.insert(2, tex.clone());
        missing.sun.light_filter = Some(valid);
        let err = missing.validate().unwrap_err();
        assert_eq!(err.code, "E-RENDER");
        assert!(err.message.contains("missing texture key 1"));

        // Non-finite center/axes, tiny spans, tiny area, and nearly-collinear sheared axes.
        let bad_filters = [
            DirectionalLightFilter::new(1, Vec3::new(f32::NAN, 0.0, 0.0), Vec3::X, Vec3::Y),
            DirectionalLightFilter::new(1, Vec3::new(f32::INFINITY, 0.0, 0.0), Vec3::X, Vec3::Y),
            DirectionalLightFilter::new(1, Vec3::ZERO, Vec3::new(f32::NAN, 0.0, 0.0), Vec3::Y),
            DirectionalLightFilter::new(
                1,
                Vec3::ZERO,
                Vec3::X,
                Vec3::new(0.0, f32::NEG_INFINITY, 0.0),
            ),
            DirectionalLightFilter::new(1, Vec3::ZERO, Vec3::new(1e-5, 0.0, 0.0), Vec3::Y),
            DirectionalLightFilter::new(1, Vec3::ZERO, Vec3::X, Vec3::new(0.0, 1e-5, 0.0)),
            DirectionalLightFilter::new(
                1,
                Vec3::ZERO,
                Vec3::new(5e-4, 0.0, 0.0),
                Vec3::new(0.0, 5e-4, 0.0),
            ), // area = 2.5e-7 < MIN_LIGHT_FILTER_AREA (1e-6)
            DirectionalLightFilter::new(
                1,
                Vec3::ZERO,
                Vec3::new(10.0, 0.0, 0.0),
                Vec3::new(10.0, 1e-3, 0.0),
            ), // sin(angle) ~= 1e-4 < 1e-3 even though area = 0.01
        ];
        for bad in bad_filters {
            let mut f = Frame::default();
            f.textures.insert(1, tex.clone());
            f.sun.light_filter = Some(bad);
            let err = f.validate().unwrap_err();
            assert_eq!(err.code, "E-RENDER");
            assert!(err.message.contains("sun.light_filter"));
            assert!(
                bad.projection_rows(Vec3::new(0.0, -1.0, -1.0)).is_err(),
                "standalone projection_rows must also reject invalid filter {bad:?}"
            );
        }

        // Budget enforcement: sun.light_filter.texture counts toward MAX_FRAME_TEXTURES.
        let mut over_budget = Frame::default();
        for k in 0..=(MAX_FRAME_TEXTURES as u64) {
            over_budget.textures.insert(k, tex.clone());
        }
        over_budget.sun.light_filter = Some(DirectionalLightFilter::new(
            0,
            Vec3::new(0.0, 2.0, 0.0),
            Vec3::new(2.0, 0.0, 0.0),
            Vec3::new(0.0, 2.0, 0.0),
        ));
        for k in 1..=(MAX_FRAME_TEXTURES as u64) {
            over_budget.instances.push(Instance::new(
                k,
                format!("m{k}"),
                Primitive::Cube {
                    half_extents: Vec3::splat(0.5),
                },
                Vec3::new(k as f32, 0.0, 0.0),
                Material::default().with_base_color_texture(k, [1.0, 1.0], [0.0, 0.0]),
            ));
        }
        let err = over_budget.validate().unwrap_err();
        assert_eq!(err.code, "E-RENDER");
        assert!(err.message.contains("maximum"));
    }

    #[test]
    fn directional_light_filter_projection_math_and_fallbacks() {
        // Upright vertical window at z = 0, centered at (0, 2, 0), spanning x in [-1, 1], y in [1, 3].
        let window = DirectionalLightFilter::new(
            1,
            Vec3::new(0.0, 2.0, 0.0),
            Vec3::new(2.0, 0.0, 0.0),
            Vec3::new(0.0, 2.0, 0.0),
        );
        // Sun shining from (+Y, +Z) toward (-Y, -Z) at 45 degrees.
        let sun_dir = Vec3::new(0.0, -1.0, -1.0);
        let proj = window.projection_rows(sun_dir).unwrap();

        // Floor point (0, 0, -2) traces along L = (0, +1/sqrt2, +1/sqrt2) by t = 2*sqrt2 to (0, 2, 0).
        let ([u, v], t) = proj.eval_uv_t(Vec3::new(0.0, 0.0, -2.0));
        assert!((u - 0.5).abs() < 1e-5, "u={u}");
        assert!((v - 0.5).abs() < 1e-5, "v={v}");
        assert!((t - 2.0 * std::f32::consts::SQRT_2).abs() < 1e-4, "t={t}");
        assert!(proj.sample_uv(Vec3::new(0.0, 0.0, -2.0)).is_some());

        // Top-down image convention: top edge of window (y = 3) maps to v = 0, bottom (y = 1) to v = 1.
        let uv_top = proj.sample_uv(Vec3::new(0.0, 0.0, -3.0)).unwrap();
        assert!(
            (uv_top[0] - 0.5).abs() < 1e-5 && uv_top[1].abs() < 1e-5,
            "{uv_top:?}"
        );
        let uv_bottom = proj.sample_uv(Vec3::new(0.0, 0.0, -1.0)).unwrap();
        assert!(
            (uv_bottom[0] - 0.5).abs() < 1e-5 && (uv_bottom[1] - 1.0).abs() < 1e-5,
            "{uv_bottom:?}"
        );
        // Left edge (x = -1) maps to u = 0, right edge (x = +1) maps to u = 1.
        let uv_left = proj.sample_uv(Vec3::new(-1.0, 0.0, -2.0)).unwrap();
        assert!(
            uv_left[0].abs() < 1e-5 && (uv_left[1] - 0.5).abs() < 1e-5,
            "{uv_left:?}"
        );
        let uv_right = proj.sample_uv(Vec3::new(1.0, 0.0, -2.0)).unwrap();
        assert!(
            (uv_right[0] - 1.0).abs() < 1e-5 && (uv_right[1] - 0.5).abs() < 1e-5,
            "{uv_right:?}"
        );

        // Outside the aperture quad returns None.
        assert_eq!(proj.sample_uv(Vec3::new(1.2, 0.0, -2.0)), None);
        assert_eq!(proj.sample_uv(Vec3::new(0.0, 0.0, -3.2)), None);

        // Sunward point (0, 4, +2) has negative t: rejected when one_sided=true, accepted when false.
        let (_, t_sunward) = proj.eval_uv_t(Vec3::new(0.0, 4.0, 2.0));
        assert!(t_sunward < -2.0, "t_sunward={t_sunward}");
        assert_eq!(proj.sample_uv(Vec3::new(0.0, 4.0, 2.0)), None);
        let two_sided_proj = window
            .with_one_sided(false)
            .projection_rows(sun_dir)
            .unwrap();
        let uv_two = two_sided_proj.sample_uv(Vec3::new(0.0, 4.0, 2.0)).unwrap();
        assert!((uv_two[0] - 0.5).abs() < 1e-5 && (uv_two[1] - 0.5).abs() < 1e-5);

        // Sun shining from the opposite side (-Z toward +Z): downstream (+Z) still gets t > 0!
        let opp_proj = window.projection_rows(Vec3::new(0.0, -1.0, 1.0)).unwrap();
        let (uv_opp, t_opp) = opp_proj.eval_uv_t(Vec3::new(0.0, 0.0, 2.0));
        assert!(t_opp > 2.0 && (uv_opp[0] - 0.5).abs() < 1e-5 && (uv_opp[1] - 0.5).abs() < 1e-5);
        assert_eq!(opp_proj.sample_uv(Vec3::new(0.0, 4.0, -2.0)), None);

        // Sheared parallelogram aperture: verify exact ray-plane reconstruction P + t*L = Q(u, v).
        let sheared = DirectionalLightFilter::new(
            1,
            Vec3::new(1.5, 3.0, -0.5),
            Vec3::new(2.0, 0.5, 0.25),
            Vec3::new(0.6, 2.2, -0.4),
        );
        let dir = Vec3::new(-0.3, -0.8, -0.5);
        let l_unit = -dir.normalize();
        let s_proj = sheared.projection_rows(dir).unwrap();
        let p = Vec3::new(0.4, 0.2, -2.1);
        let ([su, sv], st) = s_proj.eval_uv_t(p);
        let lhs = p + l_unit * st;
        let rhs = sheared.center + sheared.u_axis * (su - 0.5) + sheared.v_axis * (0.5 - sv);
        assert!((lhs - rhs).length() < 1e-4, "lhs={lhs:?} rhs={rhs:?}");

        // Parallel/grazing sun, zero sun, and astronomical f32-overflowing coordinates return Err cleanly.
        assert!(window.projection_rows(Vec3::new(1.0, 0.0, 0.0)).is_err());
        assert!(window.projection_rows(Vec3::new(0.0, -1.0, 1e-5)).is_err());
        assert!(window.projection_rows(Vec3::ZERO).is_err());
        assert!(
            window
                .projection_rows(Vec3::new(f32::NAN, -1.0, 0.0))
                .is_err()
        );
        let huge = DirectionalLightFilter::new(
            1,
            Vec3::new(1e36, 0.0, 0.0),
            Vec3::new(1e-3, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
        );
        assert!(huge.projection_rows(Vec3::new(0.0, 0.0, -1.0)).is_err());

        // SurfaceShader snippets cannot shadow or reference internal light filter symbols.
        for forbidden in ["sun_light_filter_tex", "sample_sun_light_filter"] {
            let src = format!(
                "fn eval_surface(in: SurfaceInput) -> SurfaceOutput {{ \
                    let {forbidden} = 1.0; \
                    return surface_output_from_input(in); \
                }}"
            );
            assert!(
                crate::surface_shader::SurfaceShaderData::new(src).is_err(),
                "SurfaceShader must reject reserved symbol `{forbidden}`"
            );
        }
    }

    #[test]
    fn surface_field_validation_hashing_serde_and_inspect() {
        let base = Frame::default();
        let base_hash = base.ir_hash().unwrap();
        let base_inspect = base.to_inspect_json(64, 64).unwrap();
        assert!(base_inspect.get("surface_field").is_none());
        let base_json = serde_json::to_string(&base).unwrap();
        assert!(!base_json.contains("surface_field"));

        // Linear RGBA8 texture with A = 0 (pure simulation channel, must pass validation).
        let linear_tex = TextureData::from_rgba_linear(
            2,
            2,
            vec![
                255, 128, 64, 0, // (0,0)
                128, 64, 32, 0, // (1,0)
                64, 32, 16, 0, // (0,1)
                32, 16, 8, 0, // (1,1)
            ],
        )
        .unwrap();
        let srgb_tex = TextureData::from_rgba_srgb(1, 1, vec![255, 255, 255, 255]).unwrap();

        let cfg = SurfaceFieldConfig::world_xz(7, [-4.0, -2.0], [4.0, 6.0]);
        let mut framed = Frame::default();
        framed.textures.insert(7, linear_tex.clone());
        framed.surface_field = Some(cfg);
        framed.validate().unwrap();
        let hash_a = framed.ir_hash().unwrap();
        assert_ne!(hash_a, base_hash);

        let inspect = framed.to_inspect_json(64, 64).unwrap();
        assert_eq!(inspect["surface_field"]["texture"], 7);
        assert_eq!(inspect["surface_field"]["origin"], json!([-4.0, 0.0, -2.0]));
        assert_eq!(inspect["surface_field"]["u_axis"], json!([8.0, 0.0, 0.0]));
        assert_eq!(inspect["surface_field"]["v_axis"], json!([0.0, 0.0, 8.0]));

        // JSON round-trip preserves exact fields & ir_hash, and deny_unknown_fields rejects typos.
        let encoded = serde_json::to_string(&framed).unwrap();
        let decoded: Frame = serde_json::from_str(&encoded).unwrap();
        assert_eq!(decoded.surface_field, Some(cfg));
        assert_eq!(decoded.ir_hash().unwrap(), hash_a);
        let bad_json =
            r#"{"texture":7,"origin":[0,0,0],"u_axis":[1,0,0],"v_axis":[0,0,1],"extra":1}"#;
        assert!(serde_json::from_str::<SurfaceFieldConfig>(bad_json).is_err());

        // Negative zero in origin/axes hashes bit-identically to +0.0.
        let mut neg_zero = framed.clone();
        neg_zero.surface_field = Some(SurfaceFieldConfig::new(
            7,
            Vec3::new(-4.0, -0.0, -2.0),
            Vec3::new(8.0, -0.0, -0.0),
            Vec3::new(-0.0, -0.0, 8.0),
        ));
        assert_eq!(neg_zero.ir_hash().unwrap(), hash_a);

        // Changing origin or axis span changes ir_hash.
        let mut shifted = framed.clone();
        shifted.surface_field = Some(SurfaceFieldConfig::world_xz(7, [-3.0, -2.0], [5.0, 6.0]));
        assert_ne!(shifted.ir_hash().unwrap(), hash_a);

        // clear_for_reuse resets surface_field to None.
        let mut cleared = framed.clone();
        cleared.clear_for_reuse();
        assert_eq!(cleared.surface_field, None);
        assert_eq!(cleared.ir_hash().unwrap(), base_hash);

        // Missing texture key rejected with E-RENDER.
        let mut missing = Frame::default();
        missing.textures.insert(9, linear_tex.clone());
        missing.surface_field = Some(cfg);
        let err = missing.validate().unwrap_err();
        assert_eq!(err.code, "E-RENDER");
        assert!(err.message.contains("missing texture key 7"));

        // Srgb texture rejected with prescriptive E-RENDER (must be Linear).
        let mut bad_space = Frame::default();
        bad_space.textures.insert(7, srgb_tex.clone());
        bad_space.surface_field = Some(cfg);
        let err = bad_space.validate().unwrap_err();
        assert_eq!(err.code, "E-RENDER");
        assert!(
            err.message.contains("Linear"),
            "expected Linear error, got: {}",
            err.message
        );

        // Degenerate/non-finite/overflowing domains rejected cleanly.
        let bad_configs = [
            SurfaceFieldConfig::new(7, Vec3::new(f32::NAN, 0.0, 0.0), Vec3::X, Vec3::Z),
            SurfaceFieldConfig::new(7, Vec3::new(f32::INFINITY, 0.0, 0.0), Vec3::X, Vec3::Z),
            SurfaceFieldConfig::new(7, Vec3::ZERO, Vec3::new(f32::NAN, 0.0, 0.0), Vec3::Z),
            SurfaceFieldConfig::new(
                7,
                Vec3::ZERO,
                Vec3::X,
                Vec3::new(0.0, 0.0, f32::NEG_INFINITY),
            ),
            SurfaceFieldConfig::new(7, Vec3::ZERO, Vec3::new(1e-5, 0.0, 0.0), Vec3::Z),
            SurfaceFieldConfig::new(7, Vec3::ZERO, Vec3::X, Vec3::new(0.0, 0.0, 1e-5)),
            SurfaceFieldConfig::new(
                7,
                Vec3::ZERO,
                Vec3::new(5e-4, 0.0, 0.0),
                Vec3::new(0.0, 0.0, 5e-4),
            ), // area = 2.5e-7 < MIN_SURFACE_FIELD_AREA (1e-6)
            SurfaceFieldConfig::new(
                7,
                Vec3::ZERO,
                Vec3::new(10.0, 0.0, 0.0),
                Vec3::new(10.0, 0.0, 1e-3),
            ), // sin(angle) ~= 1e-4 < 1e-3
            SurfaceFieldConfig::new(
                7,
                Vec3::new(1e36, 0.0, 0.0),
                Vec3::new(1e-3, 0.0, 0.0),
                Vec3::new(0.0, 0.0, 1.0),
            ), // -row_u.dot(origin) overflows f32
            SurfaceFieldConfig::new(
                7,
                Vec3::ZERO,
                Vec3::new(1e38, 0.0, 0.0),
                Vec3::new(0.0, 0.0, 1e38),
            ), // 1/1e38 < f32::MIN_POSITIVE subnormalizes on FTZ GPUs
        ];
        for bad in bad_configs {
            let mut f = Frame::default();
            f.textures.insert(7, linear_tex.clone());
            f.surface_field = Some(bad);
            let err = f.validate().unwrap_err();
            assert_eq!(err.code, "E-RENDER");
            assert!(err.message.contains("surface_field"), "{err}");
            assert!(bad.projection_rows().is_err());
        }
        // Valid slightly tilted domain whose normal has a tiny single component must still pass
        // because row vector norms are O(1) >> f32::MIN_POSITIVE.
        let tiny_tilt = SurfaceFieldConfig::new(
            7,
            Vec3::ZERO,
            Vec3::new(1.0, 1e-39, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
        );
        assert!(tiny_tilt.projection_rows().is_ok());

        // Frame texture budget: counts once toward MAX_FRAME_TEXTURES, no double-count when shared.
        let mut at_budget = Frame::default();
        for k in 0..(MAX_FRAME_TEXTURES as u64) {
            at_budget.textures.insert(k, linear_tex.clone());
        }
        at_budget.surface_field = Some(SurfaceFieldConfig::world_xz(0, [-1.0, -1.0], [1.0, 1.0]));
        for k in 0..(MAX_FRAME_TEXTURES as u64) {
            at_budget.instances.push(Instance::new(
                k + 1,
                format!("m{k}"),
                Primitive::Cube {
                    half_extents: Vec3::splat(0.25),
                },
                Vec3::new(k as f32, 0.0, 0.0),
                Material::default().with_normal_texture(k, 1.0),
            ));
        }
        // Key 0 is shared by surface_field and instance 0, so distinct count is MAX_FRAME_TEXTURES.
        at_budget.validate().unwrap();

        let mut over_budget = at_budget.clone();
        let extra_key = MAX_FRAME_TEXTURES as u64;
        over_budget.textures.insert(extra_key, linear_tex);
        over_budget.surface_field = Some(SurfaceFieldConfig::world_xz(
            extra_key,
            [-1.0, -1.0],
            [1.0, 1.0],
        ));
        let err = over_budget.validate().unwrap_err();
        assert_eq!(err.code, "E-RENDER");
        assert!(err.message.contains("maximum"));
    }

    #[test]
    fn surface_field_projection_math_and_reserved_symbols() {
        // Axis-aligned world XZ grid: [-2, 6] x [-4, 4] (span 8 x 8).
        let xz = SurfaceFieldConfig::world_xz(1, [-2.0, -4.0], [6.0, 4.0]);
        let proj = xz.projection_rows().unwrap();
        let corners = [
            (Vec3::new(-2.0, 0.0, -4.0), [0.0, 0.0]),
            (Vec3::new(6.0, 0.0, -4.0), [1.0, 0.0]),
            (Vec3::new(-2.0, 0.0, 4.0), [0.0, 1.0]),
            (Vec3::new(6.0, 0.0, 4.0), [1.0, 1.0]),
            (Vec3::new(2.0, 12.5, 0.0), [0.5, 0.5]),
            (Vec3::new(2.0, -7.25, 0.0), [0.5, 0.5]),
        ];
        for (p, exp) in corners {
            let uv = proj.eval_uv(p);
            assert!(
                (uv[0] - exp[0]).abs() < 1e-6 && (uv[1] - exp[1]).abs() < 1e-6,
                "p={p:?} uv={uv:?} exp={exp:?}"
            );
        }
        // Out-of-bounds points clamp to [0, 1]^2; non-finite points return None.
        assert_eq!(
            proj.sample_uv_clamped(Vec3::new(-10.0, 3.0, 20.0)),
            Some([0.0, 1.0])
        );
        assert_eq!(
            proj.sample_uv_clamped(Vec3::new(100.0, -5.0, -100.0)),
            Some([1.0, 0.0])
        );
        assert_eq!(proj.sample_uv_clamped(Vec3::new(f32::NAN, 0.0, 0.0)), None);

        // Reversed Z bounds (+Z at v = 0, -Z at v = 1) work cleanly.
        let flip_z = SurfaceFieldConfig::world_xz(1, [-5.0, 5.0], [5.0, -5.0]);
        let flip_proj = flip_z.projection_rows().unwrap();
        assert_eq!(
            flip_proj.sample_uv_clamped(Vec3::new(-5.0, 0.0, 5.0)),
            Some([0.0, 0.0])
        );
        assert_eq!(
            flip_proj.sample_uv_clamped(Vec3::new(5.0, 0.0, -5.0)),
            Some([1.0, 1.0])
        );

        // Arbitrary 3D tilted and sheared parallelogram: verify orthogonal projection Q(u,v) + h*n == P.
        let tilted = SurfaceFieldConfig::new(
            1,
            Vec3::new(1.5, -0.5, 2.0),
            Vec3::new(3.0, 0.8, 0.5),
            Vec3::new(0.9, -0.4, 2.5),
        );
        let t_proj = tilted.projection_rows().unwrap();
        let n_unit = tilted.u_axis.cross(tilted.v_axis).normalize();
        let p = tilted.origin + tilted.u_axis * 0.35 + tilted.v_axis * 0.72 + n_unit * 4.2;
        let [u, v] = t_proj.eval_uv(p);
        assert!((u - 0.35).abs() < 1e-5, "u={u}");
        assert!((v - 0.72).abs() < 1e-5, "v={v}");
        let q = tilted.origin + tilted.u_axis * u + tilted.v_axis * v;
        assert!(
            ((p - q) - n_unit * (p - q).dot(n_unit)).length() < 1e-4,
            "residual must be purely orthogonal to plane"
        );

        // SurfaceShader snippets cannot shadow or reference packed PBR LUT or surface field symbols.
        for forbidden in ["pbr_lut_tex", "surface_field_tex", "sample_surface_field"] {
            let src = format!(
                "fn eval_surface(in: SurfaceInput) -> SurfaceOutput {{ \
                    let {forbidden} = 1.0; \
                    return surface_output_from_input(in); \
                }}"
            );
            assert!(
                crate::surface_shader::SurfaceShaderData::new(src).is_err(),
                "SurfaceShader must reject reserved symbol `{forbidden}`"
            );
        }
    }

    #[test]
    fn surface_shader_two_tier_budgets_inspect_trim_and_diagnostics() {
        use crate::surface_shader::{
            MAX_FRAME_SURFACE_SHADERS, MAX_REGISTERED_SURFACE_SHADER_BYTES,
            MAX_SURFACE_SHADER_BYTES, MAX_SURFACE_SHADERS, SurfaceShaderData,
        };

        assert_eq!(MAX_SURFACE_SHADERS, 64);
        assert_eq!(MAX_REGISTERED_SURFACE_SHADER_BYTES, 512 * 1024);
        assert_eq!(MAX_FRAME_SURFACE_SHADERS, 16);

        let make_shader = |id: u64| {
            SurfaceShaderData::new(format!(
                "fn eval_surface(i:SurfaceInput)->SurfaceOutput{{var o=surface_output_from_input(i);o.roughness={id}./32.;return o;}}"
            ))
            .unwrap()
        };

        // 1. Baseline frame with no surface shaders omits all surface-shader keys in to_inspect_json.
        let baseline = Frame::default();
        let baseline_hash = baseline.ir_hash().unwrap();
        let base_inspect = baseline.to_inspect_json(64, 64).unwrap();
        assert!(base_inspect.get("surface_shaders").is_none());
        assert!(base_inspect.get("surface_shader_count").is_none());
        assert!(
            base_inspect
                .get("referenced_surface_shader_count")
                .is_none()
        );
        assert!(base_inspect.get("max_surface_shaders").is_none());
        assert!(base_inspect.get("max_frame_surface_shaders").is_none());
        let mut empty_trim = baseline.clone();
        assert_eq!(empty_trim.retain_referenced_surface_shaders(), 0);
        assert_eq!(empty_trim.ir_hash().unwrap(), baseline_hash);

        // 2. Issue #228 exact repro: 17 registered (0..=16), 16 referenced (1..=16), key 0 unused.
        let mut repro = Frame::default();
        for id in 0..=16u64 {
            repro.surface_shaders.insert(id, make_shader(id));
            if id > 0 {
                repro.instances.push(Instance::new(
                    id,
                    "mat",
                    Primitive::cube(1.0, 0.1, 1.0),
                    Vec3::X * id as f32,
                    Material::matte_srgb(1.0, 1.0, 1.0, 0.5).with_surface_shader(id, [[0.0; 4]; 4]),
                ));
            }
        }
        // Now valid without manual pruning because registered (17 <= 64) and referenced (16 <= 16).
        repro
            .validate()
            .expect("17 registered / 16 referenced must validate");
        let untrimmed_hash = repro.ir_hash().unwrap();

        // Read-only budget inspection reports exact headroom without perturbing ir_hash.
        let budget = repro.surface_shader_budget();
        assert_eq!(budget.registered, 17);
        assert_eq!(budget.max_registered, MAX_SURFACE_SHADERS);
        assert_eq!(budget.referenced, 16);
        assert_eq!(budget.max_referenced, MAX_FRAME_SURFACE_SHADERS);
        assert_eq!(budget.unreferenced_keys, vec![0]);
        assert!(budget.missing_keys.is_empty());
        assert_eq!(budget.unreferenced_count(), 1);
        assert_eq!(budget.remaining_registered(), MAX_SURFACE_SHADERS - 17);
        assert_eq!(budget.remaining_referenced(), 0);
        assert!(budget.remaining_registered_bytes() < MAX_REGISTERED_SURFACE_SHADER_BYTES);
        assert!(budget.is_within_limits());
        assert_eq!(repro.ir_hash().unwrap(), untrimmed_hash);

        // Conditional to_inspect_json exposes registered vs referenced counts, per-shader status, and instance binding.
        let inspect = repro.to_inspect_json(64, 64).unwrap();
        assert_eq!(inspect["surface_shader_count"], 17);
        assert_eq!(inspect["referenced_surface_shader_count"], 16);
        assert_eq!(inspect["max_surface_shaders"], MAX_SURFACE_SHADERS);
        assert_eq!(
            inspect["max_frame_surface_shaders"],
            MAX_FRAME_SURFACE_SHADERS
        );
        let shader_entries = inspect["surface_shaders"].as_array().unwrap();
        assert_eq!(shader_entries.len(), 17);
        assert_eq!(shader_entries[0]["key"], 0);
        assert_eq!(shader_entries[0]["referenced"], false);
        assert_eq!(
            shader_entries[0]["byte_size"],
            repro.surface_shaders[&0].byte_size()
        );
        let h0 = repro.surface_shaders[&0].content_hash();
        assert_eq!(
            shader_entries[0]["content_hash"],
            format!("{:016x}{:016x}", h0[0], h0[1])
        );
        assert_eq!(shader_entries[1]["key"], 1);
        assert_eq!(shader_entries[1]["referenced"], true);
        assert_eq!(inspect["instances"][0]["surface_shader"], 1);

        // Explicit opt-in retain_referenced_surface_shaders trims key 0 and matches manual removal bit-for-bit.
        let mut manual = repro.clone();
        manual.surface_shaders.remove(&0);
        let manual_hash = manual.ir_hash().unwrap();
        assert_eq!(manual_hash, "550dbc51180f08ab");

        let removed = repro.retain_referenced_surface_shaders();
        assert_eq!(removed, 1);
        assert!(!repro.surface_shaders.contains_key(&0));
        assert_eq!(repro.surface_shaders.len(), 16);
        assert_eq!(repro.ir_hash().unwrap(), manual_hash);
        assert_ne!(repro.ir_hash().unwrap(), untrimmed_hash);
        // Second call is an idempotent no-op.
        assert_eq!(repro.retain_referenced_surface_shaders(), 0);
        assert_eq!(repro.ir_hash().unwrap(), manual_hash);

        // 3. Full persistent catalog at MAX_SURFACE_SHADERS (64) with duplicate instance references (32 instances -> 16 distinct keys).
        let mut full_catalog = Frame::default();
        for id in 0..(MAX_SURFACE_SHADERS as u64) {
            full_catalog.surface_shaders.insert(id, make_shader(id));
        }
        for idx in 0..32u64 {
            let shader_key = (idx % 16) + 1;
            full_catalog.instances.push(Instance::new(
                idx + 1,
                format!("inst_{idx}"),
                Primitive::cube(0.2, 0.2, 0.2),
                Vec3::X * idx as f32,
                Material::matte(0.5, 0.5, 0.5, 0.5).with_surface_shader(shader_key, [[0.0; 4]; 4]),
            ));
        }
        full_catalog
            .validate()
            .expect("64 registered / 16 distinct referenced must validate");
        let full_budget = full_catalog.surface_shader_budget();
        assert_eq!(full_budget.registered, MAX_SURFACE_SHADERS);
        assert_eq!(full_budget.referenced, 16);
        assert_eq!(full_budget.unreferenced_count(), MAX_SURFACE_SHADERS - 16);
        assert_eq!(full_budget.remaining_registered(), 0);
        assert_eq!(full_budget.remaining_referenced(), 0);
        assert!(full_budget.is_within_limits());
        // Serde round-trip succeeds at MAX_SURFACE_SHADERS.
        let full_json = serde_json::to_vec(&full_catalog).unwrap();
        let full_rt: Frame = serde_json::from_slice(&full_json).unwrap();
        assert_eq!(full_rt.ir_hash().unwrap(), full_catalog.ir_hash().unwrap());

        // 4. Negative: > MAX_SURFACE_SHADERS (65 registered, 16 referenced, 49 unreferenced) reports bounded sample + trim hint.
        let mut over_reg = full_catalog.clone();
        over_reg.surface_shaders.insert(999, make_shader(999));
        let over_reg_budget = over_reg.surface_shader_budget();
        assert!(!over_reg_budget.is_within_limits());
        assert_eq!(over_reg_budget.registered, MAX_SURFACE_SHADERS + 1);
        assert_eq!(over_reg_budget.unreferenced_count(), 49);
        let err = over_reg.validate().unwrap_err();
        assert_eq!(err.code, "E-RENDER");
        assert!(
            err.message.contains("65 registered surface shaders"),
            "{err}"
        );
        assert!(err.message.contains("maximum is 64"), "{err}");
        assert!(err.message.contains("referenced 16/16"), "{err}");
        assert!(err.message.contains("unreferenced 49"), "{err}");
        assert!(
            err.message
                .contains("unreferenced keys: [0, 17, 18, 19, 20, 21, 22, 23, ... (+41 more)]"),
            "{err}"
        );
        assert!(
            err.message.contains("retain_referenced_surface_shaders()"),
            "{err}"
        );
        let mut over_reg_missing = over_reg.clone();
        over_reg_missing.instances.push(Instance::new(
            777,
            "missing_ref",
            Primitive::cube(0.1, 0.1, 0.1),
            Vec3::ZERO,
            Material::matte(0.5, 0.5, 0.5, 0.5).with_surface_shader(8888, [[0.0; 4]; 4]),
        ));
        let err_missing = over_reg_missing.validate().unwrap_err();
        assert!(
            err_missing.message.contains("missing keys: [8888]"),
            "{err_missing}"
        );
        assert_eq!(over_reg.retain_referenced_surface_shaders(), 49);
        over_reg.validate().expect("trimmed frame must validate");

        // 5. Negative: > MAX_FRAME_SURFACE_SHADERS referenced (19 referenced out of 22 registered, 3 unreferenced).
        let mut over_ref = Frame::default();
        for id in 1..=19u64 {
            over_ref.surface_shaders.insert(id, make_shader(id));
            over_ref.instances.push(Instance::new(
                id,
                format!("r_{id}"),
                Primitive::cube(0.2, 0.2, 0.2),
                Vec3::X * id as f32,
                Material::matte(0.5, 0.5, 0.5, 0.5).with_surface_shader(id, [[0.0; 4]; 4]),
            ));
        }
        for unused in [100u64, 101, 102] {
            over_ref.surface_shaders.insert(unused, make_shader(unused));
        }
        let over_ref_budget = over_ref.surface_shader_budget();
        assert!(!over_ref_budget.is_within_limits());
        assert_eq!(over_ref_budget.referenced, 19);
        assert_eq!(over_ref_budget.unreferenced_keys, vec![100, 101, 102]);
        let err = over_ref.validate().unwrap_err();
        assert_eq!(err.code, "E-RENDER");
        // Must report exact full referenced total (19), not stop at 17.
        assert!(
            err.message
                .contains("references 19 distinct surface shaders"),
            "{err}"
        );
        assert!(err.message.contains("maximum is 16"), "{err}");
        assert!(err.message.contains("22/64 registered"), "{err}");
        assert!(
            err.message
                .contains("unreferenced 3, unreferenced keys: [100, 101, 102]"),
            "{err}"
        );
        assert!(err.message.contains("Material::surface_params"), "{err}");

        // With 0 unreferenced shaders, must not emit an empty `unreferenced keys: []` suffix.
        assert_eq!(over_ref.retain_referenced_surface_shaders(), 3);
        let err_no_unused = over_ref.validate().unwrap_err();
        assert!(
            err_no_unused
                .message
                .contains("19/64 registered, unreferenced 0)"),
            "{err_no_unused}"
        );
        assert!(!err_no_unused.message.contains("unreferenced keys:"));

        // 6. Aggregate byte bound: 32 x 16 KiB == 512 KiB passes; 33rd fails in both validate() and bounded serde.
        let prefix = "fn eval_surface(in: SurfaceInput) -> SurfaceOutput {\n//";
        let suffix = "\nreturn surface_output_from_input(in);\n}";
        let pad_len = MAX_SURFACE_SHADER_BYTES - prefix.len() - suffix.len();
        let max_shader =
            SurfaceShaderData::new(format!("{prefix}{}{suffix}", "a".repeat(pad_len))).unwrap();
        assert_eq!(max_shader.byte_size(), MAX_SURFACE_SHADER_BYTES);

        let mut byte_cap_frame = Frame::default();
        for id in 0..32u64 {
            byte_cap_frame
                .surface_shaders
                .insert(id, max_shader.clone());
        }
        byte_cap_frame.instances.push(Instance::new(
            1,
            "one",
            Primitive::cube(0.5, 0.5, 0.5),
            Vec3::ZERO,
            Material::matte(0.5, 0.5, 0.5, 0.5).with_surface_shader(0, [[0.0; 4]; 4]),
        ));
        byte_cap_frame
            .validate()
            .expect("exact 512 KiB registered surface shaders must validate");
        assert_eq!(
            byte_cap_frame
                .surface_shader_budget()
                .remaining_registered_bytes(),
            0
        );

        byte_cap_frame.surface_shaders.insert(32, make_shader(32));
        assert!(!byte_cap_frame.surface_shader_budget().is_within_limits());
        let byte_err = byte_cap_frame.validate().unwrap_err();
        assert_eq!(byte_err.code, "E-RENDER");
        assert!(
            byte_err
                .message
                .contains(&MAX_REGISTERED_SURFACE_SHADER_BYTES.to_string()),
            "{byte_err}"
        );
        assert!(byte_err.message.contains("unreferenced 32"), "{byte_err}");
        assert!(
            byte_err
                .message
                .contains("retain_referenced_surface_shaders()"),
            "{byte_err}"
        );
        // Bounded serde rejects oversized total bytes early.
        let over_bytes_json = serde_json::to_string(&byte_cap_frame).unwrap();
        let serde_err = serde_json::from_str::<Frame>(&over_bytes_json).unwrap_err();
        assert!(
            serde_err
                .to_string()
                .contains("MAX_REGISTERED_SURFACE_SHADER_BYTES"),
            "{serde_err}"
        );
        // Bounded serde rejects duplicate keys without silent overwrite.
        let dup_json = format!(
            "{{\"tick\":0,\"elapsed_s\":0.0,\"camera\":{},\"environment\":{},\"sun\":{},\"point_lights\":[],\"custom_meshes\":{{}},\"instances\":[],\"surface_shaders\":{{\"1\":{{\"source\":\"fn eval_surface(i:SurfaceInput)->SurfaceOutput{{return surface_output_from_input(i);}}\"}},\"1\":{{\"source\":\"fn eval_surface(i:SurfaceInput)->SurfaceOutput{{return surface_output_from_input(i);}}\"}}}}}}",
            serde_json::to_string(&baseline.camera).unwrap(),
            serde_json::to_string(&baseline.environment).unwrap(),
            serde_json::to_string(&baseline.sun).unwrap(),
        );
        let dup_err = serde_json::from_str::<Frame>(&dup_json).unwrap_err();
        assert!(
            dup_err
                .to_string()
                .contains("duplicate surface_shaders key 1"),
            "{dup_err}"
        );
        // Trimming unreferenced entries brings bytes back within budget.
        assert_eq!(byte_cap_frame.retain_referenced_surface_shaders(), 32);
        byte_cap_frame
            .validate()
            .expect("trimmed frame under byte cap must validate");

        // 7. Edge cases: all-unreferenced trim restores baseline hash; missing keys are reported and preserved.
        let mut all_unused = Frame::default();
        for id in 10..15u64 {
            all_unused.surface_shaders.insert(id, make_shader(id));
        }
        assert_ne!(all_unused.ir_hash().unwrap(), baseline_hash);
        assert_eq!(all_unused.retain_referenced_surface_shaders(), 5);
        assert_eq!(all_unused.ir_hash().unwrap(), baseline_hash);

        let mut with_missing = Frame::default();
        with_missing.surface_shaders.insert(1, make_shader(1));
        with_missing.surface_shaders.insert(2, make_shader(2));
        with_missing.instances.push(Instance::new(
            1,
            "ok",
            Primitive::cube(0.2, 0.2, 0.2),
            Vec3::ZERO,
            Material::matte(0.5, 0.5, 0.5, 0.5).with_surface_shader(1, [[0.0; 4]; 4]),
        ));
        with_missing.instances.push(Instance::new(
            2,
            "dangling",
            Primitive::cube(0.2, 0.2, 0.2),
            Vec3::X,
            Material::matte(0.5, 0.5, 0.5, 0.5).with_surface_shader(999, [[0.0; 4]; 4]),
        ));
        let mb = with_missing.surface_shader_budget();
        assert_eq!(mb.registered, 2);
        assert_eq!(mb.referenced, 1);
        assert_eq!(mb.unreferenced_keys, vec![2]);
        assert_eq!(mb.missing_keys, vec![999]);
        assert!(!mb.is_within_limits());
        assert_eq!(with_missing.retain_referenced_surface_shaders(), 1);
        assert!(with_missing.surface_shaders.contains_key(&1));
        assert!(!with_missing.surface_shaders.contains_key(&2));
        let miss_err = with_missing.validate().unwrap_err();
        assert!(
            miss_err
                .message
                .contains("references missing surface_shaders key 999"),
            "{miss_err}"
        );
    }
}
