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
            attenuation_distance: None,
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

        // Opt-in Beer-Lambert `attenuation_distance`: None preserves exact prior hash; Some(d)
        // mutates ir_hash, round-trips through serde, and sets is_default() == false even at factor 0.
        let mut f_dist = trans_frame.clone();
        f_dist.instances[0].material.transmission = f_dist.instances[0]
            .material
            .transmission
            .with_attenuation_distance(2.5);
        assert_eq!(
            f_dist.instances[0]
                .material
                .transmission
                .attenuation_distance,
            Some(2.5)
        );
        let h_dist = f_dist.ir_hash().unwrap();
        assert_ne!(h_dist, h_trans);
        let dist_json = serde_json::to_string(&f_dist.instances[0].material.transmission).unwrap();
        assert!(dist_json.contains("attenuation_distance"));
        let dist_rt: TransmissionConfig = serde_json::from_str(&dist_json).unwrap();
        assert_eq!(dist_rt, f_dist.instances[0].material.transmission);
        // Legacy JSON without `attenuation_distance` deserializes to None and matches h_trans.
        let legacy_json =
            serde_json::to_string(&trans_frame.instances[0].material.transmission).unwrap();
        assert!(!legacy_json.contains("attenuation_distance"));
        let legacy_rt: TransmissionConfig = serde_json::from_str(&legacy_json).unwrap();
        assert_eq!(legacy_rt.attenuation_distance, None);
        // Setting attenuation_distance at factor == 0 makes is_default() false and changes ir_hash.
        let mut f_dist_inactive = base.clone();
        f_dist_inactive.instances[0].material.transmission =
            TransmissionConfig::DEFAULT.with_attenuation_distance(1.0);
        assert!(
            !f_dist_inactive.instances[0]
                .material
                .transmission
                .is_default()
        );
        assert!(f_dist_inactive.validate().is_ok());
        assert_ne!(f_dist_inactive.ir_hash().unwrap(), base_hash);
        // Boundary min/max distances validate cleanly.
        assert!(
            TransmissionConfig::new(0.5, 1.333, 0.04)
                .with_attenuation_distance(crate::MIN_TRANSMISSION_ATTENUATION_DISTANCE)
                .validate("min_dist")
                .is_ok()
        );
        assert!(
            TransmissionConfig::new(0.5, 1.333, 0.04)
                .with_attenuation_distance(crate::MAX_TRANSMISSION_ATTENUATION_DISTANCE)
                .validate("max_dist")
                .is_ok()
        );

        // Clearing back to default restores exact baseline hash.
        let mut cleared = trans_frame.clone();
        cleared.instances[0].material.transmission = TransmissionConfig::DEFAULT;
        assert_eq!(cleared.ir_hash().unwrap(), base_hash);

        // 3. Negative bounds and invariant rejections (including alpha_cutoff + transmission & attenuation_distance).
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
            TransmissionConfig::new(0.5, 1.333, 0.04).with_attenuation_distance(0.0),
            TransmissionConfig::new(0.5, 1.333, 0.04).with_attenuation_distance(-0.0),
            TransmissionConfig::new(0.5, 1.333, 0.04).with_attenuation_distance(-1.0),
            TransmissionConfig::new(0.5, 1.333, 0.04).with_attenuation_distance(f32::NAN),
            TransmissionConfig::new(0.5, 1.333, 0.04).with_attenuation_distance(f32::INFINITY),
            TransmissionConfig::new(0.5, 1.333, 0.04).with_attenuation_distance(f32::NEG_INFINITY),
            TransmissionConfig::new(0.5, 1.333, 0.04)
                .with_attenuation_distance(crate::MIN_TRANSMISSION_ATTENUATION_DISTANCE * 0.5),
            TransmissionConfig::new(0.5, 1.333, 0.04)
                .with_attenuation_distance(crate::MAX_TRANSMISSION_ATTENUATION_DISTANCE + 1.0),
            // Invalid attenuation_distance must still fail loudly even when factor == 0.0.
            TransmissionConfig::DEFAULT.with_attenuation_distance(0.0),
            TransmissionConfig::DEFAULT.with_attenuation_distance(f32::NAN),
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

        // Reserved Beer-Lambert WGSL symbols must fail SurfaceShaderData::new preflight.
        for sym in [
            "RefractionSample",
            "eval_beer_lambert_channel",
            "eval_beer_lambert",
        ] {
            let snippet = format!(
                "fn {sym}() -> f32 {{ return 1.0; }}\n\
                 fn eval_surface(in: SurfaceInput) -> SurfaceOutput {{ \
                 return surface_output_from_input(in); }}"
            );
            assert_eq!(
                crate::SurfaceShaderData::new(&snippet).unwrap_err().code,
                "E-RENDER",
                "reserved symbol {sym} must be rejected"
            );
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

    #[test]
    fn issue_259_texture_budget_and_order_independent_validation_errors() {
        assert_eq!(MAX_TEXTURE_BUDGET_LARGEST_KEYS, 16);
        assert_eq!(MAX_TEXTURE_BUDGET_MISSING_KEYS, 16);

        // 0. Default empty frame reports exact zeros and full headroom.
        let empty_budget = Frame::default().texture_budget();
        assert_eq!(empty_budget.registered_count, 0);
        assert_eq!(empty_budget.registered_bytes, 0);
        assert_eq!(empty_budget.referenced_count, 0);
        assert_eq!(empty_budget.referenced_bytes, 0);
        assert_eq!(empty_budget.missing_count, 0);
        assert!(empty_budget.missing_keys.is_empty());
        assert!(empty_budget.largest_referenced.is_empty());
        assert!(!empty_budget.largest_truncated());
        assert!(!empty_budget.missing_truncated());
        assert_eq!(empty_budget.remaining_registered_count(), MAX_TEXTURES);
        assert_eq!(
            empty_budget.remaining_registered_bytes(),
            MAX_REGISTERED_TEXTURE_BYTES as u64
        );
        assert_eq!(empty_budget.remaining_frame_count(), MAX_FRAME_TEXTURES);
        assert_eq!(
            empty_budget.remaining_frame_bytes(),
            MAX_FRAME_TEXTURE_BYTES as u64
        );
        assert!(empty_budget.is_within_limits());

        let full = TextureData::from_rgba_srgb(1024, 1024, vec![127; 4 * 1024 * 1024]).unwrap();
        let dot = TextureData::from_rgba_srgb(1, 1, vec![127; 4]).unwrap();
        let lin_dot = TextureData::from_rgba_linear(1, 1, vec![128, 128, 255, 255]).unwrap();

        // 1. Exact Issue #259 repro: 34 distinct referenced keys (33 × 4 MiB + 1 × 4 B = 138,412,036 B,
        //    over MAX_FRAME_TEXTURE_BYTES by 4,194,308 B). Swapping the last two instances must yield
        //    identical TextureBudget and identical validate() / to_inspect_json() / ir_hash() errors.
        let mut repro = Frame::default();
        for key in 0..34u64 {
            repro
                .textures
                .insert(key, if key == 32 { dot.clone() } else { full.clone() });
            repro.instances.push(Instance::new(
                key,
                "sample",
                Primitive::cube(1.0, 1.0, 1.0),
                Vec3::ZERO,
                Material::default().with_base_color_texture(key, [1.0; 2], [0.0; 2]),
            ));
        }

        let budget_a = repro.texture_budget();
        let val_a = repro.validate().unwrap_err();
        let insp_a = repro.to_inspect_json(64, 64).unwrap_err();
        let hash_a = repro.ir_hash().unwrap_err();

        repro.instances.swap(32, 33);

        let budget_b = repro.texture_budget();
        let val_b = repro.validate().unwrap_err();
        let insp_b = repro.to_inspect_json(64, 64).unwrap_err();
        let hash_b = repro.ir_hash().unwrap_err();

        assert_eq!(budget_a, budget_b);
        assert_eq!(budget_a.registered_count, 34);
        assert_eq!(budget_a.max_registered_count, MAX_TEXTURES);
        assert_eq!(budget_a.registered_bytes, 138_412_036);
        assert_eq!(
            budget_a.max_registered_bytes,
            MAX_REGISTERED_TEXTURE_BYTES as u64
        );
        assert_eq!(budget_a.referenced_count, 34);
        assert_eq!(budget_a.max_frame_count, MAX_FRAME_TEXTURES);
        assert_eq!(budget_a.referenced_bytes, 138_412_036);
        assert_eq!(budget_a.max_frame_bytes, MAX_FRAME_TEXTURE_BYTES as u64);
        assert_eq!(budget_a.over_budget_bytes(), 4_194_308);
        assert_eq!(budget_a.over_registered_bytes(), 0);
        assert_eq!(budget_a.over_frame_count(), 0);
        assert_eq!(budget_a.over_registered_count(), 0);
        assert_eq!(budget_a.remaining_registered_count(), MAX_TEXTURES - 34);
        assert_eq!(
            budget_a.remaining_registered_bytes(),
            MAX_REGISTERED_TEXTURE_BYTES as u64 - 138_412_036
        );
        assert_eq!(budget_a.remaining_frame_count(), MAX_FRAME_TEXTURES - 34);
        assert_eq!(budget_a.remaining_frame_bytes(), 0);
        assert_eq!(budget_a.missing_count, 0);
        assert!(budget_a.missing_keys.is_empty());
        assert!(!budget_a.missing_truncated());
        assert!(!budget_a.is_within_limits());
        assert!(budget_a.largest_truncated());
        assert_eq!(
            budget_a.largest_referenced.len(),
            MAX_TEXTURE_BUDGET_LARGEST_KEYS
        );
        for (idx, entry) in budget_a.largest_referenced.iter().enumerate() {
            assert_eq!(entry.key, idx as u64);
            assert_eq!(entry.width, 1024);
            assert_eq!(entry.height, 1024);
            assert_eq!(entry.color_space, TextureColorSpace::Srgb);
            assert_eq!(entry.bytes, 4_194_304);
        }

        // Order-independent exact validation diagnostics across all entrypoints.
        assert_eq!(val_a.code, "E-RENDER");
        assert_eq!(val_a.message, val_b.message);
        assert_eq!(val_a.message, insp_a.message);
        assert_eq!(val_a.message, insp_b.message);
        assert_eq!(val_a.message, hash_a.message);
        assert_eq!(val_a.message, hash_b.message);
        assert!(
            val_a
                .message
                .contains("frame references 34 distinct textures (138412036 bytes, over byte limit by 4194308 bytes)"),
            "{}",
            val_a.message
        );
        assert!(
            val_a
                .message
                .contains("registered 34/256 textures (138412036/268435456 bytes)"),
            "{}",
            val_a.message
        );
        assert!(
            val_a
                .message
                .contains("largest referenced keys: [0 (4194304 B), 1 (4194304 B)"),
            "{}",
            val_a.message
        );
        assert!(
            val_a.message.contains("... (+26 more)"),
            "{}",
            val_a.message
        );

        // Serde JSON round-trip of TextureBudget & TextureBudgetEntry.
        let budget_json = serde_json::to_string(&budget_a).unwrap();
        let budget_roundtrip: TextureBudget = serde_json::from_str(&budget_json).unwrap();
        assert_eq!(budget_roundtrip, budget_a);

        // 2. All 8 texture slot sources + cross-slot deduplication + unreferenced catalog entry
        //    + zero Frame::ir_hash() perturbation + deterministic `(bytes DESC, key ASC)` tie-breaks.
        let mut all_slots = Frame::default();
        let srgb_sz = |w: u32, h: u32| {
            TextureData::from_rgba_srgb(w, h, vec![200; (w * h * 4) as usize]).unwrap()
        };
        let lin_sz = |w: u32, h: u32| {
            TextureData::from_rgba_linear(w, h, vec![128; (w * h * 4) as usize]).unwrap()
        };
        // 8 referenced keys + 1 unreferenced key (200).
        all_slots.textures.insert(100, srgb_sz(2, 2)); // 16 B  - sun.light_filter
        all_slots.textures.insert(101, lin_sz(4, 2)); // 32 B  - surface_field + normal (shared)
        all_slots.textures.insert(102, srgb_sz(4, 4)); // 64 B  - base_color (shared across 2 instances)
        all_slots.textures.insert(103, lin_sz(2, 1)); // 8 B   - normal
        all_slots.textures.insert(104, lin_sz(3, 2)); // 24 B  - metallic_roughness
        all_slots.textures.insert(105, srgb_sz(4, 2)); // 32 B  - emissive (ties 101 by bytes; 101 < 105)
        all_slots.textures.insert(106, lin_sz(1, 1)); // 4 B   - micro_detail
        all_slots.textures.insert(107, lin_sz(8, 2)); // 64 B  - lightmap (ties 102 by bytes; 102 < 107)
        all_slots.textures.insert(200, srgb_sz(16, 16)); // 1024 B - unreferenced

        all_slots.sun.light_filter = Some(DirectionalLightFilter::new(
            100,
            Vec3::new(0.0, 2.0, 0.0),
            Vec3::new(2.0, 0.0, 0.0),
            Vec3::new(0.0, 2.0, 0.0),
        ));
        all_slots.surface_field = Some(SurfaceFieldConfig::world_xz(101, [-2.0, -2.0], [2.0, 2.0]));
        all_slots.instances.push(Instance::new(
            1,
            "larger_ties_first",
            Primitive::cube(0.5, 0.5, 0.5),
            Vec3::ZERO,
            Material::default()
                .with_lightmap_texture(107, [1.0; 2], [0.0; 2])
                .with_emissive_texture(105, [1.0; 3])
                .with_micro_detail_texture(106, 4.0, 0.5),
        ));
        let full_mat = Material::default()
            .with_base_color_texture(102, [1.0; 2], [0.0; 2])
            .with_normal_texture(103, 1.0)
            .with_metallic_roughness_texture(104)
            .with_emissive_texture(105, [1.0; 3])
            .with_micro_detail_texture(106, 4.0, 0.5)
            .with_lightmap_texture(107, [1.0; 2], [0.0; 2]);
        assert_eq!(
            full_mat.texture_keys(),
            [
                Some(102),
                Some(103),
                Some(104),
                Some(105),
                Some(106),
                Some(107)
            ]
        );
        all_slots.instances.push(Instance::new(
            2,
            "full",
            Primitive::cube(0.5, 0.5, 0.5),
            Vec3::X * 2.0,
            full_mat,
        ));
        all_slots.instances.push(Instance::new(
            3,
            "shared",
            Primitive::cube(0.5, 0.5, 0.5),
            Vec3::X * 4.0,
            Material::default()
                .with_base_color_texture(102, [1.0; 2], [0.0; 2])
                .with_normal_texture(101, 1.0),
        ));

        let hash_before = all_slots.ir_hash().unwrap();
        let sb = all_slots.texture_budget();
        assert_eq!(all_slots.ir_hash().unwrap(), hash_before);
        assert!(sb.is_within_limits());
        assert_eq!(sb.registered_count, 9);
        assert_eq!(
            sb.registered_bytes,
            16 + 32 + 64 + 8 + 24 + 32 + 4 + 64 + 1024
        );
        assert_eq!(sb.referenced_count, 8);
        assert_eq!(sb.referenced_bytes, 16 + 32 + 64 + 8 + 24 + 32 + 4 + 64);
        assert!(!sb.largest_truncated());
        assert_eq!(
            sb.largest_referenced,
            vec![
                TextureBudgetEntry {
                    key: 102,
                    width: 4,
                    height: 4,
                    color_space: TextureColorSpace::Srgb,
                    bytes: 64,
                },
                TextureBudgetEntry {
                    key: 107,
                    width: 8,
                    height: 2,
                    color_space: TextureColorSpace::Linear,
                    bytes: 64,
                },
                TextureBudgetEntry {
                    key: 101,
                    width: 4,
                    height: 2,
                    color_space: TextureColorSpace::Linear,
                    bytes: 32,
                },
                TextureBudgetEntry {
                    key: 105,
                    width: 4,
                    height: 2,
                    color_space: TextureColorSpace::Srgb,
                    bytes: 32,
                },
                TextureBudgetEntry {
                    key: 104,
                    width: 3,
                    height: 2,
                    color_space: TextureColorSpace::Linear,
                    bytes: 24,
                },
                TextureBudgetEntry {
                    key: 100,
                    width: 2,
                    height: 2,
                    color_space: TextureColorSpace::Srgb,
                    bytes: 16,
                },
                TextureBudgetEntry {
                    key: 103,
                    width: 2,
                    height: 1,
                    color_space: TextureColorSpace::Linear,
                    bytes: 8,
                },
                TextureBudgetEntry {
                    key: 106,
                    width: 1,
                    height: 1,
                    color_space: TextureColorSpace::Linear,
                    bytes: 4,
                },
            ]
        );

        // 3. Exact 16-entry boundaries (`largest_truncated()` and `missing_truncated()` 16 -> 17)
        //    AND non-vacuous top-16 eviction (`pop()`) when larger textures sit at higher keys `>= 16`.
        let mut exact_16 = Frame::default();
        for k in 0..16u64 {
            exact_16.textures.insert(k, dot.clone());
            exact_16.instances.push(Instance::new(
                k,
                "k",
                Primitive::cube(0.5, 0.5, 0.5),
                Vec3::ZERO,
                Material::default().with_base_color_texture(k, [1.0; 2], [0.0; 2]),
            ));
        }
        let b16 = exact_16.texture_budget();
        assert_eq!(b16.largest_referenced.len(), 16);
        assert!(!b16.largest_truncated());
        exact_16.textures.insert(16, dot.clone());
        exact_16.instances.push(Instance::new(
            16,
            "k16",
            Primitive::cube(0.5, 0.5, 0.5),
            Vec3::ZERO,
            Material::default().with_base_color_texture(16, [1.0; 2], [0.0; 2]),
        ));
        let b17 = exact_16.texture_budget();
        assert_eq!(b17.largest_referenced.len(), 16);
        assert!(b17.largest_truncated());

        // Top-16 eviction: keys 0..16 are small (4 B); higher keys 16..34 force repeated
        // insertions at front, middle, and tail plus pop() eviction, while key 32 ties slot 15
        // (`16 B`) and must NOT evict lower key 25 (and key 33 at 32 B later evicts key 25).
        let mut evict = Frame::default();
        for k in 0..16u64 {
            evict.textures.insert(k, dot.clone()); // 4 B Srgb
            evict.instances.push(Instance::new(
                k,
                "small",
                Primitive::cube(0.5, 0.5, 0.5),
                Vec3::ZERO,
                Material::default().with_base_color_texture(k, [1.0; 2], [0.0; 2]),
            ));
        }
        for k in 16..26u64 {
            evict.textures.insert(k, srgb_sz(2, 2)); // 16 B Srgb
            evict.instances.push(Instance::new(
                k,
                "mid16",
                Primitive::cube(0.5, 0.5, 0.5),
                Vec3::ZERO,
                Material::default().with_base_color_texture(k, [1.0; 2], [0.0; 2]),
            ));
        }
        for k in 26..30u64 {
            evict.textures.insert(k, lin_sz(4, 4)); // 64 B Linear
            evict.instances.push(Instance::new(
                k,
                "lin64",
                Primitive::cube(0.5, 0.5, 0.5),
                Vec3::ZERO,
                Material::default().with_normal_texture(k, 1.0),
            ));
        }
        evict.textures.insert(30, srgb_sz(8, 8)); // 256 B Srgb (inserts at index 0)
        evict.textures.insert(31, lin_sz(8, 4)); // 128 B Linear (inserts at index 1)
        evict.textures.insert(32, srgb_sz(2, 2)); // 16 B Srgb (ties slot 15 key 25; must NOT evict)
        evict.textures.insert(33, srgb_sz(4, 2)); // 32 B Srgb (inserts at index 6, evicting key 25)
        evict.instances.push(Instance::new(
            30,
            "top0",
            Primitive::cube(0.5, 0.5, 0.5),
            Vec3::ZERO,
            Material::default().with_base_color_texture(30, [1.0; 2], [0.0; 2]),
        ));
        evict.instances.push(Instance::new(
            31,
            "top1",
            Primitive::cube(0.5, 0.5, 0.5),
            Vec3::ZERO,
            Material::default().with_normal_texture(31, 1.0),
        ));
        evict.instances.push(Instance::new(
            32,
            "tie_tail",
            Primitive::cube(0.5, 0.5, 0.5),
            Vec3::ZERO,
            Material::default().with_base_color_texture(32, [1.0; 2], [0.0; 2]),
        ));
        evict.instances.push(Instance::new(
            33,
            "mid32",
            Primitive::cube(0.5, 0.5, 0.5),
            Vec3::ZERO,
            Material::default().with_base_color_texture(33, [1.0; 2], [0.0; 2]),
        ));
        let bev = evict.texture_budget();
        assert_eq!(bev.referenced_count, 34);
        assert!(bev.largest_truncated());
        let mut expected_evict = vec![
            TextureBudgetEntry {
                key: 30,
                width: 8,
                height: 8,
                color_space: TextureColorSpace::Srgb,
                bytes: 256,
            },
            TextureBudgetEntry {
                key: 31,
                width: 8,
                height: 4,
                color_space: TextureColorSpace::Linear,
                bytes: 128,
            },
            TextureBudgetEntry {
                key: 26,
                width: 4,
                height: 4,
                color_space: TextureColorSpace::Linear,
                bytes: 64,
            },
            TextureBudgetEntry {
                key: 27,
                width: 4,
                height: 4,
                color_space: TextureColorSpace::Linear,
                bytes: 64,
            },
            TextureBudgetEntry {
                key: 28,
                width: 4,
                height: 4,
                color_space: TextureColorSpace::Linear,
                bytes: 64,
            },
            TextureBudgetEntry {
                key: 29,
                width: 4,
                height: 4,
                color_space: TextureColorSpace::Linear,
                bytes: 64,
            },
            TextureBudgetEntry {
                key: 33,
                width: 4,
                height: 2,
                color_space: TextureColorSpace::Srgb,
                bytes: 32,
            },
        ];
        for k in 16..25u64 {
            expected_evict.push(TextureBudgetEntry {
                key: k,
                width: 2,
                height: 2,
                color_space: TextureColorSpace::Srgb,
                bytes: 16,
            });
        }
        assert_eq!(expected_evict.len(), MAX_TEXTURE_BUDGET_LARGEST_KEYS);
        assert_eq!(bev.largest_referenced, expected_evict);

        // Over-budget eviction in validate(): 16 small keys (0..16) followed by 33 × 4 MiB keys (16..49).
        let mut evict_over = Frame::default();
        for k in 0..49u64 {
            evict_over
                .textures
                .insert(k, if k < 16 { dot.clone() } else { full.clone() });
            evict_over.instances.push(Instance::new(
                k,
                "eo",
                Primitive::cube(0.5, 0.5, 0.5),
                Vec3::ZERO,
                Material::default().with_base_color_texture(k, [1.0; 2], [0.0; 2]),
            ));
        }
        let err_eo = evict_over.validate().unwrap_err().message;
        assert!(
            err_eo.contains(
                "largest referenced keys: [16 (4194304 B), 17 (4194304 B), 18 (4194304 B), 19 (4194304 B), 20 (4194304 B), 21 (4194304 B), 22 (4194304 B), 23 (4194304 B), ... (+41 more)]"
            ),
            "{err_eo}"
        );

        // Exact 16 -> 17 missing_truncated() boundary.
        let mut miss_boundary = Frame::default();
        for k in 0..16u64 {
            miss_boundary.instances.push(Instance::new(
                k,
                "m",
                Primitive::cube(0.5, 0.5, 0.5),
                Vec3::ZERO,
                Material::default().with_base_color_texture(500 + k, [1.0; 2], [0.0; 2]),
            ));
        }
        let bm16 = miss_boundary.texture_budget();
        assert_eq!(bm16.missing_count, 16);
        assert_eq!(bm16.missing_keys.len(), 16);
        assert!(!bm16.missing_truncated());
        miss_boundary.instances.push(Instance::new(
            16,
            "m16",
            Primitive::cube(0.5, 0.5, 0.5),
            Vec3::ZERO,
            Material::default().with_base_color_texture(516, [1.0; 2], [0.0; 2]),
        ));
        let bm17 = miss_boundary.texture_budget();
        assert_eq!(bm17.missing_count, 17);
        assert_eq!(bm17.missing_keys.len(), 16);
        assert!(bm17.missing_truncated());

        // 4. Pre-validation resilience: invalid camera, wrong color spaces, and 20 missing keys
        //    inserted out of order must not panic, emit exact bounded sorted missing telemetry,
        //    and round-trip cleanly through JSON.
        let mut broken = Frame::default();
        broken.camera.fov_y_deg = f32::NAN;
        broken.textures.insert(5, dot.clone()); // Srgb bound to Linear surface_field & normal
        broken.surface_field = Some(SurfaceFieldConfig::world_xz(5, [-1.0, -1.0], [1.0, 1.0]));
        broken.sun.light_filter = Some(DirectionalLightFilter::new(
            999,
            Vec3::ZERO,
            Vec3::X,
            Vec3::Y,
        ));
        for k in (1000..1019u64).rev() {
            broken.instances.push(Instance::new(
                k,
                "missing",
                Primitive::cube(0.5, 0.5, 0.5),
                Vec3::ZERO,
                Material::default()
                    .with_normal_texture(5, 1.0)
                    .with_base_color_texture(k, [1.0; 2], [0.0; 2]),
            ));
        }
        let bb = broken.texture_budget();
        assert_eq!(bb.registered_count, 1);
        assert_eq!(bb.referenced_count, 1);
        assert_eq!(bb.referenced_bytes, 4);
        assert_eq!(bb.missing_count, 20);
        assert!(bb.missing_truncated());
        assert_eq!(bb.missing_keys, (999..1015u64).collect::<Vec<_>>());
        assert!(!bb.is_within_limits());
        let bb_rt: TextureBudget =
            serde_json::from_str(&serde_json::to_string(&bb).unwrap()).unwrap();
        assert_eq!(bb_rt, bb);

        // Forged TextureBudget with missing_count == 0 but non-empty missing_keys fails is_within_limits.
        let mut forged = b16;
        forged.missing_keys.push(42);
        assert!(!forged.is_within_limits());

        // 5. Cross-arch >4 GiB (`> u32::MAX`) byte exactness using 65 Arc-cloned 64 MiB textures
        //    (only 64 MiB actual heap RAM; exact `u64` math on both 64-bit native and 32-bit wasm32).
        let max_tex = TextureData::from_rgba_srgb(
            MAX_TEXTURE_DIMENSION,
            MAX_TEXTURE_DIMENSION,
            vec![0; MAX_TEXTURE_BYTES],
        )
        .unwrap();
        let mut over_4gib = Frame::default();
        for k in 0..65u64 {
            over_4gib.textures.insert(k, max_tex.clone());
            over_4gib.instances.push(Instance::new(
                k,
                "big",
                Primitive::cube(0.5, 0.5, 0.5),
                Vec3::ZERO,
                Material::default().with_base_color_texture(k, [1.0; 2], [0.0; 2]),
            ));
        }
        let b4g = over_4gib.texture_budget();
        let expected_4g = 65u64 * MAX_TEXTURE_BYTES as u64; // 4_362_076_160 > u32::MAX
        assert!(expected_4g > u64::from(u32::MAX));
        assert_eq!(b4g.registered_bytes, expected_4g);
        assert_eq!(b4g.referenced_bytes, expected_4g);
        assert_eq!(
            b4g.over_budget_bytes(),
            expected_4g - MAX_FRAME_TEXTURE_BYTES as u64
        );
        assert_eq!(
            b4g.over_registered_bytes(),
            expected_4g - MAX_REGISTERED_TEXTURE_BYTES as u64
        );
        assert_eq!(b4g.remaining_registered_bytes(), 0);
        assert_eq!(b4g.remaining_frame_bytes(), 0);
        assert!(!b4g.is_within_limits());
        let b4g_rt: TextureBudget =
            serde_json::from_str(&serde_json::to_string(&b4g).unwrap()).unwrap();
        assert_eq!(b4g_rt, b4g);
        let err_4g = over_4gib.validate().unwrap_err().message;
        assert!(
            err_4g.contains(
                "registered texture bytes total 4362076160 (over byte limit by 4093640704 bytes"
            ),
            "{err_4g}"
        );

        // 6. Exact limit boundaries (`validate()` passes and `is_within_limits() == true`) plus
        //    cold error diagnostics for MAX_TEXTURES (+1 singular & +2 plural, count-only vs
        //    simultaneous count+byte overage), MAX_REGISTERED_TEXTURE_BYTES, MAX_FRAME_TEXTURES
        //    (+1 singular & +2 plural), sun.light_filter+surface_field overflow, and missing-key
        //    + largest-key samples across all 3 formatters.
        let mut at_reg_count = Frame::default();
        for k in 0..(MAX_TEXTURES as u64) {
            at_reg_count.textures.insert(k, dot.clone());
        }
        assert!(at_reg_count.texture_budget().is_within_limits());
        assert_eq!(
            at_reg_count.texture_budget().remaining_registered_count(),
            0
        );
        at_reg_count.validate().unwrap();

        let mut reg_count_only = at_reg_count;
        reg_count_only
            .textures
            .insert(MAX_TEXTURES as u64, dot.clone());
        let b_rc = reg_count_only.texture_budget();
        assert!(!b_rc.is_within_limits());
        assert_eq!(b_rc.over_registered_count(), 1);
        assert_eq!(b_rc.remaining_registered_count(), 0);
        let err_rc = reg_count_only.validate().unwrap_err();
        assert_eq!(err_rc.code, "E-RENDER");
        assert!(
            err_rc.message.contains(
                "frame has 257 registered textures (1028 bytes, over count limit by 1 texture); maximum is 256 textures (268435456 bytes)"
            ),
            "{}",
            err_rc.message
        );
        assert!(
            !err_rc.message.contains("over byte limit"),
            "count-only MAX_TEXTURES error must not report a byte overage: {}",
            err_rc.message
        );

        // Plural count-only MAX_TEXTURES (+2 textures).
        reg_count_only
            .textures
            .insert(MAX_TEXTURES as u64 + 1, dot.clone());
        assert_eq!(reg_count_only.texture_budget().over_registered_count(), 2);
        let err_rc2 = reg_count_only.validate().unwrap_err().message;
        assert!(
            err_rc2.contains(
                "frame has 258 registered textures (1032 bytes, over count limit by 2 textures)"
            ),
            "{err_rc2}"
        );

        // Simultaneous MAX_TEXTURES + MAX_REGISTERED_TEXTURE_BYTES with referenced + missing keys.
        let mut reg_count_and_bytes = Frame::default();
        for k in 0..=(MAX_TEXTURES as u64) {
            reg_count_and_bytes.textures.insert(k, full.clone());
        }
        reg_count_and_bytes.instances.push(Instance::new(
            1,
            "ref0",
            Primitive::cube(0.5, 0.5, 0.5),
            Vec3::ZERO,
            Material::default().with_base_color_texture(0, [1.0; 2], [0.0; 2]),
        ));
        reg_count_and_bytes.instances.push(Instance::new(
            2,
            "miss",
            Primitive::cube(0.5, 0.5, 0.5),
            Vec3::ZERO,
            Material::default().with_base_color_texture(9999, [1.0; 2], [0.0; 2]),
        ));
        let err_rcb = reg_count_and_bytes.validate().unwrap_err().message;
        assert!(
            err_rcb.contains("frame has 257 registered textures (1077936128 bytes, over count limit by 1 texture, over byte limit by 809500672 bytes)"),
            "{err_rcb}"
        );
        assert!(
            err_rcb.contains("largest referenced keys: [0 (4194304 B)]"),
            "{err_rcb}"
        );
        assert!(
            err_rcb.contains("missing referenced keys: [9999]"),
            "{err_rcb}"
        );

        // Exact MAX_REGISTERED_TEXTURE_BYTES valid, then +4 B overflow with referenced + missing keys.
        let mut reg_bytes_over = Frame::default();
        let reg_slots = (MAX_REGISTERED_TEXTURE_BYTES / full.byte_size()) as u64;
        for k in 0..reg_slots {
            reg_bytes_over.textures.insert(k, full.clone());
        }
        assert!(reg_bytes_over.texture_budget().is_within_limits());
        assert_eq!(
            reg_bytes_over.texture_budget().remaining_registered_bytes(),
            0
        );
        reg_bytes_over.validate().unwrap();
        reg_bytes_over.textures.insert(reg_slots, dot.clone());
        assert!(!reg_bytes_over.texture_budget().is_within_limits());
        assert_eq!(reg_bytes_over.texture_budget().over_registered_bytes(), 4);
        assert_eq!(
            reg_bytes_over.texture_budget().remaining_registered_bytes(),
            0
        );
        reg_bytes_over.instances.push(Instance::new(
            1,
            "ref0",
            Primitive::cube(0.5, 0.5, 0.5),
            Vec3::ZERO,
            Material::default().with_base_color_texture(0, [1.0; 2], [0.0; 2]),
        ));
        reg_bytes_over.instances.push(Instance::new(
            2,
            "miss",
            Primitive::cube(0.5, 0.5, 0.5),
            Vec3::ZERO,
            Material::default().with_base_color_texture(8888, [1.0; 2], [0.0; 2]),
        ));
        let err_rb = reg_bytes_over.validate().unwrap_err();
        assert_eq!(err_rb.code, "E-RENDER");
        assert!(
            err_rb.message.contains(
                "registered texture bytes total 268435460 (over byte limit by 4 bytes, maximum is 268435456 bytes; 65/256 registered, referenced 1/128 distinct textures (4194304/134217728 bytes))"
            ),
            "{}",
            err_rb.message
        );
        assert!(
            err_rb
                .message
                .contains("largest referenced keys: [0 (4194304 B)]"),
            "{}",
            err_rb.message
        );
        assert!(
            err_rb.message.contains("missing referenced keys: [8888]"),
            "{}",
            err_rb.message
        );

        // Over-frame-byte-budget frame with 33 valid 4 MiB textures followed by 20 distinct missing keys:
        // verifies bounded 8-key `missing referenced keys:` truncation and order independence.
        let mut over_with_missing = Frame::default();
        for k in 0..33u64 {
            over_with_missing.textures.insert(k, full.clone());
            over_with_missing.instances.push(Instance::new(
                k,
                "valid",
                Primitive::cube(0.5, 0.5, 0.5),
                Vec3::ZERO,
                Material::default().with_base_color_texture(k, [1.0; 2], [0.0; 2]),
            ));
        }
        for k in (999..1019u64).rev() {
            over_with_missing.instances.push(Instance::new(
                k,
                "missing",
                Primitive::cube(0.5, 0.5, 0.5),
                Vec3::ZERO,
                Material::default().with_base_color_texture(k, [1.0; 2], [0.0; 2]),
            ));
        }
        let err_miss_a = over_with_missing.validate().unwrap_err().message;
        over_with_missing.instances[..33].reverse();
        over_with_missing.instances[33..].reverse();
        let err_miss_b = over_with_missing.validate().unwrap_err().message;
        assert_eq!(err_miss_a, err_miss_b);
        assert!(
            err_miss_a.contains(
                "missing referenced keys: [999, 1000, 1001, 1002, 1003, 1004, 1005, 1006, ... (+12 more)]"
            ),
            "{err_miss_a}"
        );

        // Exact MAX_FRAME_TEXTURE_BYTES via sun.light_filter (64 MiB) + surface_field (64 MiB),
        // then +4 B instance overflow.
        let max_lin = TextureData::from_rgba_linear(
            MAX_TEXTURE_DIMENSION,
            MAX_TEXTURE_DIMENSION,
            vec![0; MAX_TEXTURE_BYTES],
        )
        .unwrap();
        let mut slot_byte_over = Frame::default();
        slot_byte_over.textures.insert(1, max_tex);
        slot_byte_over.textures.insert(2, max_lin);
        slot_byte_over.textures.insert(3, dot.clone());
        slot_byte_over.sun.light_filter = Some(DirectionalLightFilter::new(
            1,
            Vec3::new(0.0, 2.0, 0.0),
            Vec3::new(2.0, 0.0, 0.0),
            Vec3::new(0.0, 2.0, 0.0),
        ));
        slot_byte_over.surface_field =
            Some(SurfaceFieldConfig::world_xz(2, [-1.0, -1.0], [1.0, 1.0]));
        assert!(slot_byte_over.texture_budget().is_within_limits());
        assert_eq!(slot_byte_over.texture_budget().remaining_frame_bytes(), 0);
        slot_byte_over.validate().unwrap();
        slot_byte_over.instances.push(Instance::new(
            1,
            "extra",
            Primitive::cube(0.5, 0.5, 0.5),
            Vec3::ZERO,
            Material::default().with_base_color_texture(3, [1.0; 2], [0.0; 2]),
        ));
        let err_slot = slot_byte_over.validate().unwrap_err().message;
        assert!(
            err_slot.contains(
                "frame references 3 distinct textures (134217732 bytes, over byte limit by 4 bytes)"
            ),
            "{err_slot}"
        );

        // Exact MAX_FRAME_TEXTURES valid, then +1 (singular) and +2 (plural) via surface_field + instances.
        let mut count_over = Frame::default();
        for k in 0..(MAX_FRAME_TEXTURES as u64) {
            count_over.textures.insert(k, lin_dot.clone());
        }
        count_over.surface_field = Some(SurfaceFieldConfig::world_xz(0, [-1.0, -1.0], [1.0, 1.0]));
        for k in 1..(MAX_FRAME_TEXTURES as u64) {
            count_over.instances.push(Instance::new(
                k,
                "c",
                Primitive::cube(0.5, 0.5, 0.5),
                Vec3::ZERO,
                Material::default().with_normal_texture(k, 1.0),
            ));
        }
        assert!(count_over.texture_budget().is_within_limits());
        assert_eq!(count_over.texture_budget().remaining_frame_count(), 0);
        count_over.validate().unwrap();

        let extra1 = MAX_FRAME_TEXTURES as u64;
        count_over.textures.insert(extra1, lin_dot.clone());
        count_over.instances.push(Instance::new(
            extra1,
            "c",
            Primitive::cube(0.5, 0.5, 0.5),
            Vec3::ZERO,
            Material::default().with_normal_texture(extra1, 1.0),
        ));
        let b_cnt = count_over.texture_budget();
        assert!(!b_cnt.is_within_limits());
        assert_eq!(b_cnt.over_frame_count(), 1);
        assert_eq!(b_cnt.remaining_frame_count(), 0);
        let err_cnt_a = count_over.validate().unwrap_err().message;
        count_over.instances.reverse();
        let err_cnt_b = count_over.validate().unwrap_err().message;
        assert_eq!(err_cnt_a, err_cnt_b);
        assert!(
            err_cnt_a.contains(
                "frame references 129 distinct textures (516 bytes, over count limit by 1 texture)"
            ),
            "{err_cnt_a}"
        );

        let extra2 = extra1 + 1;
        count_over.textures.insert(extra2, lin_dot);
        count_over.instances.push(Instance::new(
            extra2,
            "c2",
            Primitive::cube(0.5, 0.5, 0.5),
            Vec3::ZERO,
            Material::default().with_normal_texture(extra2, 1.0),
        ));
        assert_eq!(count_over.texture_budget().over_frame_count(), 2);
        let err_cnt2 = count_over.validate().unwrap_err().message;
        assert!(
            err_cnt2.contains(
                "frame references 130 distinct textures (520 bytes, over count limit by 2 textures)"
            ),
            "{err_cnt2}"
        );

        // Simultaneous count + byte overflow: 129 keys (33 × 4 MiB + 96 × 4 B = 138,412,416 B).
        let mut both_over = Frame::default();
        for k in 0..129u64 {
            both_over
                .textures
                .insert(k, if k < 33 { full.clone() } else { dot.clone() });
            both_over.instances.push(Instance::new(
                k,
                "b",
                Primitive::cube(0.5, 0.5, 0.5),
                Vec3::ZERO,
                Material::default().with_base_color_texture(k, [1.0; 2], [0.0; 2]),
            ));
        }
        let err_both_a = both_over.validate().unwrap_err().message;
        both_over.instances.reverse();
        let err_both_b = both_over.validate().unwrap_err().message;
        assert_eq!(err_both_a, err_both_b);
        assert!(
            err_both_a.contains(
                "frame references 129 distinct textures (138412416 bytes, over count limit by 1 texture, over byte limit by 4194688 bytes)"
            ),
            "{err_both_a}"
        );
    }

    #[test]
    fn issue_271_inspect_json_exposes_per_instance_surface_params() {
        use crate::SurfaceShaderData;

        // 1. Exact Issue #271 repro: same surface shader key, changing `surface_params[2][0]`
        //    from `0.0` to `0.75` changes `ir_hash` AND must produce a non-hash inspection diff
        //    pointing directly at instance 13, row 2, lane 0.
        let mut f = Frame::default();
        let src = "fn eval_surface(i: SurfaceInput) -> SurfaceOutput {
            var o = surface_output_from_input(i);
            o.albedo = vec3f(i.params[2].x, 0.2, 0.1);
            return o;
        }";
        f.surface_shaders
            .insert(7, SurfaceShaderData::new(src).unwrap());
        let mat = Material::matte_srgb(0.6, 0.6, 0.6, 0.8).with_surface_shader(7, [[0.0; 4]; 4]);
        f.instances.push(Instance::new(
            13,
            "wall",
            Primitive::cube(0.5, 0.5, 0.5),
            Vec3::ZERO,
            mat,
        ));
        // Second plain instance without surface-shader state must omit both keys.
        f.instances.push(Instance::new(
            14,
            "plain",
            Primitive::cube(0.5, 0.5, 0.5),
            Vec3::X * 2.0,
            Material::matte_srgb(0.5, 0.5, 0.5, 0.5),
        ));

        let mut a = f.to_inspect_json(256, 144).unwrap();
        // Verify PreparedFrame and OwnedPreparedFrame agree identically with Frame::to_inspect_json.
        assert_eq!(
            PreparedFrame::prepare(&f)
                .unwrap()
                .to_inspect_json(256, 144)
                .unwrap(),
            a
        );
        assert_eq!(
            OwnedPreparedFrame::prepare(f.clone())
                .unwrap()
                .to_inspect_json(256, 144)
                .unwrap(),
            a
        );
        assert_eq!(a["instances"][0]["id"], 13);
        assert_eq!(a["instances"][0]["surface_shader"], 7);
        assert_eq!(
            a["instances"][0]["surface_params"],
            json!([
                [0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0],
            ])
        );
        assert!(a["instances"][1].get("surface_shader").is_none());
        assert!(a["instances"][1].get("surface_params").is_none());

        f.instances[0].material.surface_params[2][0] = 0.75;
        let mut b = f.to_inspect_json(256, 144).unwrap();
        assert_eq!(b["instances"][0]["surface_shader"], 7);
        assert_eq!(
            b["instances"][0]["surface_params"],
            json!([
                [0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0],
                [0.75, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0],
            ])
        );
        let ha = a.as_object_mut().unwrap().remove("ir_hash").unwrap();
        let hb = b.as_object_mut().unwrap().remove("ir_hash").unwrap();
        assert_ne!(ha, hb);
        assert_ne!(
            a, b,
            "non-hash inspection dump must reflect changed surface_params"
        );

        // 2. Canonical `-0.0 == +0.0` parity with `ir_hash()` across both active shader
        //    and plain (all-zero) instances.
        let mut neg_zero = f.clone();
        neg_zero.instances[0].material.surface_params[0][0] = -0.0;
        neg_zero.instances[0].material.surface_params[3][3] = -0.0;
        neg_zero.instances[1].material.surface_params = [[-0.0; 4]; 4];
        assert_eq!(neg_zero.ir_hash().unwrap(), f.ir_hash().unwrap());
        let insp_pos = f.to_inspect_json(256, 144).unwrap();
        let insp_neg = neg_zero.to_inspect_json(256, 144).unwrap();
        assert_eq!(
            serde_json::to_string(&insp_neg).unwrap(),
            serde_json::to_string(&insp_pos).unwrap(),
            "-0.0 lanes must canonicalize to 0.0 in to_inspect_json to match ir_hash()"
        );
        assert!(insp_neg["instances"][1].get("surface_params").is_none());

        // 3. Stale non-zero `surface_params` with `surface_shader: None` (no registered shaders):
        //    still changes `ir_hash()` and MUST surface `surface_params` on the instance while
        //    omitting `surface_shader` and top-level `surface_shaders`.
        let mut stale = Frame::default();
        stale.instances.push(Instance::new(
            21,
            "stale_cache",
            Primitive::cube(0.5, 0.5, 0.5),
            Vec3::ZERO,
            Material::matte(0.5, 0.5, 0.5, 0.5),
        ));
        let mut clean_json = stale.to_inspect_json(64, 64).unwrap();
        assert!(clean_json["instances"][0].get("surface_params").is_none());
        assert!(clean_json.get("surface_shaders").is_none());

        stale.instances[0].material.surface_params[1][3] = -1.25;
        let mut stale_json = stale.to_inspect_json(64, 64).unwrap();
        assert!(stale_json["instances"][0].get("surface_shader").is_none());
        assert!(stale_json.get("surface_shaders").is_none());
        assert_eq!(
            stale_json["instances"][0]["surface_params"],
            json!([
                [0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, -1.25],
                [0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0],
            ])
        );
        let h_clean = clean_json
            .as_object_mut()
            .unwrap()
            .remove("ir_hash")
            .unwrap();
        let h_stale = stale_json
            .as_object_mut()
            .unwrap()
            .remove("ir_hash")
            .unwrap();
        assert_ne!(h_clean, h_stale);
        assert_ne!(clean_json, stale_json);
    }

    #[test]
    fn issue_256_texture_mips_ir_budget_serde_and_inspect() {
        // 1. Exact mip_level_count() and resident_byte_size() across PoT, 1D, NPOT, odd/even, 1x1, 4095, and 4K.
        let cases: &[(u32, u32, u32, usize)] = &[
            (1, 1, 1, 4),
            (2, 1, 2, 12),
            (1, 2, 2, 12),
            (2, 3, 2, 28),
            (3, 2, 2, 28),
            (4, 4, 3, 84),
            (3, 5, 3, 72),
            (5, 3, 3, 72),
            (7, 13, 4, 452),
            (512, 1, 10, 4_092),
            (1, 512, 10, 4_092),
        ];
        for &(w, h, expected_levels, expected_resident) in cases {
            let unmipped = TextureData::from_rgba_srgb(w, h, vec![128; (w * h * 4) as usize])
                .expect("valid texture");
            assert!(!unmipped.generate_mips());
            assert_eq!(unmipped.mip_level_count(), 1);
            assert_eq!(unmipped.resident_byte_size(), unmipped.byte_size());

            let mipped = unmipped.clone().with_mips(true);
            assert!(mipped.generate_mips());
            assert_eq!(mipped.mip_level_count(), expected_levels, "{w}x{h}");
            assert_eq!(mipped.resident_byte_size(), expected_resident, "{w}x{h}");
            assert_eq!(mipped.byte_size(), (w * h * 4) as usize, "{w}x{h}");
            assert_ne!(mipped, unmipped);
            assert_eq!(mipped.with_mips(false), unmipped);
        }

        // Odd max-minus-1 4095x4095 exact resident_byte_size (12 levels, 89,413,008 B).
        let tex_4095 = TextureData::from_rgba_srgb(4095, 4095, vec![0; 4095 * 4095 * 4])
            .expect("4095x4095 texture")
            .with_mips(true);
        assert_eq!(tex_4095.mip_level_count(), 12);
        assert_eq!(tex_4095.resident_byte_size(), 89_413_008);
        drop(tex_4095);

        // 4096x4096 exact resident_byte_size (13 levels, 89,478,484 B <= 128 MiB).
        let tex_4k_unmipped = TextureData::from_rgba_srgb(
            MAX_TEXTURE_DIMENSION,
            MAX_TEXTURE_DIMENSION,
            vec![0; MAX_TEXTURE_BYTES],
        )
        .expect("4k texture");
        let tex_4k_mipped = tex_4k_unmipped.clone().with_mips(true);
        assert_eq!(tex_4k_mipped.mip_level_count(), 13);
        assert_eq!(tex_4k_mipped.byte_size(), 67_108_864);
        assert_eq!(tex_4k_mipped.resident_byte_size(), 89_478_484);

        // 2. Serde backward compatibility: generate_mips omitted when false, preserved when true,
        //    legacy JSON without generate_mips defaults to false, deny_unknown_fields stays enforced.
        let stripe_srgb = TextureData::from_rgba_srgb(512, 1, vec![255; 512 * 4]).unwrap();
        let stripe_srgb_val = serde_json::to_value(&stripe_srgb).unwrap();
        assert!(
            stripe_srgb_val.get("generate_mips").is_none(),
            "unmipped texture must omit generate_mips on wire"
        );
        assert!(stripe_srgb_val.get("color_space").is_none());
        let stripe_srgb_back: TextureData = serde_json::from_value(stripe_srgb_val).unwrap();
        assert_eq!(stripe_srgb_back, stripe_srgb);

        let stripe_mipped = stripe_srgb.clone().with_mips(true);
        let stripe_mipped_val = serde_json::to_value(&stripe_mipped).unwrap();
        assert_eq!(stripe_mipped_val["generate_mips"], true);
        assert!(stripe_mipped_val.get("color_space").is_none());
        assert_eq!(
            serde_json::from_value::<TextureData>(stripe_mipped_val).unwrap(),
            stripe_mipped
        );

        let npot_lin = TextureData::from_rgba_linear(3, 5, vec![64; 3 * 5 * 4])
            .unwrap()
            .with_mips(true);
        let npot_lin_val = serde_json::to_value(&npot_lin).unwrap();
        assert_eq!(npot_lin_val["generate_mips"], true);
        assert_eq!(npot_lin_val["color_space"], "linear");
        assert_eq!(
            serde_json::from_value::<TextureData>(npot_lin_val.clone()).unwrap(),
            npot_lin
        );

        let mut forged = npot_lin_val;
        forged["mip_level_count"] = json!(3);
        assert!(
            serde_json::from_value::<TextureData>(forged).is_err(),
            "deny_unknown_fields must still reject derived mip_level_count on input"
        );

        // 3. ir_hash() invariance when false and separation when true (including 1x1 and unreferenced).
        let mut f = Frame::default();
        f.instances.push(Instance::new(
            1,
            "strip",
            Primitive::plane(2.0, 2.0),
            Vec3::ZERO,
            Material::matte(1.0, 1.0, 1.0, 0.9).with_base_color_texture(10, [1.0; 2], [0.0; 2]),
        ));
        f.textures.insert(10, stripe_srgb.clone());
        let h_unmipped = f.ir_hash().unwrap();
        f.textures.insert(10, stripe_srgb.clone().with_mips(false));
        assert_eq!(f.ir_hash().unwrap(), h_unmipped);
        f.textures.insert(10, stripe_mipped.clone());
        let h_mipped = f.ir_hash().unwrap();
        assert_ne!(h_mipped, h_unmipped);

        // Even a 1x1 texture with generate_mips == true changes ir_hash (explicit IR flag).
        let dot_unmipped = TextureData::from_rgba_srgb(1, 1, [200, 100, 50, 255]).unwrap();
        let dot_mipped = dot_unmipped.clone().with_mips(true);
        let mut f1 = Frame::default();
        f1.textures.insert(1, dot_unmipped);
        let h1_off = f1.ir_hash().unwrap();
        f1.textures.insert(1, dot_mipped);
        let h1_on = f1.ir_hash().unwrap();
        assert_ne!(h1_off, h1_on);

        // Moving generate_mips between two registered keys produces distinct hashes.
        let mut fa = Frame::default();
        fa.textures.insert(1, stripe_mipped.clone());
        fa.textures.insert(2, stripe_srgb.clone());
        let mut fb = Frame::default();
        fb.textures.insert(1, stripe_srgb.clone());
        fb.textures.insert(2, stripe_mipped.clone());
        assert_ne!(fa.ir_hash().unwrap(), fb.ir_hash().unwrap());

        // 4. Conditional to_inspect_json metadata (omitted when false, populated when true).
        let insp_mix = fa.to_inspect_json(64, 64).unwrap();
        let t1 = &insp_mix["textures"][0];
        let t2 = &insp_mix["textures"][1];
        assert_eq!(t1["key"], 1);
        assert_eq!(t1["byte_size"], 2_048);
        assert_eq!(t1["generate_mips"], true);
        assert_eq!(t1["mip_level_count"], 10);
        assert_eq!(t1["resident_byte_size"], 4_092);
        assert_eq!(t2["key"], 2);
        assert_eq!(t2["byte_size"], 2_048);
        assert!(t2.get("generate_mips").is_none());
        assert!(t2.get("mip_level_count").is_none());
        assert!(t2.get("resident_byte_size").is_none());

        // 5. Resident byte budgeting in Frame::texture_budget() and Frame::validate():
        //    - Single 4096x4096 mipped texture fits MAX_FRAME_TEXTURE_BYTES (89.48 MiB <= 128 MiB).
        //    - Two 4096x4096 unmipped textures fit MAX_FRAME_TEXTURE_BYTES (128 MiB == 128 MiB),
        //      whereas two 4096x4096 mipped textures (178.96 MiB > 128 MiB) fail validate() cleanly.
        let mut single_4k = Frame::default();
        single_4k.textures.insert(1, tex_4k_mipped.clone());
        single_4k.instances.push(Instance::new(
            1,
            "k1",
            Primitive::cube(1.0, 1.0, 1.0),
            Vec3::ZERO,
            Material::default().with_base_color_texture(1, [1.0; 2], [0.0; 2]),
        ));
        single_4k.validate().expect("single 4k mipped fits 128 MiB");
        let b1 = single_4k.texture_budget();
        assert!(b1.is_within_limits());
        assert_eq!(b1.registered_bytes, 89_478_484);
        assert_eq!(b1.referenced_bytes, 89_478_484);
        assert_eq!(b1.largest_referenced[0].bytes, 89_478_484);

        let mut two_unmipped = Frame::default();
        for k in 1..=2u64 {
            two_unmipped.textures.insert(k, tex_4k_unmipped.clone());
            two_unmipped.instances.push(Instance::new(
                k,
                "u",
                Primitive::cube(1.0, 1.0, 1.0),
                Vec3::ZERO,
                Material::default().with_base_color_texture(k, [1.0; 2], [0.0; 2]),
            ));
        }
        two_unmipped
            .validate()
            .expect("two unmipped 4k textures == 128 MiB");

        let mut two_mipped = two_unmipped;
        two_mipped.textures.insert(1, tex_4k_mipped.clone());
        two_mipped.textures.insert(2, tex_4k_mipped.clone());
        let b2 = two_mipped.texture_budget();
        assert!(!b2.is_within_limits());
        assert_eq!(b2.referenced_bytes, 2 * 89_478_484);
        assert_eq!(
            b2.over_budget_bytes(),
            2 * 89_478_484 - MAX_FRAME_TEXTURE_BYTES as u64
        );
        let err2 = two_mipped.validate().unwrap_err();
        assert_eq!(err2.code, "E-RENDER");
        assert!(
            err2.message.contains("over byte limit by 44739240 bytes"),
            "{}",
            err2.message
        );

        // 3 mipped 4K textures = 268,435,452 B (4 B under MAX_REGISTERED_TEXTURE_BYTES = 268,435,456 B);
        // adding one 2x1 unmipped texture (8 B) overflows MAX_REGISTERED_TEXTURE_BYTES by 4 B.
        let mut reg_3 = Frame::default();
        for k in 1..=3u64 {
            reg_3.textures.insert(k, tex_4k_mipped.clone());
        }
        reg_3
            .validate()
            .expect("3 registered 4k mipped fit 256 MiB with 4 B to spare");
        assert_eq!(reg_3.texture_budget().remaining_registered_bytes(), 4);
        reg_3
            .textures
            .insert(4, TextureData::from_rgba_srgb(2, 1, [255; 8]).unwrap());
        let reg_err = reg_3.validate().unwrap_err();
        assert_eq!(reg_err.code, "E-RENDER");
        assert!(
            reg_err.message.contains("over byte limit by 4 bytes"),
            "{}",
            reg_err.message
        );
        drop(reg_3);
        drop(single_4k);
        drop(two_mipped);
        drop(tex_4k_unmipped);
        drop(tex_4k_mipped);

        // 6. Direct `bounded_textures` deserialization resident-byte boundary enforcement:
        //    3 × 4096×4096 mipped (268,435,452 B resident, only 192 MiB mip-0!) + 1×1 (4 B)
        //    equals exact MAX_REGISTERED_TEXTURE_BYTES (268,435,456 B) and succeeds, while
        //    replacing the trailing 1×1 with 2×1 (8 B) overflows by 4 B and fails cleanly.
        #[derive(Clone, Copy)]
        struct TexSpec {
            key: u64,
            width: u32,
            height: u32,
            generate_mips: bool,
        }
        struct ZeroSeq(usize);
        impl<'de> serde::de::SeqAccess<'de> for ZeroSeq {
            type Error = serde::de::value::Error;
            fn next_element_seed<T: serde::de::DeserializeSeed<'de>>(
                &mut self,
                seed: T,
            ) -> Result<Option<T::Value>, Self::Error> {
                if self.0 == 0 {
                    return Ok(None);
                }
                self.0 -= 1;
                seed.deserialize(serde::de::IntoDeserializer::<Self::Error>::into_deserializer(0u8))
                    .map(Some)
            }
        }
        struct ZeroSeqDe(usize);
        impl<'de> serde::Deserializer<'de> for ZeroSeqDe {
            type Error = serde::de::value::Error;
            fn deserialize_any<V: serde::de::Visitor<'de>>(
                self,
                visitor: V,
            ) -> Result<V::Value, Self::Error> {
                visitor.visit_seq(ZeroSeq(self.0))
            }
            serde::forward_to_deserialize_any! {
                bool i8 i16 i32 i64 i128 u8 u16 u32 u64 u128 f32 f64 char str string
                bytes byte_buf option unit unit_struct newtype_struct seq tuple
                tuple_struct map struct enum identifier ignored_any
            }
        }
        struct TexMapAccess {
            spec: TexSpec,
            field: u8,
        }
        impl<'de> serde::de::MapAccess<'de> for TexMapAccess {
            type Error = serde::de::value::Error;
            fn next_key_seed<K: serde::de::DeserializeSeed<'de>>(
                &mut self,
                seed: K,
            ) -> Result<Option<K::Value>, Self::Error> {
                let name = match self.field {
                    0 => "width",
                    1 => "height",
                    2 => "rgba",
                    3 if self.spec.generate_mips => "generate_mips",
                    _ => return Ok(None),
                };
                self.field += 1;
                seed.deserialize(
                    serde::de::IntoDeserializer::<Self::Error>::into_deserializer(name),
                )
                .map(Some)
            }
            fn next_value_seed<V: serde::de::DeserializeSeed<'de>>(
                &mut self,
                seed: V,
            ) -> Result<V::Value, Self::Error> {
                match self.field - 1 {
                    0 => seed.deserialize(
                        serde::de::IntoDeserializer::<Self::Error>::into_deserializer(
                            self.spec.width,
                        ),
                    ),
                    1 => seed.deserialize(
                        serde::de::IntoDeserializer::<Self::Error>::into_deserializer(
                            self.spec.height,
                        ),
                    ),
                    2 => seed.deserialize(ZeroSeqDe(
                        self.spec.width as usize * self.spec.height as usize * 4,
                    )),
                    3 => seed.deserialize(
                        serde::de::IntoDeserializer::<Self::Error>::into_deserializer(
                            self.spec.generate_mips,
                        ),
                    ),
                    _ => unreachable!(),
                }
            }
        }
        struct TexDe(TexSpec);
        impl<'de> serde::Deserializer<'de> for TexDe {
            type Error = serde::de::value::Error;
            fn deserialize_any<V: serde::de::Visitor<'de>>(
                self,
                visitor: V,
            ) -> Result<V::Value, Self::Error> {
                visitor.visit_map(TexMapAccess {
                    spec: self.0,
                    field: 0,
                })
            }
            serde::forward_to_deserialize_any! {
                bool i8 i16 i32 i64 i128 u8 u16 u32 u64 u128 f32 f64 char str string
                bytes byte_buf option unit unit_struct newtype_struct seq tuple
                tuple_struct map struct enum identifier ignored_any
            }
        }
        struct RegistryAccess<'a> {
            specs: &'a [TexSpec],
            idx: usize,
        }
        impl<'de> serde::de::MapAccess<'de> for RegistryAccess<'_> {
            type Error = serde::de::value::Error;
            fn next_key_seed<K: serde::de::DeserializeSeed<'de>>(
                &mut self,
                seed: K,
            ) -> Result<Option<K::Value>, Self::Error> {
                if self.idx >= self.specs.len() {
                    return Ok(None);
                }
                let key = self.specs[self.idx].key;
                seed.deserialize(serde::de::IntoDeserializer::<Self::Error>::into_deserializer(key))
                    .map(Some)
            }
            fn next_value_seed<V: serde::de::DeserializeSeed<'de>>(
                &mut self,
                seed: V,
            ) -> Result<V::Value, Self::Error> {
                let spec = self.specs[self.idx];
                self.idx += 1;
                seed.deserialize(TexDe(spec))
            }
        }
        struct RegistryDe<'a>(&'a [TexSpec]);
        impl<'de> serde::Deserializer<'de> for RegistryDe<'_> {
            type Error = serde::de::value::Error;
            fn deserialize_any<V: serde::de::Visitor<'de>>(
                self,
                visitor: V,
            ) -> Result<V::Value, Self::Error> {
                visitor.visit_map(RegistryAccess {
                    specs: self.0,
                    idx: 0,
                })
            }
            serde::forward_to_deserialize_any! {
                bool i8 i16 i32 i64 i128 u8 u16 u32 u64 u128 f32 f64 char str string
                bytes byte_buf option unit unit_struct newtype_struct seq tuple
                tuple_struct map struct enum identifier ignored_any
            }
        }

        let exact_cap_specs = [
            TexSpec {
                key: 1,
                width: 4096,
                height: 4096,
                generate_mips: true,
            },
            TexSpec {
                key: 2,
                width: 4096,
                height: 4096,
                generate_mips: true,
            },
            TexSpec {
                key: 3,
                width: 4096,
                height: 4096,
                generate_mips: true,
            },
            TexSpec {
                key: 4,
                width: 1,
                height: 1,
                generate_mips: false,
            },
        ];
        let ok_map = crate::ir::assets::bounded_textures(RegistryDe(&exact_cap_specs))
            .expect("3x 4K mipped + 1x1 == exact MAX_REGISTERED_TEXTURE_BYTES");
        assert_eq!(ok_map.len(), 4);
        assert!(ok_map[&1].generate_mips());
        assert!(!ok_map[&4].generate_mips());
        drop(ok_map);

        let over_cap_specs = [
            exact_cap_specs[0],
            exact_cap_specs[1],
            exact_cap_specs[2],
            TexSpec {
                key: 4,
                width: 2,
                height: 1,
                generate_mips: false,
            },
        ];
        let de_err = crate::ir::assets::bounded_textures(RegistryDe(&over_cap_specs))
            .unwrap_err()
            .to_string();
        assert!(
            de_err.contains("MAX_REGISTERED_TEXTURE_BYTES"),
            "bounded_textures must reject resident_byte_size overflow: {de_err}"
        );
    }

    #[test]
    fn issue_297_custom_mesh_budget_and_retain_referenced_trim_regressions() {
        let make_tri = |dx: f32| MeshData {
            vertices: [
                Vec3::new(dx, 0.0, 0.0),
                Vec3::new(dx + 1.0, 0.0, 0.0),
                Vec3::new(dx, 1.0, 0.0),
            ]
            .into_iter()
            .map(|p| crate::Vertex::new(p.to_array(), [0.0, 0.0, 1.0], [0.0, 0.0]))
            .collect(),
            indices: vec![0, 1, 2],
        };
        let tri_mesh = make_tri(0.0);
        let tri_prepared = PreparedMesh::new(tri_mesh.clone()).unwrap();
        let skin3 = SkinInfluenceData::new(vec![SkinInfluence::rigid(0); 3]).unwrap();
        let lm3 = LightmapUvData::new([[0.0, 0.0]; 3]).unwrap();

        // 1. Exact #297 over-cap reproduction: 1,025 prepared meshes + 1 used + unused skin/lightmap streams.
        let mut repro = Frame::default();
        for i in 0..=MAX_CUSTOM_MESHES {
            repro
                .prepared_meshes
                .insert(i.to_string(), tri_prepared.clone());
        }
        repro.instances.push(Instance::new(
            1,
            "used",
            Primitive::Custom("0".into()),
            Vec3::ZERO,
            Material::matte(1.0, 1.0, 1.0, 1.0),
        ));
        repro.skin_influences.insert("1".into(), skin3.clone());
        repro.lightmap_uvs.insert("2".into(), lm3.clone());

        let before_ptr = repro.prepared_meshes["0"].mesh() as *const MeshData;
        let budget_before = repro.custom_mesh_budget();
        assert_eq!(budget_before.registered_raw, 0);
        assert_eq!(budget_before.registered_prepared, MAX_CUSTOM_MESHES + 1);
        assert_eq!(budget_before.registered_total, MAX_CUSTOM_MESHES + 1);
        assert_eq!(budget_before.max_registered, MAX_CUSTOM_MESHES);
        assert_eq!(budget_before.referenced, 1);
        assert_eq!(budget_before.unused_raw, 0);
        assert_eq!(budget_before.unused_prepared, MAX_CUSTOM_MESHES);
        assert_eq!(budget_before.unused_total, MAX_CUSTOM_MESHES);
        assert_eq!(budget_before.missing_count, 0);
        assert!(budget_before.missing_names.is_empty());
        assert_eq!(budget_before.duplicate_count, 0);
        assert!(budget_before.duplicate_names.is_empty());
        assert_eq!(budget_before.skin_influence_count, 1);
        assert_eq!(budget_before.unused_skin_influence_count, 1);
        assert_eq!(budget_before.orphan_skin_influence_count, 0);
        assert_eq!(budget_before.lightmap_uv_count, 1);
        assert_eq!(budget_before.unused_lightmap_uv_count, 1);
        assert_eq!(budget_before.orphan_lightmap_uv_count, 0);
        assert_eq!(budget_before.remaining_registered(), 0);
        assert_eq!(budget_before.over_registered(), 1);
        assert!(!budget_before.is_within_limits());

        let cap_err = repro.validate().unwrap_err();
        assert_eq!(cap_err.code, "E-RENDER");
        assert!(
            cap_err.message.contains("1025 custom meshes")
                && cap_err.message.contains("0 raw, 1025 prepared")
                && cap_err.message.contains("1 referenced, 1024 unused")
                && cap_err
                    .message
                    .contains("Frame::retain_referenced_custom_meshes()"),
            "unexpected cap error: {}",
            cap_err.message
        );

        // Build manual-trim oracle to prove bit-exact ir_hash parity.
        let mut manual = repro.clone();
        manual.prepared_meshes.retain(|k, _| k == "0");
        manual.skin_influences.clear();
        manual.lightmap_uvs.clear();
        let manual_hash = manual.ir_hash().unwrap();

        let trim = repro.retain_referenced_custom_meshes();
        assert_eq!(
            trim,
            CustomMeshTrim {
                custom_meshes: 0,
                prepared_meshes: MAX_CUSTOM_MESHES,
                skin_influences: 1,
                lightmap_uvs: 1,
            }
        );
        assert_eq!(trim.meshes_removed(), MAX_CUSTOM_MESHES);
        assert_eq!(trim.total_removed(), MAX_CUSTOM_MESHES + 2);
        assert!(!trim.is_empty());
        // Shared PreparedMesh Arc storage must be preserved in-place without cloning/reallocating.
        assert!(std::ptr::eq(
            before_ptr,
            repro.prepared_meshes["0"].mesh() as *const MeshData
        ));
        repro.validate().expect("trimmed repro must validate");
        assert_eq!(repro.ir_hash().unwrap(), manual_hash);

        let budget_after = repro.custom_mesh_budget();
        assert_eq!(budget_after.registered_prepared, 1);
        assert_eq!(budget_after.referenced, 1);
        assert_eq!(budget_after.unused_total, 0);
        assert_eq!(budget_after.skin_influence_count, 0);
        assert_eq!(budget_after.lightmap_uv_count, 0);
        assert_eq!(budget_after.remaining_registered(), MAX_CUSTOM_MESHES - 1);
        assert_eq!(budget_after.over_registered(), 0);
        assert!(budget_after.is_within_limits());

        // Second trim must be a strict no-op.
        let second_trim = repro.retain_referenced_custom_meshes();
        assert_eq!(second_trim, CustomMeshTrim::default());
        assert!(second_trim.is_empty());
        assert_eq!(second_trim.total_removed(), 0);
        assert_eq!(repro.ir_hash().unwrap(), manual_hash);

        // 2. Mixed raw + prepared registries, repeated references, offscreen shadow casters,
        //    retained skin & lightmap streams on referenced meshes, and orphan stream cleanup.
        let mut mixed = Frame::default();
        mixed.custom_meshes.insert("raw_used".into(), make_tri(0.0));
        mixed
            .custom_meshes
            .insert("raw_unused".into(), make_tri(1.0));
        mixed
            .prepared_meshes
            .insert("prep_used".into(), tri_prepared.clone());
        mixed
            .prepared_meshes
            .insert("prep_caster".into(), tri_prepared.clone());
        mixed
            .prepared_meshes
            .insert("prep_unused".into(), tri_prepared.clone());
        mixed
            .skin_influences
            .insert("raw_used".into(), skin3.clone());
        mixed
            .skin_influences
            .insert("prep_unused".into(), skin3.clone());
        mixed
            .skin_influences
            .insert("orphan_skin".into(), skin3.clone());
        mixed.lightmap_uvs.insert("prep_used".into(), lm3.clone());
        mixed.lightmap_uvs.insert("raw_unused".into(), lm3.clone());
        mixed.lightmap_uvs.insert("orphan_lm".into(), lm3.clone());
        // Repeated references to `raw_used`, a `prep_used` instance, plus an offscreen behind-camera
        // shadow caster referencing `prep_caster` (must be retained!).
        mixed.instances.push(Instance::new(
            10,
            "raw_a",
            Primitive::Custom("raw_used".into()),
            Vec3::ZERO,
            Material::default(),
        ));
        mixed.instances.push(Instance::new(
            11,
            "raw_b",
            Primitive::Custom("raw_used".into()),
            Vec3::X * 2.0,
            Material::default(),
        ));
        mixed.instances.push(
            Instance::new(
                12,
                "prep_no_shadow",
                Primitive::Custom("prep_used".into()),
                Vec3::Y,
                Material::default(),
            )
            .with_cast_shadow(false),
        );
        mixed.instances.push(Instance::new(
            13,
            "offscreen_caster",
            Primitive::Custom("prep_caster".into()),
            Vec3::new(0.0, 2.0, 200.0), // behind default camera eye (0, 8, 14) looking at (0, 1, 0)
            Material::default(),
        ));
        let mb_before = mixed.custom_mesh_budget();
        assert_eq!(mb_before.registered_raw, 2);
        assert_eq!(mb_before.registered_prepared, 3);
        assert_eq!(mb_before.registered_total, 5);
        assert_eq!(mb_before.referenced, 3);
        assert_eq!(mb_before.unused_raw, 1);
        assert_eq!(mb_before.unused_prepared, 1);
        assert_eq!(mb_before.unused_total, 2);
        assert_eq!(mb_before.skin_influence_count, 3);
        assert_eq!(mb_before.unused_skin_influence_count, 2);
        assert_eq!(mb_before.orphan_skin_influence_count, 1);
        assert_eq!(mb_before.lightmap_uv_count, 3);
        assert_eq!(mb_before.unused_lightmap_uv_count, 2);
        assert_eq!(mb_before.orphan_lightmap_uv_count, 1);
        assert!(!mb_before.is_within_limits());

        let mut mixed_manual = mixed.clone();
        mixed_manual.custom_meshes.retain(|k, _| k == "raw_used");
        mixed_manual
            .prepared_meshes
            .retain(|k, _| k == "prep_used" || k == "prep_caster");
        mixed_manual.skin_influences.retain(|k, _| k == "raw_used");
        mixed_manual.lightmap_uvs.retain(|k, _| k == "prep_used");
        let mixed_manual_hash = mixed_manual.ir_hash().unwrap();

        let m_trim = mixed.retain_referenced_custom_meshes();
        assert_eq!(
            m_trim,
            CustomMeshTrim {
                custom_meshes: 1,
                prepared_meshes: 1,
                skin_influences: 2,
                lightmap_uvs: 2,
            }
        );
        assert!(mixed.custom_meshes.contains_key("raw_used"));
        assert!(mixed.prepared_meshes.contains_key("prep_used"));
        assert!(mixed.prepared_meshes.contains_key("prep_caster"));
        assert!(mixed.skin_influences.contains_key("raw_used"));
        assert!(mixed.lightmap_uvs.contains_key("prep_used"));
        assert_eq!(mixed.skin_influences.len(), 1);
        assert_eq!(mixed.lightmap_uvs.len(), 1);
        mixed.validate().expect("trimmed mixed frame must validate");
        assert_eq!(mixed.ir_hash().unwrap(), mixed_manual_hash);
        assert!(mixed.custom_mesh_budget().is_within_limits());
        assert!(mixed.retain_referenced_custom_meshes().is_empty());

        // 3. Dangling referenced mesh (+ matching skin AND lightmap streams) stays rejected!
        let mut dangling = Frame::default();
        dangling
            .prepared_meshes
            .insert("unused_ok".into(), tri_prepared.clone());
        dangling
            .skin_influences
            .insert("unused_ok".into(), skin3.clone());
        dangling
            .skin_influences
            .insert("ghost".into(), skin3.clone());
        dangling
            .lightmap_uvs
            .insert("unused_ok".into(), lm3.clone());
        dangling.lightmap_uvs.insert("ghost".into(), lm3.clone());
        dangling.instances.push(Instance::new(
            1,
            "missing_inst",
            Primitive::Custom("ghost".into()),
            Vec3::ZERO,
            Material::default(),
        ));
        let db = dangling.custom_mesh_budget();
        assert_eq!(db.referenced, 0);
        assert_eq!(db.missing_count, 1);
        assert_eq!(db.missing_names, vec!["ghost".to_string()]);
        assert_eq!(db.unused_prepared, 1);
        assert_eq!(db.unused_skin_influence_count, 1);
        assert_eq!(db.orphan_skin_influence_count, 1);
        assert_eq!(db.unused_lightmap_uv_count, 1);
        assert_eq!(db.orphan_lightmap_uv_count, 1);
        assert!(!db.is_within_limits());
        let d_trim = dangling.retain_referenced_custom_meshes();
        assert_eq!(
            d_trim,
            CustomMeshTrim {
                custom_meshes: 0,
                prepared_meshes: 1,
                skin_influences: 1,
                lightmap_uvs: 1,
            }
        );
        // Referenced missing name & its orphan skin/lightmap streams must NOT be silently masked.
        assert!(dangling.skin_influences.contains_key("ghost"));
        assert!(dangling.lightmap_uvs.contains_key("ghost"));
        assert_eq!(dangling.custom_mesh_budget().missing_count, 1);
        assert_eq!(dangling.custom_mesh_budget().unused_lightmap_uv_count, 0);
        assert_eq!(dangling.custom_mesh_budget().orphan_lightmap_uv_count, 1);
        assert_eq!(dangling.validate().unwrap_err().code, "E-RENDER");

        // 4. Ambiguous duplicate key: referenced duplicate stays rejected; unreferenced duplicate trims cleanly.
        let mut dup = Frame::default();
        dup.custom_meshes.insert("ambig".into(), make_tri(0.0));
        dup.prepared_meshes
            .insert("ambig".into(), tri_prepared.clone());
        dup.custom_meshes.insert("unused_dup".into(), make_tri(1.0));
        dup.prepared_meshes
            .insert("unused_dup".into(), tri_prepared.clone());
        dup.instances.push(Instance::new(
            1,
            "use_ambig",
            Primitive::Custom("ambig".into()),
            Vec3::ZERO,
            Material::default(),
        ));
        let dup_b = dup.custom_mesh_budget();
        assert_eq!(dup_b.registered_raw, 2);
        assert_eq!(dup_b.registered_prepared, 2);
        assert_eq!(dup_b.registered_total, 4);
        assert_eq!(dup_b.referenced, 1);
        assert_eq!(dup_b.unused_raw, 1);
        assert_eq!(dup_b.unused_prepared, 1);
        assert_eq!(dup_b.unused_total, 2);
        assert_eq!(dup_b.duplicate_count, 2);
        assert_eq!(
            dup_b.duplicate_names,
            vec!["ambig".to_string(), "unused_dup".to_string()]
        );
        assert!(!dup_b.is_within_limits());

        let dup_trim = dup.retain_referenced_custom_meshes();
        assert_eq!(
            dup_trim,
            CustomMeshTrim {
                custom_meshes: 1,
                prepared_meshes: 1,
                skin_influences: 0,
                lightmap_uvs: 0,
            }
        );
        assert!(dup.custom_meshes.contains_key("ambig"));
        assert!(dup.prepared_meshes.contains_key("ambig"));
        assert_eq!(dup.custom_mesh_budget().duplicate_count, 1);
        let dup_err = dup.validate().unwrap_err();
        assert_eq!(dup_err.code, "E-RENDER");
        assert!(dup_err.message.contains("duplicate custom mesh key"));

        // 5. All 1,025 distinct names genuinely required -> trim is a no-op, validate still fails cleanly
        //    without recommending retain_referenced_custom_meshes().
        let mut all_req = Frame::default();
        for i in 0..=MAX_CUSTOM_MESHES {
            let name = format!("req_{i:04}");
            all_req
                .prepared_meshes
                .insert(name.clone(), tri_prepared.clone());
            all_req.instances.push(Instance::new(
                i as u64 + 1,
                name.clone(),
                Primitive::Custom(name),
                Vec3::X * i as f32,
                Material::default(),
            ));
        }
        let ar_b = all_req.custom_mesh_budget();
        assert_eq!(ar_b.registered_total, MAX_CUSTOM_MESHES + 1);
        assert_eq!(ar_b.referenced, MAX_CUSTOM_MESHES + 1);
        assert_eq!(ar_b.unused_total, 0);
        assert_eq!(ar_b.over_registered(), 1);
        assert!(!ar_b.is_within_limits());
        assert!(all_req.retain_referenced_custom_meshes().is_empty());
        let ar_err = all_req.validate().unwrap_err();
        assert_eq!(ar_err.code, "E-RENDER");
        assert!(
            ar_err.message.contains("1025 referenced, 0 unused")
                && !ar_err
                    .message
                    .contains("Frame::retain_referenced_custom_meshes()"),
            "all-referenced cap error should not advise trim: {}",
            ar_err.message
        );

        // 5b. Over-cap with unused > 0 AND referenced > MAX_CUSTOM_MESHES advises trim AND merge/stream.
        let mut over_both = all_req.clone();
        over_both
            .prepared_meshes
            .insert("extra_unused".into(), tri_prepared.clone());
        let ob_err = over_both.validate().unwrap_err();
        assert_eq!(ob_err.code, "E-RENDER");
        assert!(
            ob_err
                .message
                .contains("Frame::retain_referenced_custom_meshes()")
                && ob_err.message.contains("AND merge static geometry")
                && ob_err.message.contains("still 1025 referenced"),
            "over-cap with both unused and >1024 referenced: {}",
            ob_err.message
        );

        // 5c. Over-cap with 0 unused + >8 duplicate keys + >8 missing keys exercises both duplicate
        //     and missing sample truncation (`+N more`) and duplicate-resolution guidance.
        let mut over_dup_miss = Frame::default();
        for i in 0..10 {
            let d = format!("dup_{i:02}");
            over_dup_miss.custom_meshes.insert(d.clone(), make_tri(0.0));
            over_dup_miss
                .prepared_meshes
                .insert(d.clone(), tri_prepared.clone());
            over_dup_miss.instances.push(Instance::new(
                i as u64 + 1,
                d.clone(),
                Primitive::Custom(d),
                Vec3::ZERO,
                Material::default(),
            ));
        }
        for i in 0..(MAX_CUSTOM_MESHES - 19) {
            let n = format!("ok_{i:04}");
            over_dup_miss
                .prepared_meshes
                .insert(n.clone(), tri_prepared.clone());
            over_dup_miss.instances.push(Instance::new(
                100 + i as u64,
                n.clone(),
                Primitive::Custom(n),
                Vec3::ZERO,
                Material::default(),
            ));
        }
        for i in (0..10).rev() {
            let m = format!("miss_{i:02}");
            over_dup_miss.instances.push(Instance::new(
                5000 + i as u64,
                m.clone(),
                Primitive::Custom(m),
                Vec3::ZERO,
                Material::default(),
            ));
        }
        assert_eq!(over_dup_miss.custom_mesh_budget().registered_total, 1025);
        assert_eq!(over_dup_miss.custom_mesh_budget().unused_total, 0);
        let odm_err = over_dup_miss.validate().unwrap_err();
        assert_eq!(odm_err.code, "E-RENDER");
        assert!(
            odm_err
                .message
                .contains("10 duplicate: [\"dup_00\", \"dup_01\", \"dup_02\", \"dup_03\", \"dup_04\", \"dup_05\", \"dup_06\", \"dup_07\", ... (+2 more)]")
                && odm_err
                    .message
                    .contains("10 missing: [\"miss_00\", \"miss_01\", \"miss_02\", \"miss_03\", \"miss_04\", \"miss_05\", \"miss_06\", \"miss_07\", ... (+2 more)]")
                && odm_err.message.contains("resolve duplicate custom_meshes/prepared_meshes keys and stay within MAX_CUSTOM_MESHES")
                && !odm_err.message.contains("Frame::retain_referenced_custom_meshes()"),
            "unexpected over-cap duplicate+missing error: {}",
            odm_err.message
        );

        // 6. Reverse-inserted exact-16 boundary (non-truncated) & 20-item truncation + full sort check.
        let mut exact16 = Frame::default();
        for i in (0..MAX_CUSTOM_MESH_BUDGET_SAMPLE_NAMES).rev() {
            let m = format!("miss_{i:02}");
            let d = format!("dup_{i:02}");
            exact16.custom_meshes.insert(d.clone(), make_tri(0.0));
            exact16.prepared_meshes.insert(d, tri_prepared.clone());
            exact16.instances.push(Instance::new(
                i as u64 + 1,
                m.clone(),
                Primitive::Custom(m),
                Vec3::ZERO,
                Material::default(),
            ));
        }
        let expected_miss16: Vec<String> = (0..MAX_CUSTOM_MESH_BUDGET_SAMPLE_NAMES)
            .map(|i| format!("miss_{i:02}"))
            .collect();
        let expected_dup16: Vec<String> = (0..MAX_CUSTOM_MESH_BUDGET_SAMPLE_NAMES)
            .map(|i| format!("dup_{i:02}"))
            .collect();
        let eb = exact16.custom_mesh_budget();
        assert_eq!(eb.missing_count, MAX_CUSTOM_MESH_BUDGET_SAMPLE_NAMES);
        assert_eq!(eb.missing_names, expected_miss16);
        assert!(!eb.missing_truncated());
        assert_eq!(eb.duplicate_count, MAX_CUSTOM_MESH_BUDGET_SAMPLE_NAMES);
        assert_eq!(eb.duplicate_names, expected_dup16);
        assert!(!eb.duplicate_truncated());

        let mut trunc = exact16;
        for i in
            (MAX_CUSTOM_MESH_BUDGET_SAMPLE_NAMES..(MAX_CUSTOM_MESH_BUDGET_SAMPLE_NAMES + 4)).rev()
        {
            let m = format!("miss_{i:02}");
            let d = format!("dup_{i:02}");
            trunc.custom_meshes.insert(d.clone(), make_tri(0.0));
            trunc.prepared_meshes.insert(d, tri_prepared.clone());
            trunc.instances.push(Instance::new(
                i as u64 + 1,
                m.clone(),
                Primitive::Custom(m),
                Vec3::ZERO,
                Material::default(),
            ));
        }
        let tb = trunc.custom_mesh_budget();
        assert_eq!(tb.missing_count, MAX_CUSTOM_MESH_BUDGET_SAMPLE_NAMES + 4);
        assert_eq!(tb.missing_names, expected_miss16);
        assert!(tb.missing_truncated());
        assert_eq!(tb.duplicate_count, MAX_CUSTOM_MESH_BUDGET_SAMPLE_NAMES + 4);
        assert_eq!(tb.duplicate_names, expected_dup16);
        assert!(tb.duplicate_truncated());

        // Serde round-trip of CustomMeshBudget and CustomMeshTrim.
        let tb_rt: CustomMeshBudget =
            serde_json::from_str(&serde_json::to_string(&tb).unwrap()).unwrap();
        assert_eq!(tb_rt, tb);
        let trim_rt: CustomMeshTrim =
            serde_json::from_str(&serde_json::to_string(&m_trim).unwrap()).unwrap();
        assert_eq!(trim_rt, m_trim);

        // Forged CustomMeshBudget checks across EVERY field in `is_within_limits()`.
        let assert_forged_fails = |mutate: fn(&mut CustomMeshBudget)| {
            let mut b = budget_after.clone();
            mutate(&mut b);
            assert!(!b.is_within_limits());
        };
        assert_forged_fails(|b| b.missing_names.push("x".into()));
        assert_forged_fails(|b| b.missing_count = 1);
        assert_forged_fails(|b| b.duplicate_names.push("d".into()));
        assert_forged_fails(|b| b.duplicate_count = 1);
        assert_forged_fails(|b| b.registered_total = MAX_CUSTOM_MESHES + 1);
        assert_forged_fails(|b| b.registered_total = 0); // disagrees with raw + prepared == 1
        assert_forged_fails(|b| {
            b.registered_raw = MAX_CUSTOM_MESHES;
            b.registered_prepared = 1;
            b.registered_total = MAX_CUSTOM_MESHES + 1;
        });
        assert_forged_fails(|b| {
            // Overflowing sum: usize::MAX + 1 must fail even when max_registered == usize::MAX!
            b.registered_raw = usize::MAX;
            b.registered_prepared = 1;
            b.registered_total = usize::MAX;
            b.max_registered = usize::MAX;
        });
        assert_forged_fails(|b| b.skin_influence_count = MAX_CUSTOM_MESHES + 1);
        assert_forged_fails(|b| b.lightmap_uv_count = MAX_CUSTOM_MESHES + 1);
        assert_forged_fails(|b| b.orphan_skin_influence_count = 1);
        assert_forged_fails(|b| b.orphan_lightmap_uv_count = 1);

        // Empty/whitespace custom mesh keys: unreferenced trims cleanly; referenced stays rejected.
        let mut ws = Frame::default();
        ws.custom_meshes.insert("".into(), make_tri(0.0));
        ws.prepared_meshes
            .insert("   ".into(), tri_prepared.clone());
        assert_eq!(ws.custom_mesh_budget().unused_total, 2);
        let ws_trim = ws.retain_referenced_custom_meshes();
        assert_eq!(ws_trim.custom_meshes, 1);
        assert_eq!(ws_trim.prepared_meshes, 1);
        ws.validate().unwrap();

        ws.prepared_meshes
            .insert("   ".into(), tri_prepared.clone());
        ws.instances.push(Instance::new(
            1,
            "blank_key",
            Primitive::Custom("   ".into()),
            Vec3::ZERO,
            Material::default(),
        ));
        assert!(ws.retain_referenced_custom_meshes().is_empty());
        assert_eq!(ws.validate().unwrap_err().code, "E-RENDER");

        // Empty frame and non-custom-only instances.
        let mut empty = Frame::default();
        assert!(empty.custom_mesh_budget().is_within_limits());
        assert!(empty.retain_referenced_custom_meshes().is_empty());
        empty
            .prepared_meshes
            .insert("p".into(), tri_prepared.clone());
        empty.instances.push(Instance::new(
            1,
            "cube",
            Primitive::cube(1.0, 1.0, 1.0),
            Vec3::ZERO,
            Material::default(),
        ));
        let h_before = empty.ir_hash().unwrap();
        let _ = empty.custom_mesh_budget();
        assert_eq!(
            empty.ir_hash().unwrap(),
            h_before,
            "custom_mesh_budget must never mutate frame or ir_hash"
        );
        let cleared = empty.retain_referenced_custom_meshes();
        assert_eq!(cleared.prepared_meshes, 1);
        assert_ne!(empty.ir_hash().unwrap(), h_before);

        // 7. Stream cap (> MAX_CUSTOM_MESHES) breakdown on BOTH skin_influences AND lightmap_uvs
        //    (distinct counts between maps, plus unused == 0 orphan-missing case and unused > 0 + remaining > 1024).
        let mut skin_over = Frame::default();
        for i in 0..=MAX_CUSTOM_MESHES {
            skin_over
                .skin_influences
                .insert(format!("s{i}"), skin3.clone());
        }
        let s_err = skin_over.validate().unwrap_err();
        assert_eq!(s_err.code, "E-RENDER");
        assert!(
            s_err.message.contains("1025 skin influence streams")
                && s_err.message.contains("1025 unused")
                && s_err.message.contains("1025 orphan")
                && s_err
                    .message
                    .contains("Frame::retain_referenced_custom_meshes()"),
            "unexpected skin stream cap error: {}",
            s_err.message
        );
        assert_eq!(
            skin_over.retain_referenced_custom_meshes().skin_influences,
            MAX_CUSTOM_MESHES + 1
        );
        skin_over.validate().unwrap();

        // Distinct counts: 2 skin_influences vs 1025 lightmap_uvs so swapping fields fails!
        let mut lm_over = Frame::default();
        lm_over.skin_influences.insert("lm_0".into(), skin3.clone());
        lm_over.skin_influences.insert("lm_1".into(), skin3.clone());
        for i in 0..=MAX_CUSTOM_MESHES {
            let name = format!("lm_{i}");
            if i < 2 {
                lm_over
                    .prepared_meshes
                    .insert(name.clone(), tri_prepared.clone());
            }
            lm_over.lightmap_uvs.insert(name, lm3.clone());
        }
        let lm_err = lm_over.validate().unwrap_err();
        assert_eq!(lm_err.code, "E-RENDER");
        assert!(
            lm_err.message.contains("1025 lightmap UV streams")
                && lm_err.message.contains("1025 unused")
                && lm_err.message.contains("1023 orphan")
                && lm_err
                    .message
                    .contains("Frame::retain_referenced_custom_meshes()"),
            "unexpected lightmap stream cap error: {}",
            lm_err.message
        );
        let lm_trim = lm_over.retain_referenced_custom_meshes();
        assert_eq!(lm_trim.prepared_meshes, 2);
        assert_eq!(lm_trim.skin_influences, 2);
        assert_eq!(lm_trim.lightmap_uvs, MAX_CUSTOM_MESHES + 1);
        lm_over.validate().unwrap();

        // Stream cap with 1024 valid referenced meshes + 10 unrelated missing instances (`aaa_00..aaa_09`)
        // + 1 actual orphan stream (`zzz_orphan`): must pinpoint `"zzz_orphan"` (never hiding it behind
        // unrelated missing mesh names), must not suggest registering a 1025th mesh, and must not advise trim.
        let mut base_1024 = Frame::default();
        for i in 0..MAX_CUSTOM_MESHES {
            let name = format!("m_{i:04}");
            base_1024
                .prepared_meshes
                .insert(name.clone(), tri_prepared.clone());
            base_1024.instances.push(Instance::new(
                i as u64 + 1,
                name.clone(),
                Primitive::Custom(name),
                Vec3::ZERO,
                Material::default(),
            ));
        }
        // Exact-1024 valid cap boundary check (meshes + skin_influences + lightmap_uvs == 1024).
        {
            let mut exact_1024 = base_1024.clone();
            for i in 0..MAX_CUSTOM_MESHES {
                let name = format!("m_{i:04}");
                exact_1024
                    .skin_influences
                    .insert(name.clone(), skin3.clone());
                exact_1024.lightmap_uvs.insert(name, lm3.clone());
            }
            let b1024 = exact_1024.custom_mesh_budget();
            assert_eq!(b1024.registered_total, MAX_CUSTOM_MESHES);
            assert_eq!(b1024.skin_influence_count, MAX_CUSTOM_MESHES);
            assert_eq!(b1024.lightmap_uv_count, MAX_CUSTOM_MESHES);
            assert_eq!(b1024.remaining_registered(), 0);
            assert_eq!(b1024.over_registered(), 0);
            assert!(b1024.is_within_limits());
            exact_1024
                .validate()
                .expect("exact MAX_CUSTOM_MESHES frame with matching streams must validate");
        }
        for i in 0..10 {
            let miss = format!("aaa_{i:02}");
            base_1024.instances.push(Instance::new(
                90_000 + i as u64,
                miss.clone(),
                Primitive::Custom(miss),
                Vec3::ZERO,
                Material::default(),
            ));
        }
        base_1024.instances.push(Instance::new(
            99_999,
            "ghost_ref",
            Primitive::Custom("zzz_orphan".into()),
            Vec3::ZERO,
            Material::default(),
        ));

        let mut skin_zero_unused = base_1024.clone();
        for i in 0..MAX_CUSTOM_MESHES {
            skin_zero_unused
                .skin_influences
                .insert(format!("m_{i:04}"), skin3.clone());
        }
        skin_zero_unused
            .skin_influences
            .insert("zzz_orphan".into(), skin3.clone());
        let sz_err = skin_zero_unused.validate().unwrap_err();
        assert_eq!(sz_err.code, "E-RENDER");
        assert!(
            sz_err.message.contains("1025 skin influence streams")
                && sz_err
                    .message
                    .contains("0 unused, 1 orphan: [\"zzz_orphan\"]")
                && !sz_err.message.contains("aaa_00")
                && sz_err.message.contains("remove orphan stream entries")
                && !sz_err.message.contains("register matching custom meshes")
                && !sz_err
                    .message
                    .contains("Frame::retain_referenced_custom_meshes()"),
            "unexpected zero-unused skin cap error: {}",
            sz_err.message
        );
        // Adding 1 unused stream on top (`1026` total, `1` unused -> `1025` would remain after trim)
        // must advise BOTH trim AND removing remaining orphan streams (never registering a 1025th mesh).
        skin_zero_unused
            .skin_influences
            .insert("unused_extra".into(), skin3.clone());
        let sz_both = skin_zero_unused.validate().unwrap_err();
        assert!(
            sz_both
                .message
                .contains("Frame::retain_referenced_custom_meshes()")
                && sz_both.message.contains("1025 would remain")
                && sz_both
                    .message
                    .contains("remove remaining orphan stream entries")
                && !sz_both.message.contains("register matching custom meshes"),
            "unexpected mixed skin cap error: {}",
            sz_both.message
        );

        let mut lm_zero_unused = base_1024;
        for i in 0..MAX_CUSTOM_MESHES {
            lm_zero_unused
                .lightmap_uvs
                .insert(format!("m_{i:04}"), lm3.clone());
        }
        lm_zero_unused
            .lightmap_uvs
            .insert("zzz_orphan".into(), lm3.clone());
        let lz_err = lm_zero_unused.validate().unwrap_err();
        assert_eq!(lz_err.code, "E-RENDER");
        assert!(
            lz_err.message.contains("1025 lightmap UV streams")
                && lz_err
                    .message
                    .contains("0 unused, 1 orphan: [\"zzz_orphan\"]")
                && !lz_err.message.contains("aaa_00")
                && lz_err.message.contains("remove orphan stream entries")
                && !lz_err.message.contains("register matching custom meshes")
                && !lz_err
                    .message
                    .contains("Frame::retain_referenced_custom_meshes()"),
            "unexpected zero-unused lightmap cap error: {}",
            lz_err.message
        );

        // 8. Over-cap duplicate + unused + >1024-referenced remediation matrix (inclusion-exclusion).
        // 8a: 1000 referenced + 25 referenced duplicates + 1 unused = 1026 total (`1025` remains after trim!).
        let mut dup_under_cap_with_unused = Frame::default();
        for i in 0..1000 {
            let name = format!("r_{i:04}");
            dup_under_cap_with_unused
                .prepared_meshes
                .insert(name.clone(), tri_prepared.clone());
            if i < 25 {
                dup_under_cap_with_unused
                    .custom_meshes
                    .insert(name.clone(), make_tri(0.0));
            }
            dup_under_cap_with_unused.instances.push(Instance::new(
                i as u64 + 1,
                name.clone(),
                Primitive::Custom(name),
                Vec3::ZERO,
                Material::default(),
            ));
        }
        dup_under_cap_with_unused
            .prepared_meshes
            .insert("extra_unused".into(), tri_prepared.clone());
        let d8a = dup_under_cap_with_unused.validate().unwrap_err();
        assert!(
            d8a.message
                .contains("Frame::retain_referenced_custom_meshes()")
                && d8a.message.contains(
                    "AND resolve 25 referenced duplicate custom_meshes/prepared_meshes keys"
                )
                && d8a.message.contains("1025 would remain > 1024"),
            "unexpected 8a error: {}",
            d8a.message
        );

        // 8b: 1025 referenced + 1 referenced duplicate + 1 unused = 1027 total -> advises trim + duplicates + merge.
        let mut dup_over_ref_unused = all_req.clone();
        dup_over_ref_unused
            .custom_meshes
            .insert("req_0000".into(), make_tri(0.0));
        dup_over_ref_unused
            .prepared_meshes
            .insert("extra_unused".into(), tri_prepared.clone());
        let d8b = dup_over_ref_unused.validate().unwrap_err();
        assert!(
            d8b.message
                .contains("Frame::retain_referenced_custom_meshes()")
                && d8b.message.contains(
                    "AND resolve 1 referenced duplicate custom_meshes/prepared_meshes keys"
                )
                && d8b.message.contains("AND merge static geometry")
                && d8b
                    .message
                    .contains("still 1025 referenced > 1024, 1026 would remain"),
            "unexpected 8b error: {}",
            d8b.message
        );

        // 8c: 1025 referenced + 1 referenced duplicate + 0 unused = 1026 total -> advises duplicates + merge (no trim).
        let mut dup_over_ref_zero = all_req;
        dup_over_ref_zero
            .custom_meshes
            .insert("req_0000".into(), make_tri(0.0));
        let d8c = dup_over_ref_zero.validate().unwrap_err();
        assert!(
            !d8c.message
                .contains("Frame::retain_referenced_custom_meshes()")
                && d8c.message.contains(
                    "resolve duplicate custom_meshes/prepared_meshes keys AND merge static geometry"
                )
                && d8c.message.contains("still 1025 referenced > 1024"),
            "unexpected 8c error: {}",
            d8c.message
        );

        // 9. Distinct-weight CustomMeshTrim helper assertions + format_name_sample boundaries.
        let t_distinct = CustomMeshTrim {
            custom_meshes: 1,
            prepared_meshes: 2,
            skin_influences: 4,
            lightmap_uvs: 8,
        };
        assert_eq!(t_distinct.meshes_removed(), 3);
        assert_eq!(t_distinct.total_removed(), 15);
        assert!(!t_distinct.is_empty());
        assert!(
            !CustomMeshTrim {
                custom_meshes: 1,
                ..CustomMeshTrim::default()
            }
            .is_empty()
        );
        assert!(
            !CustomMeshTrim {
                prepared_meshes: 1,
                ..CustomMeshTrim::default()
            }
            .is_empty()
        );
        assert!(
            !CustomMeshTrim {
                skin_influences: 1,
                ..CustomMeshTrim::default()
            }
            .is_empty()
        );
        assert!(
            !CustomMeshTrim {
                lightmap_uvs: 1,
                ..CustomMeshTrim::default()
            }
            .is_empty()
        );

        assert_eq!(
            super::super::frame::format_name_sample(&[], 5),
            "[... (+5 more)]"
        );
        let eight: Vec<String> = (0..8).map(|i| format!("n{i}")).collect();
        let exact_eight = super::super::frame::format_name_sample(&eight, 8);
        assert_eq!(
            exact_eight,
            "[\"n0\", \"n1\", \"n2\", \"n3\", \"n4\", \"n5\", \"n6\", \"n7\"]"
        );
    }

    #[test]
    fn issue_354_parallel_skin_prepare_parity_and_frame_order_errors() {
        use crate::mesh::{SkinInfluence, Vertex};

        // 0. Worker budget clamping helper invariants.
        assert_eq!(super::super::frame::effective_prepare_workers(0), 1);
        assert_eq!(super::super::frame::effective_prepare_workers(1), 1);
        assert_eq!(super::super::frame::effective_prepare_workers(4), 4);
        assert_eq!(
            super::super::frame::effective_prepare_workers(MAX_PREPARE_WORKERS),
            MAX_PREPARE_WORKERS
        );
        assert_eq!(
            super::super::frame::effective_prepare_workers(usize::MAX),
            MAX_PREPARE_WORKERS
        );

        let rot_z_t = |angle: f32, tx: f32, ty: f32| -> [f32; 16] {
            let (s, c) = scrim_math::dmath::sin_cos(angle);
            [
                c, s, 0.0, 0.0, -s, c, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, tx, ty, 0.0, 1.0,
            ]
        };
        let make_skinned_mesh =
            |n_verts: usize, two_bone_cancel_at_end: bool| -> (MeshData, SkinInfluenceData) {
                let mut vertices = Vec::with_capacity(n_verts);
                let mut indices = Vec::with_capacity(n_verts.saturating_sub(2) * 3);
                let mut influences = Vec::with_capacity(n_verts);
                for k in 0..n_verts {
                    let t = k as f32 / (n_verts.max(1) as f32);
                    vertices.push(Vertex::new(
                        [t, (k % 7) as f32 * 0.1, 0.0],
                        [0.0, 0.0, 1.0],
                        [t, 0.5],
                    ));
                    if k + 2 < n_verts {
                        indices.extend_from_slice(&[k as u32, (k + 1) as u32, (k + 2) as u32]);
                    }
                    let inf = if two_bone_cancel_at_end && k + 1 == n_verts {
                        // 50/50 blend of bones 0 and 1: fails when bone 1 is -R_x(pi) or opposite of bone 0!
                        SkinInfluence::from_two(0, 0.5, 1, 0.5).unwrap()
                    } else {
                        SkinInfluence::from_two(0, 0.65, 1, 0.35).unwrap()
                    };
                    influences.push(inf);
                }
                (
                    MeshData { vertices, indices },
                    SkinInfluenceData::new(influences).unwrap(),
                )
            };
        let collect_aabb_bits = |p: &PreparedFrame<'_>| -> Vec<[[u32; 3]; 2]> {
            p.frame()
                .instances
                .iter()
                .enumerate()
                .map(|(i, inst)| {
                    let a = p.instance_world_aabb(i, inst).unwrap();
                    [a.min, a.max].map(|v| v.to_array().map(f32::to_bits))
                })
                .collect()
        };

        // 1. Valid mixed frame above MIN_PARALLEL_SKIN_VERTICES: PreparedMesh + raw custom_meshes +
        //    static custom mesh + procedural cube + duplicate & distinct (mesh, palette) pairs.
        //    8 distinct pairs * 6,000 verts = 48,000 >= 32,768 -> exercises parallel worker path!
        let (mesh_prep, inf_prep) = make_skinned_mesh(6_000, false);
        let (mesh_raw, inf_raw) = make_skinned_mesh(6_000, false);
        let (mesh_static, _) = make_skinned_mesh(64, false);

        let mut frame = Frame::default();
        frame
            .prepared_meshes
            .insert("prep".into(), PreparedMesh::new(mesh_prep).unwrap());
        frame.skin_influences.insert("prep".into(), inf_prep);
        frame.custom_meshes.insert("raw".into(), mesh_raw);
        frame.skin_influences.insert("raw".into(), inf_raw);
        frame.custom_meshes.insert("static_m".into(), mesh_static);
        for p in 1..=6u64 {
            frame.skin_palettes.insert(
                p,
                SkinPaletteData::new(vec![
                    rot_z_t(0.11 * p as f32, 0.2 * p as f32, 0.05 * p as f32),
                    rot_z_t(-0.07 * p as f32, -0.1 * p as f32, 0.15 * p as f32),
                ])
                .unwrap(),
            );
        }
        // 6 distinct pairs on "prep" (palettes 1..=6) + 2 distinct pairs on "raw" (palettes 1..=2)
        // + duplicate instances + static custom + procedural primitive.
        let mut next_id = 1u64;
        for p in 1..=6u64 {
            let mut a = Instance::new(
                next_id,
                format!("prep_{p}"),
                Primitive::Custom("prep".into()),
                Vec3::new(p as f32 * 2.0, 0.0, -4.0),
                Material::default(),
            );
            a.skin_palette = Some(p);
            frame.instances.push(a);
            next_id += 1;
        }
        // Duplicate pair ("prep", 2) and ("prep", 5) — must be deduplicated globally!
        for dup_p in [2u64, 5] {
            let mut a = Instance::new(
                next_id,
                format!("prep_dup_{dup_p}"),
                Primitive::Custom("prep".into()),
                Vec3::new(dup_p as f32 * -1.5, 0.5, -5.0),
                Material::default(),
            );
            a.skin_palette = Some(dup_p);
            frame.instances.push(a);
            next_id += 1;
        }
        for p in 1..=2u64 {
            let mut a = Instance::new(
                next_id,
                format!("raw_{p}"),
                Primitive::Custom("raw".into()),
                Vec3::new(0.0, p as f32, -6.0),
                Material::default(),
            );
            a.skin_palette = Some(p);
            frame.instances.push(a);
            next_id += 1;
        }
        frame.instances.push(Instance::new(
            next_id,
            "static_inst",
            Primitive::Custom("static_m".into()),
            Vec3::new(-3.0, 0.0, -4.0),
            Material::default(),
        ));
        next_id += 1;
        frame.instances.push(Instance::new(
            next_id,
            "cube_inst",
            Primitive::cube(1.0, 1.0, 1.0),
            Vec3::new(3.0, 0.0, -4.0),
            Material::default(),
        ));

        let serial = PreparedFrame::prepare(&frame).unwrap();
        let serial_bits = collect_aabb_bits(&serial);
        let serial_scene = serial.scene_aabb().unwrap();
        let serial_stats = serial.skin_stats();
        let serial_hash = serial.ir_hash();
        let serial_inspect = serial.to_inspect_json(320, 180).unwrap();
        assert_eq!(serial_stats.distinct_posed_pairs, 8);
        assert_eq!(serial_stats.skinned_instances, 10);
        assert_eq!(serial_stats.posed_vertices_walked, 48_000);
        assert!(serial_stats.posed_vertices_walked >= MIN_PARALLEL_SKIN_VERTICES);

        for workers in [0usize, 1, 2, 4, 8, MAX_PREPARE_WORKERS, usize::MAX] {
            let mut prep_walks = 0usize;
            let mut raw_walks = 0usize;
            let par = frame.skin_influences["prep"].count_walks(&mut prep_walks, || {
                frame.skin_influences["raw"].count_walks(&mut raw_walks, || {
                    PreparedFrame::prepare_with_workers(&frame, workers).unwrap()
                })
            });
            assert_eq!(
                prep_walks, 6,
                "workers={workers} must walk prep exactly 6 times"
            );
            assert_eq!(
                raw_walks, 2,
                "workers={workers} must walk raw exactly 2 times"
            );
            assert_eq!(collect_aabb_bits(&par), serial_bits, "workers={workers}");
            assert_eq!(par.scene_aabb().unwrap(), serial_scene, "workers={workers}");
            assert_eq!(par.skin_stats(), serial_stats, "workers={workers}");
            assert_eq!(par.ir_hash(), serial_hash, "workers={workers}");
            assert_eq!(
                par.to_inspect_json(320, 180).unwrap(),
                serial_inspect,
                "workers={workers}"
            );

            let owned = OwnedPreparedFrame::prepare_with_workers(frame.clone(), workers).unwrap();
            assert_eq!(collect_aabb_bits(&owned.as_prepared()), serial_bits);
            assert_eq!(owned.skin_stats(), serial_stats);
            assert_eq!(owned.ir_hash(), serial_hash);

            let owned_ret =
                OwnedPreparedFrame::prepare_or_return_with_workers(frame.clone(), workers).unwrap();
            assert_eq!(collect_aabb_bits(&owned_ret.as_prepared()), serial_bits);
            assert_eq!(owned_ret.into_frame(), frame);
        }

        // 2. Shared-key control (1 distinct pair >= MIN_PARALLEL_SKIN_VERTICES across 8 instances)
        //    and small-workload control (2 distinct pairs < MIN_PARALLEL_SKIN_VERTICES).
        let (big_mesh, big_inf) = make_skinned_mesh(34_000, false);
        let mut shared_frame = Frame::default();
        shared_frame
            .prepared_meshes
            .insert("big".into(), PreparedMesh::new(big_mesh).unwrap());
        shared_frame.skin_influences.insert("big".into(), big_inf);
        shared_frame.skin_palettes.insert(
            1,
            SkinPaletteData::new(vec![rot_z_t(0.2, 0.1, 0.0), rot_z_t(-0.2, 0.0, 0.1)]).unwrap(),
        );
        for k in 0..8u64 {
            let mut inst = Instance::new(
                1 + k,
                format!("shared_{k}"),
                Primitive::Custom("big".into()),
                Vec3::new(k as f32, 0.0, -5.0),
                Material::default(),
            );
            inst.skin_palette = Some(1);
            shared_frame.instances.push(inst);
        }
        let mut shared_walks = 0usize;
        let shared_par = shared_frame.skin_influences["big"].count_walks(&mut shared_walks, || {
            PreparedFrame::prepare_with_workers(&shared_frame, 4).unwrap()
        });
        assert_eq!(shared_walks, 1, "shared key must be walked exactly once");
        assert_eq!(shared_par.skin_stats().distinct_posed_pairs, 1);
        assert_eq!(shared_par.skin_stats().skinned_instances, 8);
        assert_eq!(
            collect_aabb_bits(&shared_par),
            collect_aabb_bits(&PreparedFrame::prepare(&shared_frame).unwrap())
        );

        let (small_mesh, small_inf) = make_skinned_mesh(256, false);
        let mut small_frame = Frame::default();
        small_frame
            .prepared_meshes
            .insert("sm".into(), PreparedMesh::new(small_mesh).unwrap());
        small_frame.skin_influences.insert("sm".into(), small_inf);
        for p in 1..=2u64 {
            small_frame.skin_palettes.insert(
                p,
                SkinPaletteData::new(vec![
                    rot_z_t(0.1 * p as f32, 0.0, 0.0),
                    rot_z_t(0.2 * p as f32, 0.0, 0.0),
                ])
                .unwrap(),
            );
            let mut inst = Instance::new(
                p,
                format!("sm_{p}"),
                Primitive::Custom("sm".into()),
                Vec3::ZERO,
                Material::default(),
            );
            inst.skin_palette = Some(p);
            small_frame.instances.push(inst);
        }
        let small_ser = PreparedFrame::prepare(&small_frame).unwrap();
        let small_par = PreparedFrame::prepare_with_workers(&small_frame, 4).unwrap();
        assert_eq!(collect_aabb_bits(&small_par), collect_aabb_bits(&small_ser));
        assert_eq!(small_par.skin_stats(), small_ser.skin_stats());

        // 3. Exact frame-order error parity across all parallel & mixed failure scenarios.
        let assert_exact_err_parity = |bad: &Frame, label: &str| {
            let expected = PreparedFrame::prepare(bad).unwrap_err();
            assert_eq!(expected.code, "E-RENDER", "{label}");
            for workers in [0usize, 1, 2, 4, 8] {
                let got = PreparedFrame::prepare_with_workers(bad, workers).unwrap_err();
                assert_eq!(
                    (got.code, got.message.as_str()),
                    (expected.code, expected.message.as_str()),
                    "{label} workers={workers}"
                );
                let (returned_frame, owned_err) =
                    OwnedPreparedFrame::prepare_or_return_with_workers(bad.clone(), workers)
                        .unwrap_err();
                assert_eq!(
                    returned_frame.instances.len(),
                    bad.instances.len(),
                    "{label} workers={workers} instances len preserved"
                );
                assert_eq!(
                    returned_frame.skin_palettes, bad.skin_palettes,
                    "{label} workers={workers} palettes preserved"
                );
                if bad.camera.fov_y_deg.is_finite()
                    && bad.instances.iter().all(|inst| inst.position.is_finite())
                {
                    assert!(
                        returned_frame == *bad,
                        "{label} workers={workers} frame preserved"
                    );
                }
                assert_eq!(
                    (owned_err.code, owned_err.message.as_str()),
                    (expected.code, expected.message.as_str()),
                    "{label} owned workers={workers}"
                );
            }
        };

        // Construct a cancelling 2-bone palette whose 50/50 blend of bone 0 and bone 1 is singular:
        // bone 0 = I, bone 1 = rot_z(pi) -> 0.5*I + 0.5*diag(-1,-1,1) = diag(0,0,1) (det == 0)!
        let id_mat = [
            1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
        ];
        let flip_xy = [
            -1.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
        ];
        let valid_pal = SkinPaletteData::new(vec![id_mat, rot_z_t(0.25, 0.0, 0.0)]).unwrap();
        let bad_blend_pal = SkinPaletteData::new(vec![id_mat, flip_xy]).unwrap();
        let short_pal = SkinPaletteData::new(vec![id_mat]).unwrap(); // only 1 bone, inf references bone 1!

        // 3a. Multi-pair failure race: heavy job 0 (valid, 20k verts), slow failing job 1 (20k verts,
        //     invalid blend on LAST vertex), O(1)-fast failing job 2 (short palette!), failing job 3.
        //     Must ALWAYS select instances[1] across repeated parallel runs!
        let (mesh_20k, inf_20k) = make_skinned_mesh(20_000, true);
        let mut multi_err = Frame::default();
        multi_err
            .prepared_meshes
            .insert("m20".into(), PreparedMesh::new(mesh_20k).unwrap());
        multi_err.skin_influences.insert("m20".into(), inf_20k);
        multi_err.skin_palettes.insert(1, valid_pal.clone());
        multi_err.skin_palettes.insert(2, bad_blend_pal.clone());
        multi_err.skin_palettes.insert(3, short_pal.clone());
        multi_err.skin_palettes.insert(4, bad_blend_pal.clone());
        for (i, pkey) in [1u64, 2, 3, 4].into_iter().enumerate() {
            let mut inst = Instance::new(
                1 + i as u64,
                format!("actor_{i}"),
                Primitive::Custom("m20".into()),
                Vec3::ZERO,
                Material::default(),
            );
            inst.skin_palette = Some(pkey);
            multi_err.instances.push(inst);
        }
        let multi_expected = PreparedFrame::prepare(&multi_err).unwrap_err();
        assert!(
            multi_expected.message.starts_with("instances[1] (actor_1)"),
            "expected instances[1] slow-blend error, got {}",
            multi_expected.message
        );
        for _ in 0..4 {
            assert_exact_err_parity(&multi_err, "3a slow-blend before fast-short-palette");
        }

        // 3b. Duplicate failing pair at instances[1] & instances[2] before another failing pair at [3]:
        //     must cite instances[1] (not [2] or [3]).
        let mut dup_err = multi_err.clone();
        let mut dup_inst = dup_err.instances[1].clone();
        dup_inst.id = 99;
        dup_inst.label = "actor_1_dup".into();
        dup_err.instances.insert(2, dup_inst);
        assert!(
            PreparedFrame::prepare(&dup_err)
                .unwrap_err()
                .message
                .starts_with("instances[1] (actor_1)")
        );
        assert_exact_err_parity(&dup_err, "3b duplicate failing pair");

        // 3c. Same instance has BOTH failing skin pair AND missing texture -> skin error wins!
        let mut same_inst_err = multi_err.clone();
        same_inst_err.instances[1].material.base_color_texture = Some(999);
        assert!(
            PreparedFrame::prepare(&same_inst_err)
                .unwrap_err()
                .message
                .starts_with("instances[1] (actor_1) skinning validation failed:")
        );
        assert_exact_err_parity(&same_inst_err, "3c same-instance skin before texture");

        // 3d. Passing skin pair on instances[0] + missing texture on instances[0] + failing skin on [1]
        //     -> instances[0] missing texture MUST win (never instances[1] skinning error)!
        let mut early_tex_wins = multi_err.clone();
        early_tex_wins.instances[0].material.base_color_texture = Some(777);
        assert!(
            PreparedFrame::prepare(&early_tex_wins)
                .unwrap_err()
                .message
                .contains("instances[0].material.base_color_texture")
        );
        assert_exact_err_parity(
            &early_tex_wins,
            "3d instances[0] texture beats instances[1] skin",
        );

        // 3e. Failing skin pair on instances[1] + non-skin errors on instances[2]
        //     (bad transform, non-custom skin_palette, missing skin_palette, missing skin_influences,
        //     missing surface shader, missing texture) -> instances[1] skinning error MUST win!
        {
            let mut f_bad_xf = multi_err.clone();
            f_bad_xf.instances[2].position.x = f32::NAN;
            assert_exact_err_parity(&f_bad_xf, "3e-1 skin[1] before bad transform[2]");

            let mut f_non_custom = multi_err.clone();
            f_non_custom.instances[2].mesh = Primitive::cube(1.0, 1.0, 1.0);
            assert_exact_err_parity(&f_non_custom, "3e-2 skin[1] before non-custom[2]");

            let mut f_missing_pal = multi_err.clone();
            f_missing_pal.instances[2].skin_palette = Some(999);
            assert_exact_err_parity(&f_missing_pal, "3e-3 skin[1] before missing palette[2]");

            let mut f_missing_shader = multi_err.clone();
            f_missing_shader.instances[2].material.surface_shader = Some(888);
            assert_exact_err_parity(&f_missing_shader, "3e-4 skin[1] before missing shader[2]");

            let mut f_missing_tex = multi_err.clone();
            f_missing_tex.instances[2].material.base_color_texture = Some(888);
            assert_exact_err_parity(&f_missing_tex, "3e-5 skin[1] before missing texture[2]");
        }

        // 3f. Valid parallel skin jobs (>= 32,768 verts) followed by non-skin error at end -> non-skin error!
        let mut late_tex = frame.clone();
        late_tex
            .instances
            .last_mut()
            .unwrap()
            .material
            .base_color_texture = Some(4242);
        assert!(
            PreparedFrame::prepare(&late_tex)
                .unwrap_err()
                .message
                .contains("missing texture key 4242")
        );
        assert_exact_err_parity(
            &late_tex,
            "3f valid parallel skin then late missing texture",
        );

        // 3g. Untrusted raw Frame::custom_meshes with failing blend / short palette rejected identically.
        let (raw_bad_mesh, raw_bad_inf) = make_skinned_mesh(20_000, true);
        let mut raw_bad = Frame::default();
        raw_bad
            .custom_meshes
            .insert("raw_untrusted".into(), raw_bad_mesh);
        raw_bad
            .skin_influences
            .insert("raw_untrusted".into(), raw_bad_inf);
        raw_bad.skin_palettes.insert(1, valid_pal);
        raw_bad.skin_palettes.insert(2, bad_blend_pal);
        raw_bad.skin_palettes.insert(3, short_pal);
        for (i, pkey) in [1u64, 2, 3].into_iter().enumerate() {
            let mut inst = Instance::new(
                1 + i as u64,
                format!("raw_actor_{i}"),
                Primitive::Custom("raw_untrusted".into()),
                Vec3::ZERO,
                Material::default(),
            );
            inst.skin_palette = Some(pkey);
            raw_bad.instances.push(inst);
        }
        assert_exact_err_parity(&raw_bad, "3g untrusted raw custom_meshes failing blend");

        // 3h. Pre-instance validation error parity.
        let mut bad_cam = frame;
        bad_cam.camera.fov_y_deg = f32::NAN;
        assert_exact_err_parity(&bad_cam, "3h pre-instance camera error");
    }
}
