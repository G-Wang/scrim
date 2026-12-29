#![forbid(unsafe_code)]

use scrim_math::glam::Vec3;
use scrim_render::{Frame, Instance, Material, Primitive, SurfaceShaderData};
use scrim_web_three_wasm::{
    CustomSurfaceMeta, INSTANCE_STREAM_HEADER_BYTES, INSTANCE_STREAM_RECORD_STRIDE,
    MaterialExtMeta, pack_frame_instances_json, pack_frame_instances_stream,
    pack_frame_surface_shaders_meta, pack_material_ext_json, unpack_frame_instances_stream,
};
use std::collections::BTreeMap;

const STEEL_GLOW_WGSL: &str = r#"fn eval_surface(in: SurfaceInput) -> SurfaceOutput {
    var o = surface_output_from_input(in);
    o.emissive = vec3f(in.params[0].x, in.params[2].w, in.params[3].y);
    return o;
}"#;

fn expected_hex_hash(shader: &SurfaceShaderData) -> String {
    let h = shader.content_hash();
    format!("{:016x}{:016x}", h[0], h[1])
}

#[test]
fn surface_transport_probe() -> Result<(), Box<dyn std::error::Error>> {
    let shader = SurfaceShaderData::new(STEEL_GLOW_WGSL)?;
    let expected_hash = expected_hex_hash(&shader);

    let mut frame = Frame::default();
    frame.surface_shaders.insert(22, shader);
    let mat = Material {
        surface_shader: Some(22),
        ..Default::default()
    };
    frame.instances.push(Instance::new(
        1,
        "steel",
        Primitive::cube(0.5, 0.5, 0.5),
        Vec3::ZERO,
        mat,
    ));

    let live = BTreeMap::new();
    let pack = |f: &Frame| -> Result<_, scrim_core::Error> {
        let mut bin = Vec::new();
        let dicts = pack_frame_instances_stream(f, &live, &mut bin)?;
        let json_inst = pack_frame_instances_json(f, &live)?;
        Ok((bin, dicts, json_inst))
    };

    let (bin_cold, dicts_cold, json_cold) = pack(&frame)?;
    let hash_cold = frame.ir_hash()?;

    frame.instances[0].material.surface_params[0][0] = 8.0;
    let (bin_hot, dicts_hot, json_hot) = pack(&frame)?;
    let hash_hot = frame.ir_hash()?;

    // Native IR hashes differ while the fixed 128-byte "SCRI" v1 binary stream stays byte-identical.
    assert_ne!(hash_cold, hash_hot);
    assert_eq!(
        bin_cold.len(),
        INSTANCE_STREAM_HEADER_BYTES + INSTANCE_STREAM_RECORD_STRIDE
    );
    assert_eq!(
        bin_cold, bin_hot,
        "128-byte SCRI v1 binary record must remain unchanged"
    );

    // Both the sparse material_ext sidecar and JSON pack surface the shader key, hash, and param delta.
    assert_ne!(dicts_cold, dicts_hot);
    assert_ne!(json_cold, json_hot);

    let cold_cs = dicts_cold.material_ext[&0]
        .custom_surface
        .as_ref()
        .expect("cold cube must carry custom_surface metadata");
    let hot_cs = dicts_hot.material_ext[&0]
        .custom_surface
        .as_ref()
        .expect("hot cube must carry custom_surface metadata");
    assert_eq!(cold_cs.surface_shader.as_deref(), Some("22"));
    assert_eq!(hot_cs.surface_shader.as_deref(), Some("22"));
    assert_eq!(
        cold_cs.content_hash.as_deref(),
        Some(expected_hash.as_str())
    );
    assert_eq!(hot_cs.content_hash.as_deref(), Some(expected_hash.as_str()));
    assert_eq!(cold_cs.surface_params, [[0.0; 4]; 4]);
    assert_eq!(hot_cs.surface_params[0][0], 8.0);

    // Exact round-trip parity between typed stream + material_ext and JSON path.
    assert_eq!(
        unpack_frame_instances_stream(&dicts_cold, &bin_cold)?,
        json_cold
    );
    assert_eq!(
        unpack_frame_instances_stream(&dicts_hot, &bin_hot)?,
        json_hot
    );

    Ok(())
}

#[test]
fn shared_shader_two_instances_delta_repeated_ids_and_all_four_param_rows()
-> Result<(), Box<dyn std::error::Error>> {
    let shader_key: u64 = u64::MAX - 5; // > 2^53 to verify decimal-string precision
    let dangling_key: u64 = (1_u64 << 53) + 99;
    let shader = SurfaceShaderData::new(STEEL_GLOW_WGSL)?;
    let expected_hash = expected_hex_hash(&shader);
    let expected_bytes = shader.byte_size();

    let mut frame = Frame::default();
    frame.surface_shaders.insert(shader_key, shader);

    // Record 0 & Record 1 share BOTH the same repeated Instance::id (77) AND the same shader_key.
    // Only per-instance surface_params differ across rows 0, 2, and 3 (all 16 floats).
    let mut cold_mat = Material {
        surface_shader: Some(shader_key),
        ..Default::default()
    };
    // Verify -0.0 canonicalizes to +0.0 cleanly.
    cold_mat.surface_params[1][2] = -0.0;

    let mut hot_mat = Material {
        surface_shader: Some(shader_key),
        ..Default::default()
    };
    hot_mat.surface_params[0][0] = 8.0;
    hot_mat.surface_params[2][3] = -0.5;
    hot_mat.surface_params[3][1] = 1.25;

    // Record 2: plain base PBR instance (must stay absent from sparse material_ext & JSON `material.ext`).
    let base_mat = Material::matte(0.4, 0.5, 0.6, 0.7);

    // Record 3: dangling shader key absent from frame.surface_shaders -> content_hash: null.
    let dangling_mat = Material {
        surface_shader: Some(dangling_key),
        ..Default::default()
    };

    // Record 4: params-only instance (surface_shader: None, non-zero lane in row 3).
    let mut params_only_mat = Material::default();
    params_only_mat.surface_params[3][3] = 2.5;

    frame.instances = vec![
        Instance::new(
            77,
            "steel_cold",
            Primitive::cube(0.5, 0.5, 0.5),
            Vec3::new(-1.5, 0.5, 0.0),
            cold_mat,
        ),
        Instance::new(
            77,
            "steel_hot",
            Primitive::cube(0.5, 0.5, 0.5),
            Vec3::new(1.5, 0.5, 0.0),
            hot_mat,
        ),
        Instance::new(
            88,
            "plain_anvil",
            Primitive::cube(0.5, 0.5, 0.5),
            Vec3::new(0.0, 0.5, -2.0),
            base_mat,
        ),
        Instance::new(
            99,
            "dangling_prop",
            Primitive::cube(0.25, 0.25, 0.25),
            Vec3::new(0.0, 1.0, 2.0),
            dangling_mat,
        ),
        Instance::new(
            100,
            "params_only_prop",
            Primitive::cube(0.25, 0.25, 0.25),
            Vec3::new(2.0, 1.0, 2.0),
            params_only_mat,
        ),
    ];

    let live = BTreeMap::new();
    let mut bin = Vec::new();
    let dicts = pack_frame_instances_stream(&frame, &live, &mut bin)?;
    let json_instances = pack_frame_instances_json(&frame, &live)?;
    let unpacked = unpack_frame_instances_stream(&dicts, &bin)?;

    assert_eq!(
        bin.len(),
        INSTANCE_STREAM_HEADER_BYTES + 5 * INSTANCE_STREAM_RECORD_STRIDE
    );
    assert_eq!(unpacked, json_instances);

    // Sparse sidecar contains records 0, 1, 3, 4 and omits plain PBR record 2.
    assert_eq!(
        dicts.material_ext.keys().copied().collect::<Vec<u32>>(),
        vec![0, 1, 3, 4]
    );
    assert!(json_instances[2]["material"].get("ext").is_none());

    // Record 0 (cold) vs Record 1 (hot) stay cleanly separated despite identical Instance::id = 77.
    let ext0 = dicts.material_ext[&0].custom_surface.as_ref().unwrap();
    let ext1 = dicts.material_ext[&1].custom_surface.as_ref().unwrap();
    assert_eq!(
        ext0.surface_shader.as_deref(),
        Some(shader_key.to_string().as_str())
    );
    assert_eq!(
        ext1.surface_shader.as_deref(),
        Some(shader_key.to_string().as_str())
    );
    assert_eq!(ext0.content_hash.as_deref(), Some(expected_hash.as_str()));
    assert_eq!(ext1.content_hash.as_deref(), Some(expected_hash.as_str()));
    assert_eq!(ext0.surface_params[1][2].to_bits(), 0.0_f32.to_bits());
    assert_eq!(ext0.surface_params, [[0.0; 4]; 4]);
    assert_eq!(ext1.surface_params[0], [8.0, 0.0, 0.0, 0.0]);
    assert_eq!(ext1.surface_params[2], [0.0, 0.0, 0.0, -0.5]);
    assert_eq!(ext1.surface_params[3], [0.0, 1.25, 0.0, 0.0]);

    // Record 3 (dangling shader key): key preserved as decimal string, content_hash is explicit null.
    let ext3 = dicts.material_ext[&3].custom_surface.as_ref().unwrap();
    assert_eq!(
        ext3.surface_shader.as_deref(),
        Some(dangling_key.to_string().as_str())
    );
    assert_eq!(ext3.content_hash, None);
    assert!(
        json_instances[3]["material"]["ext"]["custom_surface"]["content_hash"].is_null(),
        "dangling shader key must emit explicit null content_hash"
    );

    // Record 4 (params-only): surface_shader and content_hash are null, row 3 lane preserved.
    let ext4 = dicts.material_ext[&4].custom_surface.as_ref().unwrap();
    assert_eq!(ext4.surface_shader, None);
    assert_eq!(ext4.content_hash, None);
    assert_eq!(ext4.surface_params[3][3], 2.5);

    // Frame-level surface_shaders metadata carries byte_size and 128-bit hex content_hash.
    let ss_meta = pack_frame_surface_shaders_meta(&frame);
    assert_eq!(ss_meta.len(), 1);
    let ss_entry = &ss_meta[&shader_key.to_string()];
    assert_eq!(ss_entry["byte_size"], expected_bytes);
    assert_eq!(ss_entry["content_hash"], expected_hash);

    // pack_material_ext_json encodes canonical record-index string keys.
    let ext_json = pack_material_ext_json(&dicts.material_ext)?;
    assert_eq!(ext_json.len(), 4);
    assert_eq!(
        ext_json["1"]["custom_surface"]["surface_params"][2][3],
        -0.5
    );
    assert_eq!(
        ext_json["1"]["custom_surface"]["surface_params"][3][1],
        1.25
    );

    Ok(())
}

#[test]
fn material_ext_rejects_malformed_and_non_finite_inputs() {
    let live = BTreeMap::new();

    // 1. Both stream and JSON packers reject NaN / +Inf / -Inf in surface_params,
    //    and stream packer leaves caller's output buffer untouched on error.
    for bad_val in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut frame = Frame::default();
        let mut mat = Material {
            surface_shader: Some(22),
            ..Default::default()
        };
        mat.surface_params[3][2] = bad_val;
        frame.instances.push(Instance::new(
            1,
            "bad_param",
            Primitive::cube(0.5, 0.5, 0.5),
            Vec3::ZERO,
            mat,
        ));
        let mut buf = vec![0xAA_u8, 0xBB_u8];
        assert!(
            pack_frame_instances_stream(&frame, &live, &mut buf).is_err(),
            "non-finite surface_params ({bad_val}) must be rejected by stream packer"
        );
        assert_eq!(
            buf,
            vec![0xAA_u8, 0xBB_u8],
            "stream packer must not clobber out buffer when surface_params validation fails"
        );
        assert!(
            pack_frame_instances_json(&frame, &live).is_err(),
            "non-finite surface_params ({bad_val}) must be rejected by JSON packer rather than emitting null"
        );
    }

    // Build a valid 1-instance stream to mutate dicts.material_ext against.
    let mut ok_frame = Frame::default();
    ok_frame.instances.push(Instance::new(
        1,
        "cube",
        Primitive::cube(0.5, 0.5, 0.5),
        Vec3::ZERO,
        Material::default(),
    ));
    let mut bin = Vec::new();
    let base_dicts = pack_frame_instances_stream(&ok_frame, &live, &mut bin).unwrap();

    let valid_hash = "0123456789abcdef0123456789abcdef".to_string();
    let valid_ext = MaterialExtMeta {
        custom_surface: Some(CustomSurfaceMeta {
            surface_shader: Some("22".to_string()),
            content_hash: Some(valid_hash.clone()),
            surface_params: [[0.0; 4]; 4],
        }),
    };

    // 2. OOB record index in material_ext.
    let mut d = base_dicts.clone();
    d.material_ext.insert(1, valid_ext.clone());
    assert!(unpack_frame_instances_stream(&d, &bin).is_err());

    // 3. Empty MaterialExtMeta entry.
    let mut d = base_dicts.clone();
    d.material_ext.insert(0, MaterialExtMeta::default());
    assert!(unpack_frame_instances_stream(&d, &bin).is_err());
    assert!(pack_material_ext_json(&d.material_ext).is_err());

    // 4. Malformed surface_shader keys (empty, leading zero, negative, > u64::MAX).
    for bad_key in ["", "022", "-1", "abc", "18446744073709551616"] {
        let mut d = base_dicts.clone();
        d.material_ext.insert(
            0,
            MaterialExtMeta {
                custom_surface: Some(CustomSurfaceMeta {
                    surface_shader: Some(bad_key.to_string()),
                    content_hash: None,
                    surface_params: [[0.0; 4]; 4],
                }),
            },
        );
        assert!(
            unpack_frame_instances_stream(&d, &bin).is_err(),
            "bad surface_shader `{bad_key}` must fail validation"
        );
    }

    // 5. Malformed content_hash (too short, uppercase, non-hex) and hash without shader key.
    for bad_hash in [
        "0123456789abcdef",
        "0123456789ABCDEF0123456789ABCDEF",
        "0123456789abcdef0123456789abcdeg",
    ] {
        let mut d = base_dicts.clone();
        d.material_ext.insert(
            0,
            MaterialExtMeta {
                custom_surface: Some(CustomSurfaceMeta {
                    surface_shader: Some("22".to_string()),
                    content_hash: Some(bad_hash.to_string()),
                    surface_params: [[0.0; 4]; 4],
                }),
            },
        );
        assert!(
            unpack_frame_instances_stream(&d, &bin).is_err(),
            "bad content_hash `{bad_hash}` must fail validation"
        );
    }
    let mut d = base_dicts.clone();
    d.material_ext.insert(
        0,
        MaterialExtMeta {
            custom_surface: Some(CustomSurfaceMeta {
                surface_shader: None,
                content_hash: Some(valid_hash),
                surface_params: [[1.0, 0.0, 0.0, 0.0], [0.0; 4], [0.0; 4], [0.0; 4]],
            }),
        },
    );
    assert!(unpack_frame_instances_stream(&d, &bin).is_err());

    // 6. Null surface_shader with all-zero surface_params.
    let mut d = base_dicts.clone();
    d.material_ext.insert(
        0,
        MaterialExtMeta {
            custom_surface: Some(CustomSurfaceMeta {
                surface_shader: None,
                content_hash: None,
                surface_params: [[0.0; 4]; 4],
            }),
        },
    );
    assert!(unpack_frame_instances_stream(&d, &bin).is_err());

    // 7. Non-finite surface_params inside material_ext.
    let mut d = base_dicts.clone();
    d.material_ext.insert(
        0,
        MaterialExtMeta {
            custom_surface: Some(CustomSurfaceMeta {
                surface_shader: Some("22".to_string()),
                content_hash: None,
                surface_params: [[f32::NAN, 0.0, 0.0, 0.0], [0.0; 4], [0.0; 4], [0.0; 4]],
            }),
        },
    );
    assert!(unpack_frame_instances_stream(&d, &bin).is_err());

    // 8. Unknown fields rejected by serde deny_unknown_fields.
    assert!(serde_json::from_str::<MaterialExtMeta>(r#"{"unknown": 1}"#).is_err());
    assert!(
        serde_json::from_str::<MaterialExtMeta>(
            r#"{"custom_surface":{"surface_shader":"22","content_hash":null,"surface_params":[[0,0,0,0],[0,0,0,0],[0,0,0,0],[0,0,0,0]],"extra":true}}"#
        )
        .is_err()
    );
}
