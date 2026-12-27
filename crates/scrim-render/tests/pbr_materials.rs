use scrim_core::glam::{Vec2, Vec3};
use scrim_render::{
    Frame, Instance, MAX_FRAME_TEXTURE_BYTES, MAX_FRAME_TEXTURES, MAX_UV_MAGNITUDE, Material,
    Primitive, TextureColorSpace, TextureData, build_plane,
};
use serde_json::{Value, json};

fn srgb_1x1(rgba: [u8; 4]) -> TextureData {
    TextureData::from_rgba_srgb(1, 1, rgba).unwrap()
}

fn linear_1x1(rgba: [u8; 4]) -> TextureData {
    TextureData::from_rgba_linear(1, 1, rgba).unwrap()
}

fn assert_render_err<T: std::fmt::Debug>(res: Result<T, scrim_core::Error>) {
    assert_eq!(res.unwrap_err().code, "E-RENDER");
}

#[test]
fn texture_color_space_equality_and_serde_backward_compatibility() {
    let px = [128, 128, 255, 255];
    let srgb = srgb_1x1(px);
    let linear = linear_1x1(px);
    assert_eq!(srgb.color_space(), TextureColorSpace::Srgb);
    assert_eq!(linear.color_space(), TextureColorSpace::Linear);
    assert_ne!(srgb, linear);

    // Srgb omits color_space to remain byte-compatible with pre-M7c JSON.
    let srgb_val = serde_json::to_value(&srgb).unwrap();
    assert!(srgb_val.get("color_space").is_none());
    let srgb_round: TextureData = serde_json::from_value(srgb_val).unwrap();
    assert_eq!(srgb_round, srgb);

    // Linear serializes color_space = "linear" and round-trips cleanly.
    let lin_val = serde_json::to_value(&linear).unwrap();
    assert_eq!(lin_val["color_space"], "linear");
    let lin_round: TextureData = serde_json::from_value(lin_val.clone()).unwrap();
    assert_eq!(lin_round, linear);

    // deny_unknown_fields stays active for both Srgb and Linear textures,
    // and invalid color_space discriminants are rejected.
    let mut forged = lin_val.clone();
    forged["extra"] = Value::Bool(true);
    assert!(serde_json::from_value::<TextureData>(forged).is_err());
    for bad_cs in [json!("hdr"), Value::Null] {
        let mut bad = lin_val.clone();
        bad["color_space"] = bad_cs;
        assert!(serde_json::from_value::<TextureData>(bad).is_err());
    }

    // Legacy Material JSON without v2 fields defaults cleanly.
    let legacy_mat: Material = serde_json::from_value(json!({
        "albedo": [0.5, 0.5, 0.5, 1.0],
        "metallic": 0.2,
        "roughness": 0.6,
        "emissive": [0.0, 0.0, 0.0],
        "checker_scale": 0.0
    }))
    .unwrap();
    assert_eq!(legacy_mat.normal_texture, None);
    assert_eq!(legacy_mat.normal_scale, 1.0);
    assert_eq!(legacy_mat.metallic_roughness_texture, None);
    assert_eq!(legacy_mat.emissive_texture, None);
    assert_eq!(legacy_mat.alpha_cutoff, None);
    assert!(!legacy_mat.has_any_texture());
}

#[test]
fn validation_enforces_color_spaces_bounds_uvs_and_shared_budget() {
    let mut f = Frame::default();
    f.textures.insert(1, srgb_1x1([255, 255, 255, 255]));
    f.textures.insert(2, linear_1x1([128, 128, 255, 255]));
    f.textures.insert(3, linear_1x1([0, 200, 128, 255]));
    f.textures.insert(4, srgb_1x1([255, 128, 0, 255]));

    let mat = Material::matte(1.0, 1.0, 1.0, 0.8)
        .with_base_color_texture(1, [2.0, 2.0], [0.1, 0.2])
        .with_normal_texture(2, 1.5)
        .with_metallic_roughness_texture(3)
        .with_emissive_texture(4, [1.5, 1.5, 1.5])
        .with_alpha_cutoff(0.5);
    assert!(mat.has_any_texture());
    f.instances.push(Instance::new(
        1,
        "panel",
        Primitive::plane(1.0, 1.0),
        Vec3::ZERO,
        mat,
    ));
    f.validate().unwrap();

    // Reject invalid normal_scale and alpha_cutoff values.
    for bad in [-0.001, -1.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut g = f.clone();
        g.instances[0].material.normal_scale = bad;
        assert_render_err(g.validate());
    }
    for ok in [0.0, -0.0, 1.0, 100.0] {
        let mut g = f.clone();
        g.instances[0].material.normal_scale = ok;
        g.validate().unwrap();
    }
    for bad in [-0.001, 1.001, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut g = f.clone();
        g.instances[0].material.alpha_cutoff = Some(bad);
        assert_render_err(g.validate());
    }
    for ok in [0.0, -0.0, 0.5, 1.0] {
        let mut g = f.clone();
        g.instances[0].material.alpha_cutoff = Some(ok);
        g.validate().unwrap();
    }

    // Reject missing keys on every channel.
    {
        let mut g = f.clone();
        g.instances[0].material.normal_texture = Some(999);
        assert_render_err(g.validate());
    }
    {
        let mut g = f.clone();
        g.instances[0].material.metallic_roughness_texture = Some(999);
        assert_render_err(g.validate());
    }
    {
        let mut g = f.clone();
        g.instances[0].material.emissive_texture = Some(999);
        assert_render_err(g.validate());
    }

    // Strict color-space enforcement per channel.
    {
        // Linear bound to base_color_texture -> rejected.
        let mut g = f.clone();
        g.instances[0].material.base_color_texture = Some(2);
        assert_render_err(g.validate());
    }
    {
        // Linear bound to emissive_texture -> rejected.
        let mut g = f.clone();
        g.instances[0].material.emissive_texture = Some(2);
        assert_render_err(g.validate());
    }
    {
        // Srgb bound to normal_texture -> rejected.
        let mut g = f.clone();
        g.instances[0].material.normal_texture = Some(1);
        assert_render_err(g.validate());
    }
    {
        // Srgb bound to metallic_roughness_texture -> rejected.
        let mut g = f.clone();
        g.instances[0].material.metallic_roughness_texture = Some(1);
        assert_render_err(g.validate());
    }

    // Reusing one Srgb key across base+emissive and one Linear key across normal+MR
    // is valid and charges each distinct key only once in the frame budget.
    let chunky_srgb = TextureData::from_rgba_srgb(1024, 512, vec![255; 2 * 1024 * 1024]).unwrap();
    let chunky_lin = TextureData::from_rgba_linear(1024, 512, vec![128; 2 * 1024 * 1024]).unwrap();
    let slots = (MAX_FRAME_TEXTURE_BYTES / chunky_srgb.byte_size()) as u64;
    let mut budget = Frame::default();
    for k in 0..slots {
        let tex = if k % 2 == 0 {
            chunky_srgb.clone()
        } else {
            chunky_lin.clone()
        };
        budget.textures.insert(k, tex);
    }
    for pair in 0..(slots / 2) {
        let sk = pair * 2;
        let lk = pair * 2 + 1;
        let m = Material::default()
            .with_base_color_texture(sk, [1.0, 1.0], [0.0, 0.0])
            .with_emissive_texture(sk, [1.0, 1.0, 1.0])
            .with_normal_texture(lk, 1.0)
            .with_metallic_roughness_texture(lk);
        budget.instances.push(Instance::new(
            pair,
            "shared",
            Primitive::cube(1.0, 1.0, 1.0),
            Vec3::ZERO,
            m,
        ));
    }
    budget.validate().unwrap();
    // One extra distinct texture pushes over MAX_FRAME_TEXTURE_BYTES.
    budget
        .textures
        .insert(999, linear_1x1([128, 128, 255, 255]));
    budget.instances[0].material.normal_texture = Some(999);
    assert_render_err(budget.validate());

    // Distinct key count cap spans all 4 slots together.
    let mut count_cap = Frame::default();
    for k in 0..=(MAX_FRAME_TEXTURES as u64) {
        count_cap
            .textures
            .insert(k, linear_1x1([128, 128, 255, 255]));
    }
    for k in 0..(MAX_FRAME_TEXTURES as u64) {
        count_cap.instances.push(Instance::new(
            k,
            "n",
            Primitive::plane(1.0, 1.0),
            Vec3::ZERO,
            Material::default().with_normal_texture(k, 1.0),
        ));
    }
    count_cap.validate().unwrap();
    count_cap.instances.push(Instance::new(
        9999,
        "overflow",
        Primitive::plane(1.0, 1.0),
        Vec3::ZERO,
        Material::default().with_metallic_roughness_texture(MAX_FRAME_TEXTURES as u64),
    ));
    assert_render_err(count_cap.validate());

    // Custom mesh UV magnitude bound applies when ANY texture channel is bound.
    let mut uv_frame = Frame::default();
    let mut mesh = build_plane(Vec2::ONE, 1);
    mesh.vertices[0].uv = [MAX_UV_MAGNITUDE * 2.0, 0.0];
    uv_frame.custom_meshes.insert("bad_uv".into(), mesh);
    uv_frame.textures.insert(1, srgb_1x1([255, 255, 255, 255]));
    uv_frame
        .textures
        .insert(2, linear_1x1([128, 128, 255, 255]));
    uv_frame.instances.push(Instance::new(
        1,
        "custom",
        Primitive::Custom("bad_uv".into()),
        Vec3::ZERO,
        Material::default(),
    ));
    // Untextured custom mesh with large UVs is allowed.
    uv_frame.validate().unwrap();
    for m in [
        Material::default().with_normal_texture(2, 1.0),
        Material::default().with_metallic_roughness_texture(2),
        Material::default().with_emissive_texture(1, [1.0, 1.0, 1.0]),
    ] {
        uv_frame.instances[0].material = m;
        assert_render_err(uv_frame.validate());
    }
}

#[test]
fn ir_hash_preserves_v1_and_separates_all_pbr_v2_fields_and_inspect_json() {
    // Legacy and PR #27 hashes remain bit-identical.
    assert_eq!(Frame::default().ir_hash().unwrap(), "536faa3da6c1827c");

    let mut base = Frame::default();
    base.textures.insert(1, srgb_1x1([200, 180, 160, 255]));
    base.textures.insert(2, linear_1x1([128, 128, 255, 255]));
    base.textures.insert(3, linear_1x1([0, 180, 90, 255]));
    base.textures.insert(4, srgb_1x1([255, 100, 20, 255]));
    base.instances.push(Instance::new(
        7,
        "crate",
        Primitive::cube(1.0, 1.0, 1.0),
        Vec3::ZERO,
        Material::default(),
    ));

    // Unused texture color_space change perturbs ir_hash.
    let mut srgb_only = Frame::default();
    srgb_only
        .textures
        .insert(10, srgb_1x1([128, 128, 255, 255]));
    let mut lin_only = Frame::default();
    lin_only
        .textures
        .insert(10, linear_1x1([128, 128, 255, 255]));
    assert_ne!(srgb_only.ir_hash().unwrap(), lin_only.ir_hash().unwrap());

    let h0 = base.ir_hash().unwrap();

    // normal_scale unbound change + -0.0 canonicalization.
    let mut g = base.clone();
    g.instances[0].material.normal_scale = 0.0;
    let h_ns0 = g.ir_hash().unwrap();
    assert_ne!(h_ns0, h0);
    g.instances[0].material.normal_scale = -0.0;
    assert_eq!(g.ir_hash().unwrap(), h_ns0);

    // normal_texture, metallic_roughness_texture, emissive_texture, alpha_cutoff.
    let mut g_norm = base.clone();
    g_norm.instances[0].material.normal_texture = Some(2);
    assert_ne!(g_norm.ir_hash().unwrap(), h0);

    let mut g_mr = base.clone();
    g_mr.instances[0].material.metallic_roughness_texture = Some(3);
    assert_ne!(g_mr.ir_hash().unwrap(), h0);

    let mut g_em = base.clone();
    g_em.instances[0].material.emissive_texture = Some(4);
    assert_ne!(g_em.ir_hash().unwrap(), h0);

    let mut g_cut0 = base.clone();
    g_cut0.instances[0].material.alpha_cutoff = Some(0.0);
    let h_cut0 = g_cut0.ir_hash().unwrap();
    assert_ne!(h_cut0, h0);
    g_cut0.instances[0].material.alpha_cutoff = Some(-0.0);
    assert_eq!(g_cut0.ir_hash().unwrap(), h_cut0);
    g_cut0.instances[0].material.alpha_cutoff = Some(0.5);
    assert_ne!(g_cut0.ir_hash().unwrap(), h_cut0);

    // Inspect JSON exposes all new fields without leaking raw pixel bytes.
    base.instances[0].material = Material::default()
        .with_base_color_texture(1, [2.0, 3.0], [0.25, 0.5])
        .with_normal_texture(2, 0.75)
        .with_metallic_roughness_texture(3)
        .with_emissive_texture(4, [2.0, 1.0, 0.5])
        .with_alpha_cutoff(0.4);
    let inspect = base.to_inspect_json(128, 128).unwrap();
    assert!(!inspect.to_string().contains("rgba"));
    assert_eq!(inspect["textures"][0]["color_space"], "srgb");
    assert_eq!(inspect["textures"][1]["color_space"], "linear");
    let inst = &inspect["instances"][0];
    assert_eq!(inst["base_color_texture"], 1);
    assert_eq!(inst["normal_texture"], 2);
    assert_eq!(inst["normal_scale"], 0.75);
    assert_eq!(inst["metallic_roughness_texture"], 3);
    assert_eq!(inst["emissive_texture"], 4);
    assert_eq!(inst["alpha_cutoff"], json!(0.4_f32));
}
