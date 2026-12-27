#![forbid(unsafe_code)]
use scrim_core::glam::Vec3;
use scrim_render::{
    Frame, Instance, MAX_FRAME_TEXTURE_BYTES, MAX_FRAME_TEXTURES, MAX_TEXTURE_DIMENSION,
    MAX_TEXTURES, Material, Primitive, TextureData,
};
use serde_json::{Value, json};

fn image(w: u32, h: u32, bytes: &[u8]) -> TextureData {
    TextureData::from_rgba_srgb(w, h, bytes).unwrap()
}
fn solid() -> TextureData {
    image(1, 1, &[128, 10, 20, 255])
}
fn object(key: u64) -> Instance {
    Instance::new(
        key,
        "tile",
        Primitive::cube(1., 1., 1.),
        Vec3::ZERO,
        Material::default().with_base_color_texture(key, [1.; 2], [0.; 2]),
    )
}
fn assert_render_error<T: std::fmt::Debug>(res: Result<T, scrim_core::Error>) {
    assert_eq!(res.unwrap_err().code, "E-RENDER");
}

#[test]
fn construction_serde_and_inspection_preserve_pixel_invariants() {
    for (w, h, len) in [
        (0, 1, 0),
        (1, 0, 0),
        (1, 2, 7),
        (1, 2, 9),
        (u32::MAX, u32::MAX, 0),
        (
            MAX_TEXTURE_DIMENSION + 1,
            1,
            4 * (MAX_TEXTURE_DIMENSION as usize + 1),
        ),
    ] {
        assert_render_error(TextureData::from_rgba_srgb(w, h, vec![0; len]));
    }
    let mut f = Frame::default();
    let mut o = object(4);
    o.material = Material::matte(0.7, 0.8, 0.1, 0.33);
    f.instances.push(o);
    let mut legacy = serde_json::to_value(&f).unwrap();
    legacy.as_object_mut().unwrap().remove("textures");
    let m = legacy["instances"][0]["material"].as_object_mut().unwrap();
    for name in ["base_color_texture", "uv_scale", "uv_offset"] {
        m.remove(name);
    }
    let back: Frame = serde_json::from_value(legacy).unwrap();
    assert_eq!(back.ir_hash().unwrap(), "bd693fbb107ed7c7");
    assert_eq!(f, back);
    assert_eq!(f.ir_hash().unwrap(), back.ir_hash().unwrap());
    let bytes = [12, 7, 11, 255, 42, 5, 30, 254];
    let t = image(2, 1, &bytes);
    assert!(t.has_alpha());
    assert!(!solid().has_alpha());
    assert!(std::ptr::eq(t.rgba(), t.clone().rgba()));
    f.textures.insert(10, t.clone());
    f.instances[0].material =
        f.instances[0]
            .material
            .with_base_color_texture(10, [1., -2.], [0.2, 0.4]);
    let bytes = serde_json::to_vec(&f).unwrap();
    let back: Frame = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(back.ir_hash().unwrap(), "5f63df47a66b2ad3");
    assert_eq!(back, f);
    assert_eq!(back.textures[&10].content_hash(), t.content_hash());
    let json = f.to_inspect_json(120, 120).unwrap();
    assert_eq!(json["texture_count"], 1);
    let item = &json["instances"][0];
    assert_eq!(item["base_color_texture"], 10);
    assert_eq!(item["uv_scale"], json!([1., -2.]));
    assert_eq!(item["uv_offset"], json!([0.2_f32, 0.4_f32]));
    let meta = &json["textures"][0];
    assert_eq!(meta["byte_size"], 8);
    assert_eq!(meta["has_alpha"], true);
    assert_eq!(meta["key"], 10);
    assert_eq!(meta["width"], 2);
    assert_eq!(meta["height"], 1);
    assert_eq!(meta["content_hash"].as_str().unwrap().len(), 32);
    assert!(!json.to_string().contains("rgba"));
    let mut corrupt: Value = serde_json::from_slice(&bytes).unwrap();
    corrupt["textures"]["5"] = json!({"width":1,"height":2,"rgba":[1,2,3,4]});
    assert!(
        serde_json::from_value::<Frame>(corrupt).is_err(),
        "unreferenced short image"
    );
    let mut forged = serde_json::to_value(&t).unwrap();
    forged["has_alpha"] = Value::Bool(false);
    assert!(serde_json::from_value::<TextureData>(forged).is_err());
}

#[test]
fn hash_separates_images_bindings_and_unbound_uvs() {
    let mut f = Frame::default();
    f.instances.push(object(0));
    f.instances[0].material = Material::default();
    let hash = |f: &Frame| f.ir_hash().unwrap();
    let plain = hash(&f);
    assert_eq!(hash(&Frame::default()), "536faa3da6c1827c");
    f.instances[0].material.uv_offset[1] = -0.;
    assert_eq!(plain, hash(&f));
    f.instances[0].material.uv_offset[1] = 0.1;
    assert_ne!(plain, hash(&f));
    f.instances[0].material.uv_offset = [0.; 2];
    let rgba = [150, 112, 67, 255, 190, 0, 5, 255];
    f.textures.insert(0, image(1, 2, &rgba));
    let unused = hash(&f);
    assert_ne!(unused, plain);
    f.textures.insert(0, image(2, 1, &rgba));
    assert_ne!(unused, hash(&f));
    let a = hash(&f);
    f.textures
        .insert(0, image(2, 1, &[150, 112, 67, 255, 190, 0, 6, 255]));
    assert_ne!(a, hash(&f));
    f.textures.clear();
    f.textures.insert(1, image(1, 2, &rgba));
    assert_ne!(unused, hash(&f));
    f.textures.insert(0, image(1, 2, &rgba));
    let unbound = hash(&f);
    f.instances[0].material.base_color_texture = Some(0);
    let bound = hash(&f);
    assert_ne!(unbound, bound);
    f.instances[0].material.base_color_texture = Some(1);
    assert_ne!(bound, hash(&f));
    f.instances[0].material.base_color_texture = Some(0);
    f.instances[0].material.uv_offset = [-0., -0.];
    assert_eq!(bound, hash(&f));
    f.instances[0].material.uv_scale[0] = 2.;
    let scaled = hash(&f);
    assert_ne!(bound, scaled);
    f.instances[0].material.uv_offset[1] = 0.1;
    assert_ne!(scaled, hash(&f));
}

#[test]
fn validation_charges_distinct_references_and_checks_unbound_uvs() {
    let mut f = Frame::default();
    f.instances.push(object(0));
    assert_render_error(f.ir_hash());
    f.textures.insert(0, solid());
    for value in [
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::MAX,
        -f32::MAX,
    ] {
        for i in 0..2 {
            let mut g = f.clone();
            g.instances[0].material.uv_scale[i] = value;
            assert_render_error(g.validate());
            g.instances[0].material = Material::default();
            g.instances[0].material.uv_offset[i] = value;
            assert_render_error(g.to_inspect_json(32, 32));
        }
    }
    for i in 1..MAX_TEXTURES as u64 {
        f.textures.insert(i, solid());
    }
    f.validate().unwrap();
    f.textures.insert(u64::MAX, solid());
    assert_render_error(f.validate());
    f.textures.remove(&u64::MAX);
    f.instances = (0..MAX_FRAME_TEXTURES as u64).map(object).collect();
    f.validate().unwrap();
    f.instances.push(object(MAX_FRAME_TEXTURES as u64));
    assert_render_error(f.validate());

    // Shared storage keeps this boundary test small while logical keys remain distinct.
    let chunky = TextureData::from_rgba_srgb(1024, 512, vec![255; 2 * 1024 * 1024]).unwrap();
    let n = (MAX_FRAME_TEXTURE_BYTES / chunky.byte_size()) as u64;
    f.textures = (0..=n).map(|key| (key, chunky.clone())).collect();
    f.instances = (0..n).map(object).collect();
    let mut copy = object(0);
    copy.id = n + 1;
    f.instances.push(copy);
    f.validate().unwrap();
    f.instances.push(object(n));
    assert_render_error(f.ir_hash());
    f.instances.clear();
    let slots = (scrim_render::MAX_REGISTERED_TEXTURE_BYTES / chunky.byte_size()) as u64;
    f.textures = (0..slots).map(|k| (k, chunky.clone())).collect();
    f.validate().unwrap();
    f.textures.insert(slots, solid());
    assert_render_error(f.validate());
}

#[test]
fn registry_rejects_duplicate_and_excess_keys_before_reading_the_value() {
    let tile = serde_json::to_string(&solid()).unwrap();
    for (n, key, reason) in [
        (1, 0, "duplicate texture key"),
        (MAX_TEXTURES, MAX_TEXTURES, "MAX_TEXTURES"),
    ] {
        // The final value is invalid. Only the key should be needed to reject this input.
        let mut raw = String::from("{\"textures\":{");
        for i in 0..n {
            raw.push_str(&format!("\"{i}\":{tile},"));
        }
        raw.push_str(&format!("\"{key}\":null}}}}"));
        let err = serde_json::from_str::<Frame>(&raw).unwrap_err().to_string();
        assert!(err.contains(reason), "{err}");
    }
}

#[test]
fn verify_sampling_range_per_mesh_even_for_shared_keys() {
    use scrim_render::MAX_UV_MAGNITUDE;
    let mut f = Frame::default();
    let mut mesh = scrim_render::build_plane(scrim_core::glam::Vec2::ONE, 1);
    mesh.vertices[0].uv = [f32::MAX; 2];
    f.custom_meshes.insert("board".into(), mesh);
    let mut item = object(3);
    item.id = 4;
    item.mesh = Primitive::Custom("board".into());
    item.material.uv_scale = [2., -2.];
    f.textures.insert(3, solid());
    f.instances = vec![object(3), item];
    assert_render_error(f.validate());
    f.instances[1].material.base_color_texture = None;
    f.validate().unwrap();
    f.instances[1].material.base_color_texture = Some(3);
    f.custom_meshes.get_mut("board").unwrap().vertices[0].uv =
        [-MAX_UV_MAGNITUDE, MAX_UV_MAGNITUDE];
    f.validate().unwrap();
    f.instances[1].material.uv_offset[0] = f32::MAX;
    assert_render_error(f.ir_hash());
}
