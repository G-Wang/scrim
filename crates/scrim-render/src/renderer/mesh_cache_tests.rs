use super::*;
use crate::ir::{
    Camera, DirectionalLight, Environment, Frame, Instance, Material, Primitive, SkinInfluenceData,
    SkinPaletteData,
};
use crate::mesh::{SkinInfluence, build_cube};
use scrim_core::glam::{Mat4, Vec3};

fn cache_test_renderer(width: u32, height: u32) -> Renderer {
    let backend = if cfg!(target_os = "macos") {
        BackendPref::Auto
    } else {
        BackendPref::Software
    };
    Renderer::new(RenderConfig {
        width,
        height,
        shadow_size: 256,
        backend,
    })
    .expect("headless renderer init")
}

fn cache_base_frame() -> Frame {
    Frame {
        camera: Camera {
            eye: Vec3::new(0.0, 1.5, 7.0),
            target: Vec3::ZERO,
            up: Vec3::Y,
            fov_y_deg: 45.0,
            near: 0.1,
            far: 50.0,
        },
        environment: Environment {
            sky_top: [0.1, 0.2, 0.45],
            sky_horizon: [0.3, 0.45, 0.65],
            ground_color: [0.08, 0.08, 0.1],
            ambient_intensity: 0.4,
            fog_density: 0.0,
            ..Environment::default()
        },
        sun: DirectionalLight {
            direction: Vec3::new(-0.4, -0.8, -0.45).normalize(),
            color: [1.0, 0.96, 0.9],
            intensity: 2.5,
            casts_shadow: true,
            shadow_bounds: None,
        },
        ..Frame::default()
    }
}

fn make_inst_gpu(tag: f32) -> InstanceGpu {
    let mut g = InstanceGpu::zeroed();
    g.albedo = [tag, 0.5, 0.25, 1.0];
    g
}

#[test]
fn diff_instance_span_detects_exact_minimal_dirty_ranges() {
    let a = [make_inst_gpu(1.0), make_inst_gpu(2.0), make_inst_gpu(3.0)];
    assert_eq!(diff_instance_span(&[], &a), Some((0, 2)));
    assert_eq!(diff_instance_span(&a, &a), None);

    // Shrinking with matching prefix uploads 0 bytes.
    assert_eq!(diff_instance_span(&a, &a[..2]), None);

    // Growing by 1 with matching prefix uploads ONLY the new tail slot.
    let grown = [
        make_inst_gpu(1.0),
        make_inst_gpu(2.0),
        make_inst_gpu(3.0),
        make_inst_gpu(4.0),
    ];
    assert_eq!(diff_instance_span(&a, &grown), Some((3, 3)));

    // Single middle mutation uploads ONLY that slot.
    let mut mid = grown;
    mid[2] = make_inst_gpu(9.0);
    assert_eq!(diff_instance_span(&grown, &mid), Some((2, 2)));

    // Separated mutations cover inclusive [first, last].
    let mut two = grown;
    two[1] = make_inst_gpu(7.0);
    two[3] = make_inst_gpu(8.0);
    assert_eq!(diff_instance_span(&grown, &two), Some((1, 3)));

    // Raw-byte comparison catches signed zero differences cleanly.
    let mut neg_zero = [make_inst_gpu(0.0)];
    neg_zero[0].albedo[0] = -0.0;
    assert_eq!(
        diff_instance_span(&[make_inst_gpu(0.0)], &neg_zero),
        Some((0, 0))
    );
}

#[test]
fn custom_mesh_cache_hits_invalidates_upgrades_evicts_lru_and_preserves_on_error() {
    let mut renderer = cache_test_renderer(64, 64);
    let cube_a = build_cube(Vec3::splat(0.9));
    let cube_base_bytes = (cube_a.vertices.len() * size_of::<Vertex>()
        + cube_a.indices.len() * size_of::<u32>()) as u64;

    // 1. Cold miss on first render.
    let mut f1 = cache_base_frame();
    f1.custom_meshes.insert("hero".into(), cube_a.clone());
    f1.instances.push(Instance::new(
        1,
        "hero",
        Primitive::Custom("hero".into()),
        Vec3::ZERO,
        Material::matte(0.8, 0.25, 0.2, 0.6),
    ));
    let img1 = renderer.render(&f1).expect("frame 1");
    let st1 = renderer.last_render_stats().unwrap().clone();
    assert_eq!(st1.mesh_uploads, 1);
    assert_eq!(st1.custom_mesh_cache_hits, 0);
    assert_eq!(st1.custom_mesh_cache_misses, 1);
    assert_eq!(st1.custom_mesh_cache_bytes, cube_base_bytes);
    assert_eq!(renderer.cached_custom_mesh_count(), 1);
    assert_eq!(renderer.cached_custom_mesh_bytes(), cube_base_bytes);

    // 2. Identical frame hits cache (0 mesh uploads, 0 instance uploads) with byte-exact parity.
    let img2 = renderer.render(&f1).expect("frame 2 hit");
    let st2 = renderer.last_render_stats().unwrap().clone();
    assert_eq!(img1.rgba(), img2.rgba());
    assert_eq!(st2.mesh_uploads, 0);
    assert_eq!(st2.custom_mesh_cache_hits, 1);
    assert_eq!(st2.custom_mesh_cache_misses, 0);
    assert_eq!(st2.instance_uploads, 0);
    assert_eq!(st2.instance_uploaded_bytes, 0);

    // 3. Same key with mutated geometry invalidates cache and renders new geometry accurately.
    let mut f3 = f1.clone();
    f3.custom_meshes
        .insert("hero".into(), build_cube(Vec3::new(1.8, 0.4, 0.9)));
    let img3 = renderer.render(&f3).expect("frame 3 mutated");
    let st3 = renderer.last_render_stats().unwrap().clone();
    assert_eq!(st3.mesh_uploads, 1);
    assert_eq!(st3.custom_mesh_cache_hits, 0);
    assert_eq!(st3.custom_mesh_cache_misses, 1);
    assert_ne!(img3.rgba(), img1.rgba());
    let baseline3 = cache_test_renderer(64, 64).render(&f3).unwrap();
    assert_eq!(img3.rgba(), baseline3.rgba());

    // 4. Unskinned -> Skinned upgrade uploads ONLY skin_vb and grows resident bytes.
    let inf1 =
        SkinInfluenceData::new(vec![SkinInfluence::rigid(0); cube_a.vertices.len()]).unwrap();
    let skin_bytes = inf1.byte_size() as u64;
    let pal1 = SkinPaletteData::new(vec![
        Mat4::from_translation(Vec3::new(0.8, 0.0, 0.0)).to_cols_array(),
        Mat4::from_translation(Vec3::new(-0.8, 0.0, 0.0)).to_cols_array(),
    ])
    .unwrap();
    let mut f4 = f3.clone();
    f4.skin_influences.insert("hero".into(), inf1.clone());
    f4.skin_palettes.insert(1, pal1);
    f4.instances[0] = f4.instances[0].clone().with_skin_palette(1);
    let img4 = renderer.render(&f4).expect("frame 4 skin upgrade");
    let st4 = renderer.last_render_stats().unwrap().clone();
    assert_eq!(st4.mesh_uploads, 1);
    assert_eq!(st4.custom_mesh_cache_hits, 0);
    assert_eq!(st4.custom_mesh_cache_misses, 1);
    assert_eq!(st4.custom_mesh_cache_bytes, cube_base_bytes + skin_bytes);
    assert_eq!(
        img4.rgba(),
        cache_test_renderer(64, 64).render(&f4).unwrap().rgba()
    );

    // 5. Changing only skin_palette matrices (same mesh + same skin_influences) is a FULL CACHE HIT.
    let mut f5 = f4.clone();
    let pal2 = SkinPaletteData::new(vec![
        Mat4::from_translation(Vec3::new(-1.0, 0.4, 0.0)).to_cols_array(),
        Mat4::IDENTITY.to_cols_array(),
    ])
    .unwrap();
    f5.skin_palettes.insert(1, pal2);
    let img5 = renderer.render(&f5).expect("frame 5 new pose hit");
    let st5 = renderer.last_render_stats().unwrap().clone();
    assert_eq!(st5.mesh_uploads, 0);
    assert_eq!(st5.custom_mesh_cache_hits, 1);
    assert_eq!(st5.custom_mesh_cache_misses, 0);
    assert_eq!(st5.skin_uploads, 1);
    assert_ne!(img5.rgba(), img4.rgba());
    assert_eq!(
        img5.rgba(),
        cache_test_renderer(64, 64).render(&f5).unwrap().rgba()
    );

    // 6. Changing skin_influences triggers skin-only re-upload and reflects new joint binding.
    let inf2 =
        SkinInfluenceData::new(vec![SkinInfluence::rigid(1); cube_a.vertices.len()]).unwrap();
    let mut f6 = f5.clone();
    f6.skin_influences.insert("hero".into(), inf2);
    let img6 = renderer.render(&f6).expect("frame 6 new influences");
    let st6 = renderer.last_render_stats().unwrap().clone();
    assert_eq!(st6.mesh_uploads, 1);
    assert_eq!(st6.custom_mesh_cache_misses, 1);
    assert_ne!(img6.rgba(), img5.rgba());
    assert_eq!(
        img6.rgba(),
        cache_test_renderer(64, 64).render(&f6).unwrap().rgba()
    );

    // 7. Drawing previously skinned mesh unskinned is a HIT, and returning to skinned is ALSO a HIT.
    let mut f7 = f6.clone();
    f7.instances[0].skin_palette = None;
    let img7 = renderer.render(&f7).expect("frame 7 unskinned hit");
    assert_eq!(renderer.last_render_stats().unwrap().mesh_uploads, 0);
    assert_eq!(
        renderer.last_render_stats().unwrap().custom_mesh_cache_hits,
        1
    );
    assert_eq!(
        img7.rgba(),
        cache_test_renderer(64, 64).render(&f7).unwrap().rgba()
    );

    let img8 = renderer.render(&f6).expect("frame 8 back to skinned hit");
    assert_eq!(renderer.last_render_stats().unwrap().mesh_uploads, 0);
    assert_eq!(
        renderer.last_render_stats().unwrap().custom_mesh_cache_hits,
        1
    );
    assert_eq!(img8.rgba(), img6.rgba());

    // 8. Deterministic LRU eviction under tight byte/entry cap + atomic error rollback.
    let mut lru_renderer = cache_test_renderer(32, 32);
    lru_renderer
        .custom_mesh_cache
        .set_limits(cube_base_bytes * 2, 2);

    let make_single = |name: &str, x: f32| {
        let mut f = cache_base_frame();
        f.custom_meshes.insert(name.into(), cube_a.clone());
        f.instances.push(Instance::new(
            1,
            name,
            Primitive::Custom(name.into()),
            Vec3::new(x, 0.0, 0.0),
            Material::matte(0.6, 0.6, 0.6, 0.7),
        ));
        f
    };

    lru_renderer.render(&make_single("a", -1.0)).unwrap();
    lru_renderer.render(&make_single("b", 1.0)).unwrap();
    assert_eq!(lru_renderer.cached_custom_mesh_count(), 2);
    // Touch "a" so "b" becomes LRU victim.
    lru_renderer.render(&make_single("a", -1.0)).unwrap();
    assert_eq!(
        lru_renderer
            .last_render_stats()
            .unwrap()
            .custom_mesh_cache_hits,
        1
    );
    // Drawing "c" must evict "b", keeping {"a", "c"}.
    lru_renderer.render(&make_single("c", 0.0)).unwrap();
    assert_eq!(lru_renderer.cached_custom_mesh_count(), 2);
    assert_eq!(lru_renderer.cached_custom_mesh_bytes(), cube_base_bytes * 2);
    assert!(lru_renderer.custom_mesh_cache.get("a").is_some());
    assert!(lru_renderer.custom_mesh_cache.get("c").is_some());
    assert!(lru_renderer.custom_mesh_cache.get("b").is_none());

    // Rejected frame exceeding budget preserves resident cache and last_render_stats atomically.
    let before_stats = lru_renderer.last_render_stats().unwrap().clone();
    let mut oversized = cache_base_frame();
    for (idx, name) in ["x", "y", "z"].iter().enumerate() {
        oversized
            .custom_meshes
            .insert((*name).into(), cube_a.clone());
        oversized.instances.push(Instance::new(
            idx as u64 + 1,
            *name,
            Primitive::Custom((*name).into()),
            Vec3::new(idx as f32, 0.0, 0.0),
            Material::default(),
        ));
    }
    let err = lru_renderer.render(&oversized).unwrap_err();
    assert_eq!(err.code, "E-RENDER");
    assert_eq!(lru_renderer.cached_custom_mesh_count(), 2);
    assert!(lru_renderer.custom_mesh_cache.get("a").is_some());
    assert!(lru_renderer.custom_mesh_cache.get("c").is_some());
    assert_eq!(lru_renderer.last_render_stats().unwrap(), &before_stats);

    // 9. Skin-strip fallback under pressure: cached skinned "hero" drawn unskinned alongside
    //    new "prop" when max_bytes == 2 * cube_base_bytes strips unused skin_vb cleanly.
    let mut strip_renderer = cache_test_renderer(32, 32);
    strip_renderer
        .custom_mesh_cache
        .set_limits(cube_base_bytes * 2, 4);
    let mut f_sk = cache_base_frame();
    f_sk.custom_meshes.insert("hero".into(), cube_a.clone());
    f_sk.skin_influences.insert("hero".into(), inf1);
    f_sk.skin_palettes.insert(
        1,
        SkinPaletteData::new(vec![Mat4::IDENTITY.to_cols_array()]).unwrap(),
    );
    f_sk.instances.push(
        Instance::new(
            1,
            "hero",
            Primitive::Custom("hero".into()),
            Vec3::ZERO,
            Material::default(),
        )
        .with_skin_palette(1),
    );
    strip_renderer.render(&f_sk).unwrap();
    assert_eq!(
        strip_renderer.cached_custom_mesh_bytes(),
        cube_base_bytes + skin_bytes
    );

    let mut f_both_unskinned = cache_base_frame();
    f_both_unskinned
        .custom_meshes
        .insert("hero".into(), cube_a.clone());
    f_both_unskinned.custom_meshes.insert("prop".into(), cube_a);
    f_both_unskinned.instances.push(Instance::new(
        1,
        "hero",
        Primitive::Custom("hero".into()),
        Vec3::new(-1.0, 0.0, 0.0),
        Material::default(),
    ));
    f_both_unskinned.instances.push(Instance::new(
        2,
        "prop",
        Primitive::Custom("prop".into()),
        Vec3::new(1.0, 0.0, 0.0),
        Material::default(),
    ));
    strip_renderer.render(&f_both_unskinned).unwrap();
    let st_strip = strip_renderer.last_render_stats().unwrap();
    assert_eq!(st_strip.custom_mesh_cache_hits, 1);
    assert_eq!(st_strip.custom_mesh_cache_misses, 1);
    assert_eq!(strip_renderer.cached_custom_mesh_count(), 2);
    assert_eq!(
        strip_renderer.cached_custom_mesh_bytes(),
        cube_base_bytes * 2
    );
}

#[test]
fn persistent_instance_buffer_grows_and_uploads_only_dirty_span() {
    let mut renderer = cache_test_renderer(64, 64);
    assert_eq!(renderer.inst_buf_cap, 1);

    let stride = size_of::<InstanceGpu>();
    let mut frame = cache_base_frame();
    for i in 0..6u64 {
        frame.instances.push(Instance::new(
            i + 1,
            format!("box_{i}"),
            Primitive::cube(0.35, 0.35, 0.35),
            Vec3::new((i as f32 - 2.5) * 0.9, 0.0, 0.0),
            Material::matte(0.2 + 0.12 * i as f32, 0.5, 0.7, 0.6),
        ));
    }

    // 1. Initial 6 instances grow buffer 1 -> 8 and upload all 6 slots.
    let img0 = renderer.render(&frame).expect("initial 6");
    let st0 = renderer.last_render_stats().unwrap().clone();
    assert_eq!(renderer.inst_buf_cap, 8);
    assert_eq!(st0.instance_uploads, 1);
    assert_eq!(st0.instance_uploaded_bytes, 6 * stride);

    // 2. Identical frame performs ZERO instance buffer writes and matches byte-for-byte.
    let img1 = renderer.render(&frame).expect("steady 6");
    let st1 = renderer.last_render_stats().unwrap().clone();
    assert_eq!(renderer.inst_buf_cap, 8);
    assert_eq!(st1.instance_uploads, 0);
    assert_eq!(st1.instance_uploaded_bytes, 0);
    assert_eq!(img1.rgba(), img0.rgba());

    // 3. Moving ONLY slot 3 uploads exactly 1 InstanceGpu (272 bytes).
    frame.instances[3].position.y = 1.1;
    let img2 = renderer.render(&frame).expect("dirty slot 3");
    let st2 = renderer.last_render_stats().unwrap().clone();
    assert_eq!(renderer.inst_buf_cap, 8);
    assert_eq!(st2.instance_uploads, 1);
    assert_eq!(st2.instance_uploaded_bytes, stride);
    assert_ne!(img2.rgba(), img0.rgba());
    assert_eq!(
        img2.rgba(),
        cache_test_renderer(64, 64).render(&frame).unwrap().rgba()
    );

    // 4. Appending 1 instance (slot 6, still within cap 8) uploads ONLY slot 6 (272 bytes).
    frame.instances.push(Instance::new(
        7,
        "box_6",
        Primitive::cube(0.35, 0.35, 0.35),
        Vec3::new(0.0, -1.2, 0.0),
        Material::matte(0.9, 0.8, 0.2, 0.5),
    ));
    let img3 = renderer.render(&frame).expect("append slot 6");
    let st3 = renderer.last_render_stats().unwrap().clone();
    assert_eq!(renderer.inst_buf_cap, 8);
    assert_eq!(st3.instance_uploads, 1);
    assert_eq!(st3.instance_uploaded_bytes, stride);
    assert_eq!(
        img3.rgba(),
        cache_test_renderer(64, 64).render(&frame).unwrap().rgba()
    );

    // 5. Removing tail slot 6 leaves prefix 0..6 unchanged -> 0 bytes uploaded!
    frame.instances.pop();
    let img4 = renderer.render(&frame).expect("pop tail slot");
    let st4 = renderer.last_render_stats().unwrap().clone();
    assert_eq!(renderer.inst_buf_cap, 8);
    assert_eq!(st4.instance_uploads, 0);
    assert_eq!(st4.instance_uploaded_bytes, 0);
    assert_eq!(img4.rgba(), img2.rgba());

    // 6. Growing past cap 8 (10 instances -> cap 16) reallocates once and uploads all 10 slots.
    for i in 6..10u64 {
        frame.instances.push(Instance::new(
            i + 1,
            format!("box_{i}"),
            Primitive::cube(0.3, 0.3, 0.3),
            Vec3::new((i as f32 - 7.5) * 0.9, -1.1, 0.0),
            Material::matte(0.3, 0.8, 0.4, 0.6),
        ));
    }
    let img5 = renderer.render(&frame).expect("grow to 10");
    let st5 = renderer.last_render_stats().unwrap().clone();
    assert_eq!(renderer.inst_buf_cap, 16);
    assert_eq!(st5.instance_uploads, 1);
    assert_eq!(st5.instance_uploaded_bytes, 10 * stride);
    assert_eq!(
        img5.rgba(),
        cache_test_renderer(64, 64).render(&frame).unwrap().rgba()
    );

    // 7. Error atomicity: a rejected draw never grows inst_buf_cap or mutates inst_shadow.
    let mut bad = frame.clone();
    bad.camera.fov_y_deg = 0.0;
    assert_eq!(renderer.render(&bad).unwrap_err().code, "E-RENDER");
    assert_eq!(renderer.inst_buf_cap, 16);
    // Next valid unchanged render still uploads 0 bytes.
    let img6 = renderer.render(&frame).expect("post-error steady");
    let st6 = renderer.last_render_stats().unwrap().clone();
    assert_eq!(st6.instance_uploads, 0);
    assert_eq!(st6.instance_uploaded_bytes, 0);
    assert_eq!(img6.rgba(), img5.rgba());

    // 8. Empty (0 instances) writes 1 zeroed dummy slot at index 0, then restoring the exact
    //    previous 10-instance frame uploads ONLY slot 0 (272 bytes) because slots 1..10 stayed warm!
    let empty = cache_base_frame();
    renderer.render(&empty).expect("empty scene");
    let st_empty = renderer.last_render_stats().unwrap().clone();
    assert_eq!(st_empty.instance_count, 0);
    assert_eq!(st_empty.instance_uploads, 1);
    assert_eq!(st_empty.instance_uploaded_bytes, stride);
    // Second consecutive empty frame uploads 0 bytes.
    renderer.render(&empty).expect("second empty scene");
    let st_empty2 = renderer.last_render_stats().unwrap().clone();
    assert_eq!(st_empty2.instance_uploads, 0);
    assert_eq!(st_empty2.instance_uploaded_bytes, 0);
    // Restoring the 10-instance frame only overwrites slot 0 (272 bytes) with byte-exact parity!
    let img7 = renderer.render(&frame).expect("restore after empty");
    let st7 = renderer.last_render_stats().unwrap().clone();
    assert_eq!(st7.instance_uploads, 1);
    assert_eq!(st7.instance_uploaded_bytes, stride);
    assert_eq!(img7.rgba(), img5.rgba());
}

#[test]
fn custom_mesh_cache_handles_shared_instances_mixed_skinning_and_upgrade_rollback() {
    let mut renderer = cache_test_renderer(48, 48);
    let cube = build_cube(Vec3::splat(0.7));
    let cube_base_bytes =
        (cube.vertices.len() * size_of::<Vertex>() + cube.indices.len() * size_of::<u32>()) as u64;
    let inf = SkinInfluenceData::new(vec![SkinInfluence::rigid(0); cube.vertices.len()]).unwrap();
    let skin_bytes = inf.byte_size() as u64;
    let pal = SkinPaletteData::new(vec![
        Mat4::from_translation(Vec3::new(0.4, 0.0, 0.0)).to_cols_array(),
    ])
    .unwrap();

    // 1. Two instances sharing the same custom mesh count as 1 distinct miss, then 1 distinct hit.
    let mut shared = cache_base_frame();
    shared.custom_meshes.insert("shared".into(), cube.clone());
    shared.instances.push(Instance::new(
        1,
        "a",
        Primitive::Custom("shared".into()),
        Vec3::new(-0.8, 0.0, 0.0),
        Material::matte(0.8, 0.3, 0.3, 0.6),
    ));
    shared.instances.push(Instance::new(
        2,
        "b",
        Primitive::Custom("shared".into()),
        Vec3::new(0.8, 0.0, 0.0),
        Material::matte(0.3, 0.3, 0.8, 0.6),
    ));
    renderer.render(&shared).unwrap();
    let st0 = renderer.last_render_stats().unwrap().clone();
    assert_eq!(st0.custom_mesh_cache_misses, 1);
    assert_eq!(st0.custom_mesh_cache_hits, 0);
    assert_eq!(st0.mesh_uploads, 1);
    renderer.render(&shared).unwrap();
    let st1 = renderer.last_render_stats().unwrap().clone();
    assert_eq!(st1.custom_mesh_cache_misses, 0);
    assert_eq!(st1.custom_mesh_cache_hits, 1);
    assert_eq!(st1.mesh_uploads, 0);

    // 2. Skin-only upgrade on "shared" followed by a failing second mesh leaves "shared" unskinned.
    let mut partial_fail = shared.clone();
    partial_fail
        .skin_influences
        .insert("shared".into(), inf.clone());
    partial_fail.skin_palettes.insert(1, pal.clone());
    partial_fail.instances[0] = partial_fail.instances[0].clone().with_skin_palette(1);
    partial_fail.instances.push(Instance::new(
        3,
        "missing",
        Primitive::Custom("does_not_exist".into()),
        Vec3::ZERO,
        Material::default(),
    ));
    assert_eq!(renderer.render(&partial_fail).unwrap_err().code, "E-RENDER");
    assert_eq!(renderer.cached_custom_mesh_bytes(), cube_base_bytes);
    assert!(
        renderer
            .custom_mesh_cache
            .get("shared")
            .unwrap()
            .skin_vb
            .is_none()
    );

    // 3. Mixed skinned + unskinned instances of the same custom mesh under tight byte cap
    //    (exact `cube_base_bytes + skin_bytes`) MUST NOT strip `skin_vb`!
    renderer
        .custom_mesh_cache
        .set_limits(cube_base_bytes + skin_bytes, 2);
    let mut mixed = shared;
    mixed.skin_influences.insert("shared".into(), inf);
    mixed.skin_palettes.insert(1, pal);
    mixed.instances[0] = mixed.instances[0].clone().with_skin_palette(1);
    let img_mixed = renderer.render(&mixed).unwrap();
    assert_eq!(
        renderer.cached_custom_mesh_bytes(),
        cube_base_bytes + skin_bytes
    );
    assert!(
        renderer
            .custom_mesh_cache
            .get("shared")
            .unwrap()
            .skin_vb
            .is_some()
    );
    assert_eq!(
        img_mixed.rgba(),
        cache_test_renderer(48, 48).render(&mixed).unwrap().rgba()
    );
}
