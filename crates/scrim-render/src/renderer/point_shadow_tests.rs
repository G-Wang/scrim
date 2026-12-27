use super::point_shadow::{
    DEFAULT_POINT_SHADOW_FACE_SIZE, MIN_POINT_SHADOW_FACE_SIZE, POINT_SHADOW_ATLAS_COLS,
    POINT_SHADOW_ATLAS_ROWS, choose_face_size, point_face_view_proj, point_shadow_near, tile_rect,
};
use super::*;
use crate::ir::{
    Camera, DirectionalLight, Environment, Frame, Instance, MAX_SHADOWED_POINT_LIGHTS, Material,
    PointLight, Primitive, SkinInfluenceData, SkinPaletteData, TextureData,
};
use crate::mesh::{SkinInfluence, build_cube};
use crate::multiview::{
    InstanceSelection, MultiviewCapture, MultiviewConfig, ViewCamera, ViewSpec,
};
use scrim_core::glam::{Mat4, Vec3, Vec4};

fn point_shadow_renderer(width: u32, height: u32) -> Renderer {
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

fn dark_room_frame() -> Frame {
    Frame {
        camera: Camera {
            eye: Vec3::new(0.0, 5.5, 6.5),
            target: Vec3::new(0.0, 0.0, 0.0),
            up: Vec3::Y,
            fov_y_deg: 45.0,
            near: 0.2,
            far: 40.0,
        },
        environment: Environment {
            sky_top: [0.0, 0.0, 0.0],
            sky_horizon: [0.0, 0.0, 0.0],
            ground_color: [0.0, 0.0, 0.0],
            ambient_intensity: 0.0,
            fog_density: 0.0,
            ..Environment::default()
        },
        sun: DirectionalLight {
            direction: Vec3::new(0.0, -1.0, 0.0),
            color: [1.0, 1.0, 1.0],
            intensity: 0.0,
            casts_shadow: false,
            shadow_bounds: None,
        },
        ..Frame::default()
    }
}

fn pixel_luma(img: &RenderedImage, x: u32, y: u32) -> f32 {
    let [r, g, b, _] = img.pixel(x, y).expect("pixel in bounds");
    (0.2126 * f32::from(r) + 0.7152 * f32::from(g) + 0.0722 * f32::from(b)) / 255.0
}

fn avg_luma_rect(img: &RenderedImage, x0: u32, y0: u32, x1: u32, y1: u32) -> f32 {
    let mut sum = 0.0;
    let mut count = 0u32;
    for y in y0..y1 {
        for x in x0..x1 {
            sum += pixel_luma(img, x, y);
            count += 1;
        }
    }
    sum / (count.max(1) as f32)
}

#[test]
fn point_shadow_face_matrices_atlas_layout_and_ir_hash_contract() {
    // 1. All 6 cube-face matrices project their cardinal center to NDC (0, 0, z in (0, 1))
    //    and preserve right-handed orientation (det > 0) even at large world offsets.
    let cardinals = [
        Vec3::X,
        Vec3::NEG_X,
        Vec3::Y,
        Vec3::NEG_Y,
        Vec3::Z,
        Vec3::NEG_Z,
    ];
    for eye in [Vec3::new(1.5, 2.5, -3.0), Vec3::new(1e5, -2e5, 3e5)] {
        let range = 12.0;
        let near = point_shadow_near(range);
        assert!(near > 0.0 && near < range);
        for (face, &dir) in cardinals.iter().enumerate() {
            let vp = point_face_view_proj(eye, range, face).expect("finite face_vp");
            let test_pt = eye + dir * (range * 0.5);
            let clip = vp * Vec4::new(test_pt.x, test_pt.y, test_pt.z, 1.0);
            assert!(clip.w > 0.0, "face {face} clip.w must be positive");
            let ndc = clip.truncate() / clip.w;
            assert!(ndc.x.abs() < 1e-4, "face {face} center ndc.x={}", ndc.x);
            assert!(ndc.y.abs() < 1e-4, "face {face} center ndc.y={}", ndc.y);
            assert!(
                ndc.z > 0.0 && ndc.z < 1.0,
                "face {face} ndc.z={} must lie in (0, 1)",
                ndc.z
            );
        }
    }

    // Tiny range still produces finite matrices with near < range.
    for face in 0..6 {
        assert!(point_face_view_proj(Vec3::ZERO, 0.02, face).is_ok());
    }

    // 2. Atlas sizing stays within downlevel 2048 cap and scales down on constrained adapters.
    assert_eq!(
        choose_face_size(2048).unwrap(),
        DEFAULT_POINT_SHADOW_FACE_SIZE
    );
    assert_eq!(choose_face_size(1536).unwrap(), 256);
    assert_eq!(choose_face_size(1024).unwrap(), 128);
    assert_eq!(choose_face_size(512).unwrap(), 64);
    assert_eq!(
        choose_face_size(MIN_POINT_SHADOW_FACE_SIZE * POINT_SHADOW_ATLAS_COLS).unwrap(),
        MIN_POINT_SHADOW_FACE_SIZE
    );
    assert_eq!(
        choose_face_size(MIN_POINT_SHADOW_FACE_SIZE * POINT_SHADOW_ATLAS_COLS - 1)
            .unwrap_err()
            .code,
        "E-RENDER"
    );

    // Every (slot, face) rect is unique and fits inside the 6x4 atlas.
    let face_size = 256u32;
    let atlas_w = face_size * POINT_SHADOW_ATLAS_COLS;
    let atlas_h = face_size * POINT_SHADOW_ATLAS_ROWS;
    let mut rects = BTreeSet::new();
    for slot in 0..MAX_SHADOWED_POINT_LIGHTS {
        for face in 0..6 {
            let (x, y, w, h) = tile_rect(slot, face, face_size);
            assert_eq!((w, h), (face_size, face_size));
            assert!(x + w <= atlas_w && y + h <= atlas_h);
            assert!(rects.insert((x, y)), "duplicate atlas tile ({x}, {y})");
        }
    }
    assert_eq!(rects.len(), MAX_SHADOWED_POINT_LIGHTS * 6);

    // 3. IR serde backward-compatibility, gated ir_hash, and MAX_SHADOWED_POINT_LIGHTS validation.
    let legacy_pl: PointLight = serde_json::from_str(
        r#"{"position":[1.0,2.0,3.0],"color":[1.0,0.8,0.6],"intensity":4.0,"range":8.0}"#,
    )
    .unwrap();
    assert!(!legacy_pl.casts_shadow);
    let ser = serde_json::to_string(&legacy_pl).unwrap();
    assert!(
        !ser.contains("casts_shadow"),
        "default false casts_shadow should be omitted from JSON: {ser}"
    );

    let mut f0 = dark_room_frame();
    f0.point_lights.push(legacy_pl.clone());
    f0.point_lights.push(PointLight {
        position: Vec3::new(-2.0, 2.0, 0.0),
        color: [0.5, 0.7, 1.0],
        intensity: 3.0,
        range: 8.0,
        casts_shadow: false,
    });
    let h_off = f0.ir_hash().unwrap();

    let mut f_s0 = f0.clone();
    f_s0.point_lights[0] = f_s0.point_lights[0].clone().with_casts_shadow(true);
    let h_s0 = f_s0.ir_hash().unwrap();
    assert_ne!(h_off, h_s0);

    let mut f_s1 = f0.clone();
    f_s1.point_lights[1] = f_s1.point_lights[1].clone().with_casts_shadow(true);
    let h_s1 = f_s1.ir_hash().unwrap();
    assert_ne!(h_s0, h_s1);
    assert_ne!(h_off, h_s1);

    // Exceeding MAX_SHADOWED_POINT_LIGHTS (5 shadowed lights) is rejected with E-RENDER.
    let mut too_many = dark_room_frame();
    for i in 0..=MAX_SHADOWED_POINT_LIGHTS {
        too_many.point_lights.push(PointLight {
            position: Vec3::new(i as f32, 2.0, 0.0),
            color: [1.0, 1.0, 1.0],
            intensity: 3.0,
            range: 8.0,
            casts_shadow: true,
        });
    }
    let err = too_many.validate().unwrap_err();
    assert_eq!(err.code, "E-RENDER");
    assert!(err.message.contains("shadowed point lights"), "{err}");
}

#[test]
fn point_light_shadows_darken_occluded_floor_and_match_across_render_host_and_multiview() {
    let mut renderer = point_shadow_renderer(96, 96);

    let mut scene = dark_room_frame();
    // Large white matte floor at y = 0.
    scene.instances.push(Instance::new(
        1,
        "floor",
        Primitive::plane(6.0, 6.0),
        Vec3::ZERO,
        Material::matte(0.9, 0.9, 0.9, 0.85),
    ));
    // Opaque blocker hovering to the left (-X) between the lamp and the left floor patch.
    scene.instances.push(Instance::new(
        2,
        "blocker",
        Primitive::cube(0.8, 0.25, 0.8),
        Vec3::new(-1.4, 1.2, 0.0),
        Material::matte(0.3, 0.3, 0.35, 0.8),
    ));
    // Bright lamp at (0, 2.8, 0): casts shadow from blocker onto floor around x = -2.2.. -2.8,
    // while the right side (+X) remains fully lit!
    scene.point_lights.push(PointLight {
        position: Vec3::new(0.0, 2.8, 0.0),
        color: [1.0, 0.95, 0.85],
        intensity: 14.0,
        range: 14.0,
        casts_shadow: false,
    });

    // 1. Unshadowed baseline: lazy atlas must stay unallocated (zero cost).
    let unshadowed = renderer.render(&scene).unwrap();
    assert!(renderer.point_shadow_atlas.is_none());
    let st_off = renderer.last_render_stats().unwrap().clone();
    assert_eq!(st_off.point_shadow_passes, 0);
    let tel_off = renderer.frame_rendering_telemetry(&scene);
    assert_eq!(tel_off.point_shadow_lights, 0);
    assert_eq!(tel_off.point_shadow_face_size, 0);

    // 2. Enable point-light shadow: atlas allocates lazily, occluded left floor gets clearly
    //    darker while unblocked right floor stays bright!
    let mut shadowed_scene = scene.clone();
    shadowed_scene.point_lights[0].casts_shadow = true;
    let shadowed = renderer.render(&shadowed_scene).unwrap();
    assert!(renderer.point_shadow_atlas.is_some());
    let st_on = renderer.last_render_stats().unwrap().clone();
    assert_eq!(st_on.point_shadow_passes, 6);
    let tel_on = renderer.frame_rendering_telemetry(&shadowed_scene);
    assert_eq!(tel_on.point_shadow_lights, 1);
    assert_eq!(
        tel_on.point_shadow_face_size,
        DEFAULT_POINT_SHADOW_FACE_SIZE
    );

    // Left-bottom floor region under blocker shadow vs right-bottom lit floor region.
    let left_unshadowed = avg_luma_rect(&unshadowed, 8, 52, 32, 76);
    let left_shadowed = avg_luma_rect(&shadowed, 8, 52, 32, 76);
    let right_unshadowed = avg_luma_rect(&unshadowed, 64, 52, 88, 76);
    let right_shadowed = avg_luma_rect(&shadowed, 64, 52, 88, 76);
    assert!(
        left_shadowed + 0.08 < left_unshadowed,
        "shadowed left floor ({left_shadowed:.3}) must be clearly darker than unshadowed ({left_unshadowed:.3})"
    );
    assert!(
        (right_shadowed - right_unshadowed).abs() < 0.03,
        "unblocked right floor must stay bright (shadowed={right_shadowed:.3} vs unshadowed={right_unshadowed:.3})"
    );

    // 3. Disabling casts_shadow immediately returns to exact unshadowed pixels with 0 point shadow passes.
    let back_off = renderer.render(&scene).unwrap();
    assert_eq!(renderer.last_render_stats().unwrap().point_shadow_passes, 0);
    assert_eq!(back_off.rgba(), unshadowed.rgba());

    // 4. Host render_to_view parity (exact pixel match with render()).
    let (target_tex, target_view) = post_fx_tests::make_target(
        &renderer.device,
        renderer.target_format,
        renderer.cfg.width,
        renderer.cfg.height,
    );
    renderer
        .render_to_view(
            &shadowed_scene,
            &target_view,
            renderer.cfg.width,
            renderer.cfg.height,
        )
        .unwrap();
    let host_img = renderer
        .readback(
            renderer.device.create_command_encoder(&Default::default()),
            &target_tex,
        )
        .unwrap();
    assert_eq!(host_img.rgba(), shadowed.rgba());

    // 5. MultiviewCapture shares view 0's point-shadow atlas across two cameras with exact parity.
    let side_cam = Camera {
        eye: Vec3::new(0.0, 5.5, -6.5),
        target: Vec3::ZERO,
        up: Vec3::Y,
        fov_y_deg: 45.0,
        near: 0.2,
        far: 40.0,
    };
    let mut mv = MultiviewCapture::new(MultiviewConfig {
        selection: InstanceSelection::Ids(vec![1, 2]),
        isolate: false,
        views: vec![
            ViewSpec {
                name: "front".into(),
                camera: ViewCamera::Absolute(shadowed_scene.camera.clone()),
            },
            ViewSpec {
                name: "back".into(),
                camera: ViewCamera::Absolute(side_cam.clone()),
            },
        ],
        width: 96,
        height: 96,
        max_ticks: 1,
        cols: 2,
        pad: 0,
    })
    .unwrap();
    mv.capture_frame(&mut renderer, &shadowed_scene).unwrap();
    assert_eq!(
        renderer.last_render_stats().unwrap().point_shadow_passes,
        6,
        "multiview must render point-shadow atlas only once on view 0"
    );
    let mv_out = mv.finish().unwrap();
    let mut back_ref_scene = shadowed_scene.clone();
    back_ref_scene.camera = side_cam;
    let back_ref = renderer.render(&back_ref_scene).unwrap();
    assert_eq!(mv_out.images[0].rgba(), shadowed.rgba());
    assert_eq!(mv_out.images[1].rgba(), back_ref.rgba());

    // 6. Removing all shadow casters while keeping casts_shadow=true clears stale atlas depth!
    let mut no_casters = shadowed_scene.clone();
    no_casters.instances.truncate(1); // floor only
    no_casters.instances[0].cast_shadow = false;
    let cleared = renderer.render(&no_casters).unwrap();
    assert_eq!(renderer.last_render_stats().unwrap().point_shadow_passes, 1);
    let mut no_casters_unshadowed = no_casters.clone();
    no_casters_unshadowed.point_lights[0].casts_shadow = false;
    let no_casters_ref = renderer.render(&no_casters_unshadowed).unwrap();
    assert_eq!(cleared.rgba(), no_casters_ref.rgba());
}

#[test]
fn point_light_shadows_support_alpha_cutout_skinned_offcamera_casters_and_four_lights() {
    let mut renderer = point_shadow_renderer(80, 80);

    // 1. Alpha-cutout caster: transparent cutout (alpha=0) matches removing caster; opaque cutout casts shadow.
    let mut cutout_scene = dark_room_frame();
    cutout_scene.instances.push(Instance::new(
        1,
        "floor",
        Primitive::plane(6.0, 6.0),
        Vec3::ZERO,
        Material::matte(0.9, 0.9, 0.9, 0.85),
    ));
    cutout_scene.point_lights.push(PointLight {
        position: Vec3::new(0.0, 3.0, 0.0),
        color: [1.0, 1.0, 1.0],
        intensity: 14.0,
        range: 14.0,
        casts_shadow: true,
    });
    let floor_only = renderer.render(&cutout_scene).unwrap();

    cutout_scene.textures.insert(
        1,
        TextureData::from_rgba_srgb(1, 1, vec![255, 255, 255, 0]).unwrap(),
    );
    cutout_scene.textures.insert(
        2,
        TextureData::from_rgba_srgb(1, 1, vec![255, 255, 255, 255]).unwrap(),
    );
    let clear_mat = Material {
        base_color_texture: Some(1),
        alpha_cutoff: Some(0.5),
        ..Material::default()
    };
    let opaque_cutout_mat = Material {
        base_color_texture: Some(2),
        ..clear_mat
    };

    // Place cutout blocker strictly ABOVE camera frustum (y = 2.2 is near lamp, small enough
    // or directly between lamp and floor; check floor pixel luma below it!).
    let mut clear_frame = cutout_scene.clone();
    clear_frame.instances.push(Instance::new(
        2,
        "cutout_clear",
        Primitive::plane(0.9, 0.9),
        Vec3::new(0.0, 1.5, 0.0),
        clear_mat,
    ));
    let clear_img = renderer.render(&clear_frame).unwrap();
    assert_eq!(
        clear_img.rgba(),
        floor_only.rgba(),
        "fully transparent alpha-cutout must cast zero point shadow"
    );

    let mut solid_cutout_frame = cutout_scene.clone();
    solid_cutout_frame.instances.push(Instance::new(
        2,
        "cutout_solid",
        Primitive::plane(0.9, 0.9),
        Vec3::new(0.0, 1.5, 0.0),
        opaque_cutout_mat,
    ));
    let solid_cutout_img = renderer.render(&solid_cutout_frame).unwrap();
    assert_ne!(
        solid_cutout_img.rgba(),
        floor_only.rgba(),
        "opaque alpha-cutout must cast a visible point shadow"
    );

    // 2. Skinned caster tracks its POSED position (bind pose sits off to +X=6, bone shifts to x=-1.4).
    let cube = build_cube(Vec3::new(0.8, 0.25, 0.8));
    let vcount = cube.vertices.len();
    let mut sk_scene = cutout_scene.clone();
    sk_scene.custom_meshes.insert("rig_blocker".into(), cube);
    sk_scene.skin_influences.insert(
        "rig_blocker".into(),
        SkinInfluenceData::new(vec![SkinInfluence::rigid(0); vcount]).unwrap(),
    );
    sk_scene.skin_palettes.insert(
        1,
        SkinPaletteData::new(vec![
            Mat4::from_translation(Vec3::new(-7.4, 0.0, 0.0)).to_cols_array(),
        ])
        .unwrap(),
    );
    sk_scene.instances.push(
        Instance::new(
            3,
            "skinned_blocker",
            Primitive::Custom("rig_blocker".into()),
            Vec3::new(6.0, 1.2, 0.0),
            Material::matte(0.3, 0.3, 0.35, 0.8),
        )
        .with_skin_palette(1),
    );
    let sk_shadowed = renderer.render(&sk_scene).unwrap();
    let mut sk_unshadowed = sk_scene.clone();
    sk_unshadowed.point_lights[0].casts_shadow = false;
    let sk_lit = renderer.render(&sk_unshadowed).unwrap();
    let sk_left_dark = avg_luma_rect(&sk_shadowed, 6, 44, 28, 66);
    let sk_left_lit = avg_luma_rect(&sk_lit, 6, 44, 28, 66);
    assert!(
        sk_left_dark + 0.08 < sk_left_lit,
        "skinned caster must cast point shadow from its posed position ({sk_left_dark:.3} vs {sk_left_lit:.3})"
    );

    // 3. Four simultaneous shadowed point lights occupy all 4 blocks of the 6x4 atlas cleanly,
    //    and an off-camera caster near a lamp still shadows the visible floor!
    let mut four = dark_room_frame();
    four.camera = Camera {
        eye: Vec3::new(0.0, 2.2, 3.0),
        target: Vec3::new(0.0, 0.0, -3.0),
        up: Vec3::Y,
        fov_y_deg: 45.0,
        near: 0.2,
        far: 40.0,
    };
    four.instances.push(Instance::new(
        1,
        "floor",
        Primitive::plane(8.0, 8.0),
        Vec3::ZERO,
        Material::matte(0.9, 0.9, 0.9, 0.85),
    ));
    // Off-camera pillar strictly behind camera's tilted near plane between lamp 0 (z = 6.5) and visible floor.
    four.instances.push(Instance::new(
        2,
        "behind_eye_blocker",
        Primitive::cube(1.8, 1.5, 0.4),
        Vec3::new(0.0, 2.0, 5.2),
        Material::matte(0.4, 0.4, 0.4, 0.8),
    ));
    for (idx, pos) in [
        Vec3::new(0.0, 2.4, 6.5),
        Vec3::new(-3.0, 2.5, -1.0),
        Vec3::new(3.0, 2.5, -1.0),
        Vec3::new(0.0, 3.0, -4.0),
    ]
    .iter()
    .enumerate()
    {
        four.point_lights.push(PointLight {
            position: *pos,
            color: [1.0, 0.95, 0.9],
            intensity: if idx == 0 { 22.0 } else { 3.0 },
            range: 14.0,
            casts_shadow: true,
        });
    }
    let four_shadowed = renderer.render(&four).unwrap();
    let st_four = renderer.last_render_stats().unwrap().clone();
    assert_eq!(st_four.point_shadow_passes, 24);
    assert_eq!(st_four.per_view[0].visible_instances, 1);
    assert_eq!(st_four.per_view[0].culled_instances, 1);

    let mut four_unshadowed = four.clone();
    for pl in &mut four_unshadowed.point_lights {
        pl.casts_shadow = false;
    }
    let four_lit = renderer.render(&four_unshadowed).unwrap();
    assert!(
        four_shadowed.metrics().mean_luma + 0.01 < four_lit.metrics().mean_luma,
        "4 shadowed point lights + behind-eye caster must darken visible floor ({:.3} vs {:.3})",
        four_shadowed.metrics().mean_luma,
        four_lit.metrics().mean_luma
    );
}

#[test]
fn point_light_shadows_coexist_with_sun_shadows_sparse_indices_and_hdr() {
    let mut renderer = point_shadow_renderer(96, 96);

    // 1. Simultaneous sun.casts_shadow = true + point_lights[1].casts_shadow = true
    //    (with point_lights[0].casts_shadow = false — sparse index!) proves both:
    //    - trailing-slot copy_buffer_to_buffer restores sun light_view_proj accurately before Pass 1,
    //    - sparse target_idx matching shadows ONLY point_lights[1] without affecting point_lights[0].
    let mut scene = dark_room_frame();
    scene.sun = DirectionalLight {
        direction: Vec3::new(0.4, -0.8, -0.2).normalize(),
        color: [1.0, 0.98, 0.92],
        intensity: 1.8,
        casts_shadow: true,
        shadow_bounds: Some(Aabb {
            min: Vec3::new(-6.0, -1.0, -6.0),
            max: Vec3::new(6.0, 5.0, 6.0),
        }),
    };
    scene.instances.push(Instance::new(
        1,
        "floor",
        Primitive::plane(6.0, 6.0),
        Vec3::ZERO,
        Material::matte(0.9, 0.9, 0.9, 0.85),
    ));
    scene.instances.push(Instance::new(
        2,
        "blocker",
        Primitive::cube(0.8, 0.3, 0.8),
        Vec3::new(-1.4, 1.2, 0.0),
        Material::matte(0.3, 0.3, 0.35, 0.8),
    ));
    // Light 0: unshadowed fill on +X.
    scene.point_lights.push(PointLight {
        position: Vec3::new(2.5, 2.5, 0.0),
        color: [0.6, 0.8, 1.0],
        intensity: 6.0,
        range: 12.0,
        casts_shadow: false,
    });
    // Light 1 (sparse index 1 -> atlas slot 0): shadowed warm lamp above origin.
    scene.point_lights.push(PointLight {
        position: Vec3::new(0.0, 2.8, 0.0),
        color: [1.0, 0.9, 0.7],
        intensity: 14.0,
        range: 14.0,
        casts_shadow: true,
    });

    let both = renderer.render(&scene).unwrap();
    let mut no_sun_shadow = scene.clone();
    no_sun_shadow.sun.casts_shadow = false;
    let point_only = renderer.render(&no_sun_shadow).unwrap();
    let mut no_point_shadow = scene.clone();
    no_point_shadow.point_lights[1].casts_shadow = false;
    let sun_only = renderer.render(&no_point_shadow).unwrap();

    // Turning off EITHER sun shadow OR sparse point shadow must visibly brighten the image!
    assert!(
        both.metrics().mean_luma + 0.005 < point_only.metrics().mean_luma,
        "sun shadow must stay intact after Pass 0b restores light_view_proj ({:.4} vs {:.4})",
        both.metrics().mean_luma,
        point_only.metrics().mean_luma
    );
    assert!(
        both.metrics().mean_luma + 0.005 < sun_only.metrics().mean_luma,
        "sparse point_lights[1] shadow must darken floor alongside sun shadow ({:.4} vs {:.4})",
        both.metrics().mean_luma,
        sun_only.metrics().mean_luma
    );

    // 2. HDR pipeline compatibility (sharing @group(1) shadow_bgl cleanly).
    if renderer.hdr_supported() {
        let mut hdr_on = scene.clone();
        hdr_on.post_fx.hdr_pipeline = true;
        let hdr_shadowed = renderer.render(&hdr_on).unwrap();
        let mut hdr_no_pl = hdr_on.clone();
        hdr_no_pl.point_lights[1].casts_shadow = false;
        let hdr_unshadowed = renderer.render(&hdr_no_pl).unwrap();
        assert!(
            hdr_shadowed.metrics().mean_luma + 0.005 < hdr_unshadowed.metrics().mean_luma,
            "HDR main pipeline must sample point-light shadows ({:.4} vs {:.4})",
            hdr_shadowed.metrics().mean_luma,
            hdr_unshadowed.metrics().mean_luma
        );
    }
}
