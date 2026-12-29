use super::frustum::CullClass;
use super::point_shadow::{
    DEFAULT_POINT_SHADOW_FACE_SIZE, MIN_POINT_SHADOW_FACE_SIZE, POINT_SHADOW_ATLAS_COLS,
    POINT_SHADOW_ATLAS_ROWS, aabb_intersects_sphere, choose_face_size, classify_aabb_sphere,
    point_face_view_proj, point_shadow_near, tile_rect,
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
            shadow_bias: None,
            shadow_cascade: None,
            light_filter: None,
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
    // Floor + blocker all lie below the lamp (y = 2.8), so the +Y face is empty and skipped.
    assert_eq!(st_on.point_shadow_passes, 5);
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
        5,
        "multiview must render non-empty point-shadow faces only once on view 0"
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
    // Each of the 4 lights has 1 empty cube face skipped (light 0: +Z; lights 1-3: +Y -> 20/24).
    assert_eq!(st_four.point_shadow_passes, 20);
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
        shadow_bias: None,
        shadow_cascade: None,
        light_filter: None,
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

#[test]
fn classify_aabb_sphere_handles_boundaries_large_coords_and_invalid_inputs() {
    let center = Vec3::new(1.0, 2.0, -3.0);
    let range = 4.0;
    let face_size = DEFAULT_POINT_SHADOW_FACE_SIZE;
    let box_at = |c: Vec3, h: Vec3| Aabb {
        min: c - h,
        max: c + h,
    };

    // Strictly inside sphere.
    assert_eq!(
        classify_aabb_sphere(
            box_at(center + Vec3::X, Vec3::splat(0.5)),
            center,
            range,
            face_size
        ),
        CullClass::Inside
    );
    assert!(aabb_intersects_sphere(
        box_at(center + Vec3::X, Vec3::splat(0.5)),
        center,
        range,
        face_size
    ));

    // Enclosing box (sphere strictly inside AABB): Intersecting (not Inside, not Outside).
    assert_eq!(
        classify_aabb_sphere(box_at(center, Vec3::splat(10.0)), center, range, face_size),
        CullClass::Intersecting
    );

    // Straddling the sphere boundary.
    assert_eq!(
        classify_aabb_sphere(
            box_at(center + Vec3::new(range, 0.0, 0.0), Vec3::splat(0.5)),
            center,
            range,
            face_size
        ),
        CullClass::Intersecting
    );

    // Grazing the sphere surface from outside (closest point at exact distance == range): kept.
    let grazer = Aabb {
        min: center + Vec3::new(range, -0.5, -0.5),
        max: center + Vec3::new(range + 1.0, 0.5, 0.5),
    };
    assert_eq!(
        classify_aabb_sphere(grazer, center, range, face_size),
        CullClass::Intersecting
    );
    assert!(aabb_intersects_sphere(grazer, center, range, face_size));

    // P1-1 regression 1: small-range tangential normal bias (`POINT_SHADOW_NORMAL_BIAS_WORLD + 0.005*dist`)
    // keeps a caster at (0.0990, 0.020315, 0.0) inside +X face for range = 0.1.
    assert_eq!(
        classify_aabb_sphere(
            box_at(Vec3::new(0.0990, 0.020315, 0.0), Vec3::splat(0.0005)),
            Vec3::ZERO,
            0.1,
            DEFAULT_POINT_SHADOW_FACE_SIZE
        ),
        CullClass::Intersecting
    );

    // P1-1 regression 2: 3x3 bilinear PCF corner tap on MIN_POINT_SHADOW_FACE_SIZE (16 px)
    // keeps a caster at (9.90, 1.3068, 1.2375) inside +X face for range = 10.0.
    assert_eq!(
        classify_aabb_sphere(
            box_at(Vec3::new(9.90, 1.3068, 1.2375), Vec3::splat(0.02)),
            Vec3::ZERO,
            10.0,
            MIN_POINT_SHADOW_FACE_SIZE
        ),
        CullClass::Intersecting
    );

    // Strictly outside axially.
    assert_eq!(
        classify_aabb_sphere(
            box_at(center + Vec3::new(range + 1.0, 0.0, 0.0), Vec3::splat(0.5)),
            center,
            range,
            face_size
        ),
        CullClass::Outside
    );
    assert!(!aabb_intersects_sphere(
        box_at(center + Vec3::new(range + 1.0, 0.0, 0.0), Vec3::splat(0.5)),
        center,
        range,
        face_size
    ));

    // Strictly outside sphere while still inside the [-r, r]^3 cube corner:
    // closest point is at (0.8r, 0.8r, 0.8r), dist = sqrt(1.92) * r ≈ 1.386 * r > r_outer.
    let corner = Aabb {
        min: center + Vec3::splat(0.8 * range),
        max: center + Vec3::splat(0.95 * range),
    };
    assert_eq!(
        classify_aabb_sphere(corner, center, range, face_size),
        CullClass::Outside
    );

    // Large world coordinates & f32::MAX range never overflow in f64 arithmetic
    // ((5e25)^2 = 2.5e51 overflows f32::MAX ≈ 3.4e38, yet resolves cleanly in f64).
    let huge_center = Vec3::new(1e30, -2e30, 3e30);
    assert_eq!(
        classify_aabb_sphere(
            box_at(huge_center + Vec3::new(5e25, 0.0, 0.0), Vec3::splat(1e24)),
            huge_center,
            1e25,
            face_size
        ),
        CullClass::Outside
    );
    assert_eq!(
        classify_aabb_sphere(
            box_at(huge_center + Vec3::new(1e24, 0.0, 0.0), Vec3::splat(1e24)),
            huge_center,
            1e25,
            face_size
        ),
        CullClass::Inside
    );
    assert_eq!(
        classify_aabb_sphere(
            box_at(Vec3::ZERO, Vec3::splat(1.0)),
            Vec3::ZERO,
            f32::MAX,
            face_size
        ),
        CullClass::Inside
    );

    // Non-finite, inverted, non-positive range, or zero face_size inputs fail open as Intersecting.
    let nan_aabb = Aabb {
        min: Vec3::new(f32::NAN, 0.0, 0.0),
        max: Vec3::splat(1.0),
    };
    let inv_aabb = Aabb {
        min: Vec3::splat(2.0),
        max: Vec3::splat(1.0),
    };
    for (aabb, c, r, fs) in [
        (nan_aabb, Vec3::ZERO, 5.0, face_size),
        (inv_aabb, Vec3::ZERO, 5.0, face_size),
        (
            box_at(Vec3::ZERO, Vec3::ONE),
            Vec3::new(f32::INFINITY, 0.0, 0.0),
            5.0,
            face_size,
        ),
        (
            box_at(Vec3::ZERO, Vec3::ONE),
            Vec3::ZERO,
            f32::NAN,
            face_size,
        ),
        (box_at(Vec3::ZERO, Vec3::ONE), Vec3::ZERO, 0.0, face_size),
        (box_at(Vec3::ZERO, Vec3::ONE), Vec3::ZERO, -2.0, face_size),
        (box_at(Vec3::ZERO, Vec3::ONE), Vec3::ZERO, 5.0, 0),
    ] {
        assert_eq!(
            classify_aabb_sphere(aabb, c, r, fs),
            CullClass::Intersecting
        );
        assert!(aabb_intersects_sphere(aabb, c, r, fs));
    }
}

#[test]
fn point_shadow_culling_matches_unculled_and_cuts_out_of_range_and_back_face_draws() {
    let mut renderer = point_shadow_renderer(96, 96);

    // 1. Issue #138 repro: 512 props on +X (128 in range strictly inside +X face, 384 past range)
    //    with sun.casts_shadow = false. Tests alternating single-instance runs, grouped runs,
    //    and a straddling multi-instance run with bit-exact parity.
    let mut base = dark_room_frame();
    base.camera = Camera {
        eye: Vec3::new(1.2, 2.4, 5.5),
        target: Vec3::new(3.2, 1.5, 0.0),
        up: Vec3::Y,
        fov_y_deg: 50.0,
        near: 0.2,
        far: 40.0,
    };
    base.point_lights.push(PointLight {
        position: Vec3::new(0.0, 1.5, 0.0),
        color: [1.0, 0.96, 0.9],
        intensity: 28.0,
        range: 5.0,
        casts_shadow: true,
    });
    // Non-shadow-casting receiver wall on +X so only the 512 props act as shadow casters.
    let mut wall = Instance::new(
        1,
        "plus_x_wall",
        Primitive::cube(0.1, 2.5, 4.0),
        Vec3::new(4.3, 1.5, 0.0),
        Material::matte(0.92, 0.92, 0.92, 0.85),
    );
    wall.cast_shadow = false;
    base.instances.push(wall);

    let prop_mat = Material::matte(0.35, 0.35, 0.4, 0.8);
    let mut in_range_positions = Vec::with_capacity(128);
    for ix in 0..8 {
        for iy in 0..4 {
            for iz in 0..4 {
                in_range_positions.push(Vec3::new(
                    2.0 + ix as f32 * 0.22,
                    1.5 + (iy as f32 - 1.5) * 0.22,
                    (iz as f32 - 1.5) * 0.22,
                ));
            }
        }
    }
    let mut far_positions = Vec::with_capacity(384);
    for idx in 0..384 {
        let row = (idx / 24) as f32;
        let col = (idx % 24) as f32;
        far_positions.push(Vec3::new(12.0 + col * 0.4, 1.5 + (row - 8.0) * 0.3, -15.0));
    }

    // 1a. Alternating primitives (cube / cylinder): 512 single-instance caster runs.
    let mut alt_scene = base.clone();
    let mut alt_ref = base.clone();
    let mut next_id = 10u64;
    for (i, &pos) in in_range_positions.iter().enumerate() {
        let mesh = if i % 2 == 0 {
            Primitive::cube(0.08, 0.08, 0.08)
        } else {
            Primitive::cylinder(0.08, 0.08)
        };
        let inst = Instance::new(next_id, format!("in_{i}"), mesh, pos, prop_mat);
        alt_scene.instances.push(inst.clone());
        alt_ref.instances.push(inst);
        next_id += 1;
    }
    for (i, &pos) in far_positions.iter().enumerate() {
        let mesh = if i % 2 == 0 {
            Primitive::cube(0.08, 0.08, 0.08)
        } else {
            Primitive::cylinder(0.08, 0.08)
        };
        let inst = Instance::new(next_id, format!("far_{i}"), mesh, pos, prop_mat);
        alt_scene.instances.push(inst.clone());
        let mut non_caster = inst;
        non_caster.cast_shadow = false;
        alt_ref.instances.push(non_caster);
        next_id += 1;
    }

    let alt_img = renderer.render(&alt_scene).unwrap();
    let alt_stats = renderer.last_render_stats().unwrap().clone();
    assert_eq!(
        alt_stats.point_shadow_passes, 1,
        "only the +X cube face has in-range casters (5 empty faces skipped)"
    );
    assert_eq!(
        alt_stats.shadow_draws, 128,
        "out-of-range and back-face casters must be culled (128 draws vs 3,072 unculled)"
    );
    assert_eq!(alt_stats.per_view[0].shadow_draws, 128);
    let alt_ref_img = renderer.render(&alt_ref).unwrap();
    assert_eq!(
        alt_img.rgba(),
        alt_ref_img.rgba(),
        "culled 512-caster scene must match the 128 in-range caster baseline bit-for-bit"
    );
    let mut alt_unshadowed = alt_scene.clone();
    alt_unshadowed.point_lights[0].casts_shadow = false;
    let alt_lit = renderer.render(&alt_unshadowed).unwrap();
    assert!(
        alt_img.metrics().mean_luma + 0.02 < alt_lit.metrics().mean_luma,
        "in-range +X casters must visibly shadow the +X wall ({:.4} vs {:.4})",
        alt_img.metrics().mean_luma,
        alt_lit.metrics().mean_luma
    );

    // 1b. Grouped runs (64 in-range cubes, 64 in-range cylinders, 192 far cubes, 192 far cylinders):
    //     both far runs cull in O(1) and each in-range run emits in O(1) -> 2 shadow draws total.
    let mut grouped_scene = base.clone();
    let mut gid = 1000u64;
    for (i, &pos) in in_range_positions.iter().enumerate() {
        if i % 2 == 0 {
            grouped_scene.instances.push(Instance::new(
                gid,
                "g_in_cube",
                Primitive::cube(0.08, 0.08, 0.08),
                pos,
                prop_mat,
            ));
            gid += 1;
        }
    }
    for (i, &pos) in in_range_positions.iter().enumerate() {
        if i % 2 == 1 {
            grouped_scene.instances.push(Instance::new(
                gid,
                "g_in_cyl",
                Primitive::cylinder(0.08, 0.08),
                pos,
                prop_mat,
            ));
            gid += 1;
        }
    }
    for (i, &pos) in far_positions.iter().enumerate() {
        if i % 2 == 0 {
            grouped_scene.instances.push(Instance::new(
                gid,
                "g_far_cube",
                Primitive::cube(0.08, 0.08, 0.08),
                pos,
                prop_mat,
            ));
            gid += 1;
        }
    }
    for (i, &pos) in far_positions.iter().enumerate() {
        if i % 2 == 1 {
            grouped_scene.instances.push(Instance::new(
                gid,
                "g_far_cyl",
                Primitive::cylinder(0.08, 0.08),
                pos,
                prop_mat,
            ));
            gid += 1;
        }
    }
    let grouped_img = renderer.render(&grouped_scene).unwrap();
    let grouped_stats = renderer.last_render_stats().unwrap().clone();
    assert_eq!(grouped_stats.point_shadow_passes, 1);
    assert_eq!(grouped_stats.shadow_draws, 2);
    assert_eq!(
        grouped_img.rgba(),
        alt_ref_img.rgba(),
        "grouped multi-instance fast path must match alternating baseline bit-for-bit"
    );

    // 1c. Straddling multi-instance run: [in, in, far, far, in, in] of identical mesh splits
    //     cleanly into 2 contiguous visible sub-runs with bit-exact parity.
    let mut straddle = base.clone();
    let mut straddle_ref = base.clone();
    let straddle_pts = [
        (Vec3::new(2.2, 1.3, -0.2), true),
        (Vec3::new(2.2, 1.7, -0.2), true),
        (Vec3::new(14.0, 1.5, -15.0), false),
        (Vec3::new(15.0, 1.5, -15.0), false),
        (Vec3::new(2.4, 1.3, 0.2), true),
        (Vec3::new(2.4, 1.7, 0.2), true),
    ];
    for (idx, &(pos, in_range)) in straddle_pts.iter().enumerate() {
        let inst = Instance::new(
            2000 + idx as u64,
            "straddle_cube",
            Primitive::cube(0.18, 0.18, 0.18),
            pos,
            prop_mat,
        );
        straddle.instances.push(inst.clone());
        let mut r = inst;
        r.cast_shadow = in_range;
        straddle_ref.instances.push(r);
    }
    let straddle_img = renderer.render(&straddle).unwrap();
    let straddle_stats = renderer.last_render_stats().unwrap().clone();
    assert_eq!(straddle_stats.point_shadow_passes, 1);
    assert_eq!(straddle_stats.shadow_draws, 2);
    let straddle_ref_img = renderer.render(&straddle_ref).unwrap();
    assert_eq!(straddle_img.rgba(), straddle_ref_img.rgba());

    // 2. Non-zero first face clear latch & all-culled stale-depth clear:
    //    Frame 0 renders only face 0 (+X); Frame 1 moves caster strictly to face 1 (-X),
    //    so face 0 is skipped and face 1 MUST clear the entire atlas; Frame 2 moves caster
    //    past range so all 6 faces cull and the single clear pass wipes stale depth.
    let mut latch_base = dark_room_frame();
    latch_base.camera = Camera {
        eye: Vec3::new(0.0, 2.0, 8.5),
        target: Vec3::new(0.0, 2.0, 0.0),
        up: Vec3::Y,
        fov_y_deg: 55.0,
        near: 0.2,
        far: 40.0,
    };
    latch_base.point_lights.push(PointLight {
        position: Vec3::new(0.0, 2.0, 0.0),
        color: [1.0, 0.95, 0.9],
        intensity: 24.0,
        range: 8.0,
        casts_shadow: true,
    });
    for (id, x) in [(1u64, 3.6f32), (2u64, -3.6f32)] {
        let mut w = Instance::new(
            id,
            "side_wall",
            Primitive::cube(0.1, 2.5, 3.0),
            Vec3::new(x, 2.0, 0.0),
            Material::matte(0.9, 0.9, 0.9, 0.85),
        );
        w.cast_shadow = false;
        latch_base.instances.push(w);
    }

    let mut frame_px = latch_base.clone();
    frame_px.instances.push(Instance::new(
        3,
        "blocker",
        Primitive::cube(0.3, 0.3, 0.3),
        Vec3::new(1.8, 2.0, 0.0),
        prop_mat,
    ));
    let _img_px = renderer.render(&frame_px).unwrap();
    assert_eq!(renderer.last_render_stats().unwrap().point_shadow_passes, 1);
    assert_eq!(renderer.last_render_stats().unwrap().shadow_draws, 1);

    let mut frame_nx = latch_base.clone();
    frame_nx.instances.push(Instance::new(
        3,
        "blocker",
        Primitive::cube(0.3, 0.3, 0.3),
        Vec3::new(-1.8, 2.0, 0.0),
        prop_mat,
    ));
    let img_nx_after_px = renderer.render(&frame_nx).unwrap();
    assert_eq!(renderer.last_render_stats().unwrap().point_shadow_passes, 1);
    assert_eq!(renderer.last_render_stats().unwrap().shadow_draws, 1);
    let mut fresh = point_shadow_renderer(96, 96);
    let img_nx_fresh = fresh.render(&frame_nx).unwrap();
    assert_eq!(
        img_nx_after_px.rgba(),
        img_nx_fresh.rgba(),
        "skipping face 0 (+X) must still clear the entire atlas on the first active face (-X)"
    );

    let mut frame_all_culled = latch_base.clone();
    frame_all_culled.instances.push(Instance::new(
        3,
        "blocker_far",
        Primitive::cube(0.3, 0.3, 0.3),
        Vec3::new(-20.0, 2.0, 0.0),
        prop_mat,
    ));
    let img_all_culled = renderer.render(&frame_all_culled).unwrap();
    let st_culled = renderer.last_render_stats().unwrap().clone();
    assert_eq!(st_culled.shadow_draws, 0);
    assert_eq!(st_culled.point_shadow_passes, 1);
    let mut frame_all_culled_unshadowed = frame_all_culled.clone();
    frame_all_culled_unshadowed.point_lights[0].casts_shadow = false;
    let img_all_culled_ref = renderer.render(&frame_all_culled_unshadowed).unwrap();
    assert_eq!(
        img_all_culled.rgba(),
        img_all_culled_ref.rgba(),
        "all-culled frame must clear stale atlas depth to match unshadowed baseline bit-for-bit"
    );

    // 3. Cube-face seam straddler (+X / +Z 45-degree boundary): both faces emit and render it.
    let mut seam = dark_room_frame();
    seam.camera = Camera {
        eye: Vec3::new(-1.2, 2.6, -1.2),
        target: Vec3::new(2.2, 2.0, 2.2),
        up: Vec3::Y,
        fov_y_deg: 55.0,
        near: 0.2,
        far: 40.0,
    };
    seam.point_lights.push(PointLight {
        position: Vec3::new(0.0, 2.0, 0.0),
        color: [1.0, 0.95, 0.9],
        intensity: 26.0,
        range: 10.0,
        casts_shadow: true,
    });
    let mut seam_wall_x = Instance::new(
        1,
        "wall_x",
        Primitive::cube(0.1, 2.5, 4.0),
        Vec3::new(3.5, 2.0, 2.0),
        Material::matte(0.9, 0.9, 0.9, 0.85),
    );
    seam_wall_x.cast_shadow = false;
    let mut seam_wall_z = Instance::new(
        2,
        "wall_z",
        Primitive::cube(4.0, 2.5, 0.1),
        Vec3::new(2.0, 2.0, 3.5),
        Material::matte(0.9, 0.9, 0.9, 0.85),
    );
    seam_wall_z.cast_shadow = false;
    seam.instances.push(seam_wall_x);
    seam.instances.push(seam_wall_z);
    seam.instances.push(Instance::new(
        3,
        "seam_blocker",
        Primitive::cube(0.35, 0.35, 0.35),
        Vec3::new(1.8, 2.0, 1.8),
        prop_mat,
    ));
    let seam_shadowed = renderer.render(&seam).unwrap();
    let st_seam = renderer.last_render_stats().unwrap().clone();
    assert_eq!(st_seam.point_shadow_passes, 2);
    assert_eq!(st_seam.shadow_draws, 2);
    let mut seam_lit_frame = seam.clone();
    seam_lit_frame.point_lights[0].casts_shadow = false;
    let seam_lit = renderer.render(&seam_lit_frame).unwrap();
    assert!(
        seam_shadowed.metrics().mean_luma + 0.01 < seam_lit.metrics().mean_luma,
        "seam-straddling caster must shadow across the +X/+Z boundary ({:.4} vs {:.4})",
        seam_shadowed.metrics().mean_luma,
        seam_lit.metrics().mean_luma
    );

    // 4. Skinned caster uses its POSED world AABB for culling:
    //    4a. Bind pose outside range (+20) posed into -X (-1.8) -> NOT culled, casts shadow.
    //    4b. Bind pose inside range (-1.8) posed past range (+20) -> culled cleanly.
    let rig_cube = build_cube(Vec3::splat(0.35));
    let rig_vcount = rig_cube.vertices.len();
    let mut sk_in = latch_base.clone();
    sk_in.custom_meshes.insert("cull_rig".into(), rig_cube);
    sk_in.skin_influences.insert(
        "cull_rig".into(),
        SkinInfluenceData::new(vec![SkinInfluence::rigid(0); rig_vcount]).unwrap(),
    );
    sk_in.skin_palettes.insert(
        1,
        SkinPaletteData::new(vec![
            Mat4::from_translation(Vec3::new(-21.8, 0.0, 0.0)).to_cols_array(),
        ])
        .unwrap(),
    );
    sk_in.instances.push(
        Instance::new(
            10,
            "skinned_posed_in",
            Primitive::Custom("cull_rig".into()),
            Vec3::new(20.0, 2.0, 0.0),
            prop_mat,
        )
        .with_skin_palette(1),
    );
    let sk_in_img = renderer.render(&sk_in).unwrap();
    let st_sk_in = renderer.last_render_stats().unwrap().clone();
    assert_eq!(st_sk_in.point_shadow_passes, 1);
    assert_eq!(st_sk_in.shadow_draws, 1);
    let mut sk_in_lit_frame = sk_in.clone();
    sk_in_lit_frame.point_lights[0].casts_shadow = false;
    let sk_in_lit = renderer.render(&sk_in_lit_frame).unwrap();
    assert!(
        sk_in_img.metrics().mean_luma + 0.01 < sk_in_lit.metrics().mean_luma,
        "skinned caster posed into range must not be culled ({:.4} vs {:.4})",
        sk_in_img.metrics().mean_luma,
        sk_in_lit.metrics().mean_luma
    );

    let mut sk_out = sk_in.clone();
    sk_out.skin_palettes.insert(
        1,
        SkinPaletteData::new(vec![
            Mat4::from_translation(Vec3::new(21.8, 0.0, 0.0)).to_cols_array(),
        ])
        .unwrap(),
    );
    sk_out.instances[2].position = Vec3::new(-1.8, 2.0, 0.0);
    let sk_out_img = renderer.render(&sk_out).unwrap();
    let st_sk_out = renderer.last_render_stats().unwrap().clone();
    assert_eq!(st_sk_out.shadow_draws, 0);
    assert_eq!(st_sk_out.point_shadow_passes, 1);
    let mut sk_out_lit_frame = sk_out.clone();
    sk_out_lit_frame.point_lights[0].casts_shadow = false;
    let sk_out_lit = renderer.render(&sk_out_lit_frame).unwrap();
    assert_eq!(sk_out_img.rgba(), sk_out_lit.rgba());

    // 5. Alpha-cutout-only caster on -Z (solid_ranges empty, masked_ranges non-empty):
    //    binds shadow_mask_pipeline cleanly, skips the other 5 faces, and casts shadow.
    let mut masked_only = dark_room_frame();
    masked_only.camera = Camera {
        eye: Vec3::new(0.0, 2.2, 4.5),
        target: Vec3::new(0.0, 2.0, -3.5),
        up: Vec3::Y,
        fov_y_deg: 50.0,
        near: 0.2,
        far: 40.0,
    };
    masked_only.point_lights.push(PointLight {
        position: Vec3::new(0.0, 2.0, 0.0),
        color: [1.0, 0.95, 0.9],
        intensity: 24.0,
        range: 8.0,
        casts_shadow: true,
    });
    masked_only.textures.insert(
        1,
        TextureData::from_rgba_srgb(1, 1, vec![255, 255, 255, 255]).unwrap(),
    );
    let mut back_wall = Instance::new(
        1,
        "minus_z_wall",
        Primitive::cube(3.0, 2.5, 0.1),
        Vec3::new(0.0, 2.0, -3.5),
        Material::matte(0.9, 0.9, 0.9, 0.85),
    );
    back_wall.cast_shadow = false;
    masked_only.instances.push(back_wall);
    masked_only.instances.push(Instance::new(
        2,
        "cutout_blocker",
        Primitive::cube(0.45, 0.45, 0.1),
        Vec3::new(0.0, 2.0, -1.8),
        Material {
            base_color_texture: Some(1),
            alpha_cutoff: Some(0.5),
            ..Material::matte(0.3, 0.3, 0.35, 0.8)
        },
    ));
    let masked_img = renderer.render(&masked_only).unwrap();
    let st_masked = renderer.last_render_stats().unwrap().clone();
    assert_eq!(st_masked.point_shadow_passes, 1);
    assert_eq!(st_masked.shadow_draws, 1);
    let mut masked_lit_frame = masked_only.clone();
    masked_lit_frame.point_lights[0].casts_shadow = false;
    let masked_lit = renderer.render(&masked_lit_frame).unwrap();
    assert!(
        masked_img.metrics().mean_luma + 0.01 < masked_lit.metrics().mean_luma,
        "alpha-cutout-only caster on -Z must darken the -Z wall ({:.4} vs {:.4})",
        masked_img.metrics().mean_luma,
        masked_lit.metrics().mean_luma
    );

    // 6. P1-1 end-to-end small-range tangential normal-bias caster is NOT falsely culled.
    let mut small_range = dark_room_frame();
    small_range.point_lights.push(PointLight {
        position: Vec3::ZERO,
        color: [1.0, 1.0, 1.0],
        intensity: 4.0,
        range: 0.1,
        casts_shadow: true,
    });
    small_range.instances.push(Instance::new(
        1,
        "tangential_bias_caster",
        Primitive::cube(0.0005, 0.0005, 0.0005),
        Vec3::new(0.0990, 0.020315, 0.0),
        prop_mat,
    ));
    let _small_img = renderer.render(&small_range).unwrap();
    let st_small = renderer.last_render_stats().unwrap().clone();
    assert_eq!(st_small.point_shadow_passes, 1);
    assert_eq!(st_small.shadow_draws, 1);

    // 7. P2-1 multi-instance run strictly Inside the light sphere yet straddling cube faces
    //    (+X and -X), exercising `need_sphere_check == false` in `cull_shadow_runs_into`.
    let mut inside_straddle = latch_base.clone();
    inside_straddle.instances.push(Instance::new(
        20,
        "pair_cube",
        Primitive::cube(0.3, 0.3, 0.3),
        Vec3::new(1.8, 2.0, 0.0),
        prop_mat,
    ));
    inside_straddle.instances.push(Instance::new(
        21,
        "pair_cube",
        Primitive::cube(0.3, 0.3, 0.3),
        Vec3::new(-1.8, 2.0, 0.0),
        prop_mat,
    ));
    let inside_img = renderer.render(&inside_straddle).unwrap();
    let st_inside = renderer.last_render_stats().unwrap().clone();
    assert_eq!(st_inside.point_shadow_passes, 2);
    assert_eq!(st_inside.shadow_draws, 2);
    let mut inside_lit_frame = inside_straddle.clone();
    inside_lit_frame.point_lights[0].casts_shadow = false;
    let inside_lit = renderer.render(&inside_lit_frame).unwrap();
    assert!(
        inside_img.metrics().mean_luma + 0.01 < inside_lit.metrics().mean_luma,
        "sphere-inside frustum-straddling run must shadow both side walls ({:.4} vs {:.4})",
        inside_img.metrics().mean_luma,
        inside_lit.metrics().mean_luma
    );

    // 8. P2-2 all-culled point shadow with `sun.casts_shadow = true`: skipping `sun_slot`
    //    restore when `!atlas_cleared` leaves the directional sun shadow completely intact.
    let mut sun_plus_culled_pl = dark_room_frame();
    sun_plus_culled_pl.sun = DirectionalLight {
        direction: Vec3::new(0.4, -0.8, -0.2).normalize(),
        color: [1.0, 0.98, 0.92],
        intensity: 2.0,
        casts_shadow: true,
        shadow_bounds: Some(Aabb {
            min: Vec3::new(-6.0, -1.0, -6.0),
            max: Vec3::new(6.0, 5.0, 6.0),
        }),
        shadow_bias: None,
        shadow_cascade: None,
        light_filter: None,
    };
    let mut sun_floor = Instance::new(
        1,
        "sun_floor",
        Primitive::plane(6.0, 6.0),
        Vec3::ZERO,
        Material::matte(0.9, 0.9, 0.9, 0.85),
    );
    sun_floor.cast_shadow = false;
    sun_plus_culled_pl.instances.push(sun_floor);
    sun_plus_culled_pl.instances.push(Instance::new(
        2,
        "sun_blocker",
        Primitive::cube(0.8, 0.4, 0.8),
        Vec3::new(-0.5, 1.2, 0.0),
        prop_mat,
    ));
    // Shadowed point light far away (range = 2.0 at x = 20.0): every caster is culled.
    sun_plus_culled_pl.point_lights.push(PointLight {
        position: Vec3::new(20.0, 2.0, 0.0),
        color: [1.0, 0.9, 0.8],
        intensity: 10.0,
        range: 2.0,
        casts_shadow: true,
    });
    let sun_with_culled_pl = renderer.render(&sun_plus_culled_pl).unwrap();
    let st_sun_pl = renderer.last_render_stats().unwrap().clone();
    assert_eq!(st_sun_pl.point_shadow_passes, 1);
    assert_eq!(
        st_sun_pl.shadow_draws, 1,
        "only the directional sun shadow draw should run when all point-shadow casters cull"
    );
    let mut sun_no_pl_shadow = sun_plus_culled_pl.clone();
    sun_no_pl_shadow.point_lights[0].casts_shadow = false;
    let sun_only = renderer.render(&sun_no_pl_shadow).unwrap();
    assert_eq!(sun_with_culled_pl.rgba(), sun_only.rgba());
    let mut sun_no_shadows = sun_no_pl_shadow.clone();
    sun_no_shadows.sun.casts_shadow = false;
    let sun_unshadowed = renderer.render(&sun_no_shadows).unwrap();
    assert!(
        sun_with_culled_pl.metrics().mean_luma + 0.005 < sun_unshadowed.metrics().mean_luma,
        "directional sun shadow must remain intact after an all-culled point-shadow clear"
    );
}

#[test]
fn shadow_run_culling_fails_open_when_member_lacks_world_aabb_or_face_frustum() {
    let mat_key = texture::material_key(&Material::default());
    let make_item = |idx: u32| DrawItem {
        idx,
        key: "cube".into(),
        is_custom: false,
        skin_palette: None,
        surface_shader: None,
        mat_key,
        cast_shadow: true,
        alpha_masked: false,
        translucent: false,
        reflective_receiver: false,
        refractive: false,
    };
    let box_at = |c: Vec3, h: f32| Aabb {
        min: c - Vec3::splat(h),
        max: c + Vec3::splat(h),
    };

    // Single contiguous batchable run of 4 casters:
    //   0: strictly outside range (+20)
    //   1: missing world AABB (None -> must fail open!)
    //   2: strictly inside +X face & range (+2)
    //   3: inside range (-2) on -X face (outside +X face frustum)
    let items: Vec<DrawItem> = (0..4).map(make_item).collect();
    let aabbs = vec![
        Some(box_at(Vec3::new(20.0, 0.0, 0.0), 0.2)),
        None,
        Some(box_at(Vec3::new(2.0, 0.0, 0.0), 0.2)),
        Some(box_at(Vec3::new(-2.0, 0.0, 0.0), 0.2)),
    ];

    let (solid_runs, masked_runs) = collect_shadow_runs(&items, &aabbs);
    assert_eq!(solid_runs.len(), 1);
    assert!(masked_runs.is_empty());
    assert!(
        solid_runs[0].union_aabb.is_none(),
        "any None member must invalidate run union_aabb to force per-instance fallback"
    );

    let face_size = DEFAULT_POINT_SHADOW_FACE_SIZE;
    let mut light_runs = Vec::new();
    filter_shadow_runs_for_light(&solid_runs, Vec3::ZERO, 5.0, face_size, &mut light_runs);
    assert_eq!(light_runs.len(), 1);
    assert_eq!(light_runs[0].sphere_class, CullClass::Intersecting);

    let px_vp = point_face_view_proj(Vec3::ZERO, 5.0, 0).unwrap();
    let px_frustum = super::frustum::Frustum::from_view_proj(px_vp);
    let mut ranges = Vec::new();
    cull_shadow_runs_into(
        &solid_runs,
        &light_runs,
        &items,
        &aabbs,
        Vec3::ZERO,
        5.0,
        face_size,
        px_frustum,
        &mut ranges,
    );
    // Index 0 culled by sphere, index 3 culled by +X frustum; indices [1, 2] merge into 1 sub-run.
    assert_eq!(ranges.len(), 1);
    assert_eq!(ranges[0].first_item, 1);
    assert_eq!(ranges[0].start_idx, 1);
    assert_eq!(ranges[0].end_idx, 3);

    // When face_frustum is None (fail-open), sphere culling still drops index 0 while keeping [1, 2, 3].
    cull_shadow_runs_into(
        &solid_runs,
        &light_runs,
        &items,
        &aabbs,
        Vec3::ZERO,
        5.0,
        face_size,
        None,
        &mut ranges,
    );
    assert_eq!(ranges.len(), 1);
    assert_eq!(ranges[0].first_item, 1);
    assert_eq!(ranges[0].start_idx, 1);
    assert_eq!(ranges[0].end_idx, 4);
}

#[test]
fn point_lights_32_support_transient_flashes_sparse_high_index_shadows_and_bounds() {
    use crate::ir::MAX_POINT_LIGHTS;

    assert_eq!(MAX_POINT_LIGHTS, 32);
    assert_eq!(MAX_SHADOWED_POINT_LIGHTS, 4);

    // 1. Validation boundaries: 9 (Astra's #154 impact frame) and 32 pass;
    //    33 fails with explicit E-RENDER; 5 shadowed among 32 fails with explicit E-RENDER.
    let mut nine_ok = dark_room_frame();
    for i in 0..9usize {
        nine_ok.point_lights.push(PointLight {
            position: Vec3::new(i as f32, 1.0, 0.0),
            color: [1.0, 1.0, 1.0],
            intensity: 1.0,
            range: 1.2,
            casts_shadow: i < 2,
        });
    }
    nine_ok.validate().unwrap();
    assert_eq!(nine_ok.ir_hash().unwrap(), nine_ok.ir_hash().unwrap());

    let mut thirty_two_ok = dark_room_frame();
    for i in 0..MAX_POINT_LIGHTS {
        thirty_two_ok.point_lights.push(PointLight {
            position: Vec3::new((i as f32) * 0.25, 1.0, 0.0),
            color: [1.0, 0.9, 0.8],
            intensity: 1.0,
            range: 2.0,
            casts_shadow: matches!(i, 0 | 11 | 23 | 31),
        });
    }
    thirty_two_ok.validate().unwrap();

    // Order sensitivity: swapping two distinct lights changes ir_hash().
    let h32_a = thirty_two_ok.ir_hash().unwrap();
    let mut thirty_two_swapped = thirty_two_ok.clone();
    thirty_two_swapped.point_lights.swap(8, 31);
    assert_ne!(h32_a, thirty_two_swapped.ir_hash().unwrap());

    // 33rd point light rejected cleanly.
    let mut thirty_three_bad = thirty_two_ok.clone();
    thirty_three_bad.point_lights.push(PointLight {
        position: Vec3::new(0.0, 2.0, 0.0),
        color: [1.0, 1.0, 1.0],
        intensity: 1.0,
        range: 2.0,
        casts_shadow: false,
    });
    let err33 = thirty_three_bad.validate().unwrap_err();
    assert_eq!(err33.code, "E-RENDER");
    assert!(
        err33.message.contains("33") && err33.message.contains("32"),
        "expected explicit 33 vs 32 diagnostic, got: {}",
        err33.message
    );

    // 5th shadowed point light among 32 total lights rejected cleanly.
    let mut five_shadowed_bad = thirty_two_ok.clone();
    five_shadowed_bad.point_lights[15].casts_shadow = true;
    let err5 = five_shadowed_bad.validate().unwrap_err();
    assert_eq!(err5.code, "E-RENDER");
    assert!(
        err5.message.contains("5 shadowed point lights") && err5.message.contains("maximum is 4"),
        "expected explicit shadowed cap diagnostic, got: {}",
        err5.message
    );

    // 2. GPU rendering on Lavapipe:
    //    - Base 8 lights + 9th transient impact flash visibly illuminates center patch.
    //    - Adding extra zero-intensity / out-of-range lights up to 32 produces bit-identical pixels.
    //    - Placing a shadowed light at index 31 (far past legacy 8-light ceiling) both
    //      illuminates the floor AND casts a real shadow behind an occluder when enabled!
    let mut renderer = point_shadow_renderer(160, 120);
    let floor_mat = Material::matte(0.75, 0.75, 0.75, 0.85);
    let mut base = dark_room_frame();
    base.camera = Camera {
        eye: Vec3::new(0.0, 4.5, 5.2),
        target: Vec3::new(0.0, 0.0, 0.0),
        up: Vec3::Y,
        fov_y_deg: 48.0,
        near: 0.1,
        far: 40.0,
    };
    base.instances.push(
        Instance::new(
            1,
            "floor",
            Primitive::Plane {
                half_extents: scrim_core::glam::Vec2::new(6.0, 6.0),
                subdivisions: 2,
            },
            Vec3::ZERO,
            floor_mat,
        )
        .with_cast_shadow(false),
    );
    // Eight steady distant corner lights (out of center patch range).
    for i in 0..8usize {
        let angle = (i as f32) * (std::f32::consts::TAU / 8.0);
        let (s, c) = scrim_math::dmath::sin_cos(angle);
        base.point_lights.push(PointLight {
            position: Vec3::new(c * 4.5, 0.9, s * 4.5),
            color: [0.25, 0.35, 0.8],
            intensity: 2.0,
            range: 2.0,
            casts_shadow: false,
        });
    }
    let img_8 = renderer.render(&base).unwrap();
    let center_8 = pixel_luma(&img_8, 80, 60);

    // Zero-cost early-out parity: filling slots 8..32 with zero-intensity or out-of-range lights
    // must match the 8-light image bit-for-bit.
    let mut padded_inactive = base.clone();
    for i in 8..MAX_POINT_LIGHTS {
        padded_inactive.point_lights.push(if i % 2 == 0 {
            PointLight {
                position: Vec3::new(0.0, 0.8, 0.0),
                color: [1.0, 0.2, 0.1],
                intensity: 0.0,
                range: 5.0,
                casts_shadow: false,
            }
        } else {
            PointLight {
                position: Vec3::new(20.0 + i as f32, 1.0, 0.0),
                color: [1.0, 1.0, 1.0],
                intensity: 10.0,
                range: 1.0,
                casts_shadow: false,
            }
        });
    }
    let img_padded = renderer.render(&padded_inactive).unwrap();
    assert_eq!(
        img_8.rgba(),
        img_padded.rgba(),
        "zero-intensity and out-of-range lights at indices 8..32 must not perturb pixels"
    );

    // 9th transient impact flash at center illuminates the floor dramatically.
    let mut with_9th = base.clone();
    with_9th.point_lights.push(PointLight {
        position: Vec3::new(0.0, 0.9, 0.0),
        color: [1.0, 0.75, 0.3],
        intensity: 8.0,
        range: 3.0,
        casts_shadow: false,
    });
    let img_9 = renderer.render(&with_9th).unwrap();
    let center_9 = pixel_luma(&img_9, 80, 60);
    assert!(
        center_9 > center_8 + 0.25,
        "9th transient point light must strongly illuminate center floor (8={center_8:.4}, 9={center_9:.4})"
    );

    // Full 32-light frame with an occluder and 4 sparse shadowed lights at indices [0, 11, 23, 31],
    // where index 31 sits right above an occluding cube over the center patch!
    let mut sparse_unshadowed = padded_inactive.clone();
    sparse_unshadowed.instances.push(Instance::new(
        2,
        "occluder_pillar",
        Primitive::cube(0.45, 0.45, 0.45),
        Vec3::new(0.0, 0.45, -0.9),
        floor_mat,
    ));
    sparse_unshadowed.point_lights[31] = PointLight {
        position: Vec3::new(0.0, 1.15, -2.1),
        color: [1.0, 0.95, 0.85],
        intensity: 16.0,
        range: 6.0,
        casts_shadow: false,
    };
    let mut sparse_shadowed = sparse_unshadowed.clone();
    for idx in [0usize, 11, 23, 31] {
        sparse_shadowed.point_lights[idx].casts_shadow = true;
    }
    let tel = renderer.frame_rendering_telemetry(&sparse_shadowed);
    assert_eq!(tel.point_shadow_lights, 4);
    assert!(tel.point_shadow_face_size > 0);

    let img_32_lit = renderer.render(&sparse_unshadowed).unwrap();
    let img_32_sh = renderer.render(&sparse_shadowed).unwrap();
    // Center floor at (0, 0, 0) lies directly behind the occluder from light #31 at (0, 1.15, -2.1).
    let luma_lit = pixel_luma(&img_32_lit, 80, 60);
    let luma_sh = pixel_luma(&img_32_sh, 80, 60);
    assert!(
        luma_lit > 0.20,
        "point_lights[31] must strongly illuminate center floor when unshadowed (luma={luma_lit:.4})"
    );
    assert!(
        luma_lit - luma_sh > 0.15,
        "sparse shadowed point_lights[31] must cast a clear shadow behind occluder (lit={luma_lit:.4}, shadowed={luma_sh:.4})"
    );
}

#[test]
fn point_shadow_slot_table_encodes_sparse_high_and_zero_indices() {
    fn decode_slot(table: [u32; 4], i: usize) -> Option<u32> {
        if (table[0] & (1u32 << i)) == 0 {
            return None;
        }
        let word = if i < 16 { table[1] } else { table[2] };
        let shift = (i & 15) * 2;
        Some((word >> shift) & 3)
    }

    let make_light = |x: f32, casts_shadow: bool| PointLight {
        position: Vec3::new(x, 2.0, 0.0),
        color: [1.0, 1.0, 1.0],
        intensity: 2.0,
        range: 4.0,
        casts_shadow,
    };

    // 0 shadowed lights -> all-zero slot_table.
    let mut f0 = dark_room_frame();
    for i in 0..8 {
        f0.point_lights.push(make_light(i as f32, false));
    }
    let p0 = point_shadow::PointShadowPlan::prepare(&f0, Mat4::IDENTITY, 2048).unwrap();
    assert_eq!(p0.active_count, 0);
    assert_eq!(p0.uniforms.slot_table, [0u32; 4]);

    // Boundary and sparse sets spanning [0, 15, 16, 31] and reordered positions.
    for indices in [
        vec![0usize],
        vec![15],
        vec![16],
        vec![31],
        vec![0, 15, 16, 31],
        vec![3, 14, 17, 30],
    ] {
        let mut f = dark_room_frame();
        for i in 0..32 {
            f.point_lights
                .push(make_light(i as f32, indices.contains(&i)));
        }
        let plan = point_shadow::PointShadowPlan::prepare(&f, Mat4::IDENTITY, 2048).unwrap();
        assert_eq!(plan.active_count, indices.len());
        assert_eq!(plan.uniforms.slot_table[3], 0);
        for i in 0..32 {
            let expected = indices.iter().position(|&idx| idx == i).map(|s| s as u32);
            assert_eq!(
                decode_slot(plan.uniforms.slot_table, i),
                expected,
                "slot mismatch for index {i} with active set {indices:?}"
            );
        }
        for (slot, &pl_idx) in indices.iter().enumerate() {
            assert_eq!(plan.uniforms.lights[slot].params[0] as usize, pl_idx);
        }
    }

    // Standalone defensive check: index >= MAX_POINT_LIGHTS is rejected without shift overflow.
    let mut overflow = dark_room_frame();
    for i in 0..33 {
        overflow.point_lights.push(make_light(i as f32, i == 32));
    }
    let err = point_shadow::PointShadowPlan::prepare(&overflow, Mat4::IDENTITY, 2048)
        .err()
        .expect("shadowed index 32 must error");
    assert_eq!(err.code, "E-RENDER");
}

#[test]
fn point_shadow_slot_lookup_sparse_reordered_high_indices_mirror_and_zero_reset() {
    use crate::ir::{PlanarReflectionConfig, PostFxConfig, ReflectionProbeBakeSpec};

    let mut renderer = point_shadow_renderer(160, 120);

    // 1. Issue #223 repro: 4 out-of-range shadowed lights + 24 in-range unshadowed fill lights
    //    toggling 0 -> 1 -> 4 -> 1 -> 0 must stay bit-identical across every transition.
    let mut fills_frame = dark_room_frame();
    fills_frame.camera = Camera {
        eye: Vec3::new(0.0, 4.0, 1.0),
        target: Vec3::ZERO,
        up: Vec3::Y,
        fov_y_deg: 35.0,
        near: 0.1,
        far: 40.0,
    };
    fills_frame.post_fx = PostFxConfig {
        hdr_pipeline: true,
        ..PostFxConfig::default()
    };
    fills_frame.instances.push(Instance::new(
        1,
        "floor",
        Primitive::plane(10.0, 10.0),
        Vec3::ZERO,
        Material::matte_srgb(0.4, 0.4, 0.4, 0.6),
    ));
    for i in 0..4 {
        fills_frame.point_lights.push(PointLight {
            position: Vec3::new(20.0 + i as f32, 2.0, 0.0),
            range: 1.0,
            intensity: 2.0,
            color: [1.0; 3],
            casts_shadow: false,
        });
    }
    for j in 0..24 {
        fills_frame.point_lights.push(PointLight {
            position: Vec3::new(j as f32 * 0.125 - 1.0, 3.0, 0.0),
            range: 10.0,
            intensity: 5.0 / 24.0,
            color: [1.0; 3],
            casts_shadow: false,
        });
    }
    let fills_ref = renderer.render(&fills_frame).unwrap();
    for slots in [1usize, 4, 1, 0] {
        for (i, pl) in fills_frame.point_lights.iter_mut().enumerate() {
            pl.casts_shadow = i < slots;
        }
        let img = renderer.render(&fills_frame).unwrap();
        assert_eq!(
            img.rgba(),
            fills_ref.rgba(),
            "24-fill plane drifted with {slots} distant shadowed slots"
        );
    }

    // 2. Sparse & reordered active shadowed lights spanning slot_table.y (0, 15) and slot_table.z (16, 31):
    //    verify all 4 shadows land identically whether placed at [0, 15, 16, 31] or reordered at [29, 17, 14, 2]
    //    (different slot indices & bit words) while 28 unshadowed fills coexist.
    let build_four_quadrant_scene = |placements: [(usize, Vec3, [f32; 3]); 4]| -> Frame {
        let mut f = dark_room_frame();
        f.camera = Camera {
            eye: Vec3::new(0.0, 7.5, 0.01),
            target: Vec3::ZERO,
            up: Vec3::NEG_Z,
            fov_y_deg: 55.0,
            near: 0.1,
            far: 40.0,
        };
        let mut floor = Instance::new(
            1,
            "floor",
            Primitive::plane(8.0, 8.0),
            Vec3::ZERO,
            Material::matte(0.9, 0.9, 0.9, 0.85),
        );
        floor.cast_shadow = false;
        f.instances.push(floor);
        // 4 pillars shadowing outward from the 4 light positions toward the 4 outer corners.
        for (k, (_, lpos, _)) in placements.iter().enumerate() {
            let dir = Vec3::new(lpos.x, 0.0, lpos.z).normalize();
            let pillar_pos = Vec3::new(lpos.x, 0.5, lpos.z) + dir * 1.0;
            f.instances.push(Instance::new(
                10 + k as u64,
                format!("pillar_{k}"),
                Primitive::cube(0.35, 0.5, 0.35),
                pillar_pos,
                Material::matte(0.2, 0.2, 0.2, 0.9),
            ));
        }
        // Fill all 32 slots with faint unshadowed ambient lights, then install the 4 shadowed lights.
        for i in 0..32 {
            f.point_lights.push(PointLight {
                position: Vec3::new(15.0 + (i as f32) * 0.1, 2.0, 15.0),
                color: [1.0, 1.0, 1.0],
                intensity: 0.5,
                range: 1.0,
                casts_shadow: false,
            });
        }
        for (idx, pos, col) in placements {
            f.point_lights[idx] = PointLight {
                position: pos,
                color: col,
                intensity: 14.0,
                range: 4.5,
                casts_shadow: true,
            };
        }
        f
    };

    let l_a = (Vec3::new(-1.0, 0.9, -1.0), [1.0, 0.3, 0.3]);
    let l_b = (Vec3::new(1.0, 0.9, -1.0), [0.3, 1.0, 0.3]);
    let l_c = (Vec3::new(-1.0, 0.9, 1.0), [0.3, 0.4, 1.0]);
    let l_d = (Vec3::new(1.0, 0.9, 1.0), [1.0, 0.9, 0.2]);

    let scene_boundary = build_four_quadrant_scene([
        (0, l_a.0, l_a.1),
        (15, l_b.0, l_b.1),
        (16, l_c.0, l_c.1),
        (31, l_d.0, l_d.1),
    ]);
    let scene_relocated = build_four_quadrant_scene([
        (2, l_a.0, l_a.1),
        (14, l_b.0, l_b.1),
        (17, l_c.0, l_c.1),
        (29, l_d.0, l_d.1),
    ]);
    let scene_reversed = build_four_quadrant_scene([
        (29, l_a.0, l_a.1),
        (17, l_b.0, l_b.1),
        (14, l_c.0, l_c.1),
        (2, l_d.0, l_d.1),
    ]);
    let img_boundary = renderer.render(&scene_boundary).unwrap();
    let img_relocated = renderer.render(&scene_relocated).unwrap();
    let img_reversed = renderer.render(&scene_reversed).unwrap();
    assert_eq!(
        img_boundary.rgba(),
        img_relocated.rgba(),
        "relocating sparse shadowed lights across slot_table.y and slot_table.z in same order must match bit-exact"
    );
    let rev_diff = img_boundary.diff(&img_reversed).unwrap();
    assert!(
        rev_diff.max_channel_diff <= 1,
        "reversing atlas slot assignments must match within 1-LSB float summation rounding, got {rev_diff:?}"
    );

    // Confirm all 4 quadrants actually receive shadows (compare against all casts_shadow = false),
    // and verify the 4 -> 0 header reset matches a brand-new renderer bit-identically.
    let mut scene_zero = scene_boundary.clone();
    for pl in &mut scene_zero.point_lights {
        pl.casts_shadow = false;
    }
    let img_zero_after_4 = renderer.render(&scene_zero).unwrap();
    let mut fresh_renderer = point_shadow_renderer(160, 120);
    let img_zero_fresh = fresh_renderer.render(&scene_zero).unwrap();
    assert_eq!(
        img_zero_after_4.rgba(),
        img_zero_fresh.rgba(),
        "transitioning 4 -> 0 shadowed point lights must zero slot_table cleanly"
    );
    assert!(
        img_zero_after_4.metrics().mean_luma - img_boundary.metrics().mean_luma > 0.02,
        "4 sparse shadowed lights must cast visible shadows (unshadowed={:.4}, shadowed={:.4})",
        img_zero_after_4.metrics().mean_luma,
        img_boundary.metrics().mean_luma
    );

    // 3. Planar reflection (Pass 0r) + baked reflection probe with high-index shadowed light #31.
    let mut mirror_scene = dark_room_frame();
    mirror_scene.camera = Camera {
        eye: Vec3::new(0.0, 1.4, 3.2),
        target: Vec3::new(0.0, 0.0, -2.0),
        up: Vec3::Y,
        fov_y_deg: 55.0,
        near: 0.1,
        far: 30.0,
    };
    mirror_scene.post_fx = PostFxConfig {
        hdr_pipeline: true,
        ..PostFxConfig::default()
    };
    mirror_scene.planar_reflection = Some(PlanarReflectionConfig::new(0.0));
    let mut mirror_mat = Material::matte(0.05, 0.05, 0.05, 0.04);
    mirror_mat.reflection_strength = 0.95;
    let mut m_floor = Instance::new(
        1,
        "mirror_floor",
        Primitive::plane(6.0, 6.0),
        Vec3::ZERO,
        mirror_mat,
    );
    m_floor.cast_shadow = false;
    mirror_scene.instances.push(m_floor);
    // White back wall at z = -2.5 lit by light #31 at z = +0.5, with an occluder cube at z = -1.0.
    let mut wall = Instance::new(
        2,
        "back_wall",
        Primitive::cube(3.0, 2.0, 0.1),
        Vec3::new(0.0, 2.0, -2.5),
        Material::matte(0.9, 0.9, 0.9, 0.9),
    );
    wall.cast_shadow = false;
    mirror_scene.instances.push(wall);
    mirror_scene.instances.push(Instance::new(
        3,
        "blocker",
        Primitive::cube(0.45, 0.45, 0.45),
        Vec3::new(0.0, 1.4, -1.0),
        Material::matte(0.15, 0.15, 0.15, 0.9),
    ));
    for i in 0..31 {
        mirror_scene.point_lights.push(PointLight {
            position: Vec3::new(20.0 + (i as f32) * 0.1, 2.0, 20.0),
            color: [1.0, 1.0, 1.0],
            intensity: 0.2,
            range: 1.0,
            casts_shadow: false,
        });
    }
    mirror_scene.point_lights.push(PointLight {
        position: Vec3::new(0.0, 1.4, 0.5),
        color: [1.0, 0.95, 0.9],
        intensity: 18.0,
        range: 8.0,
        casts_shadow: true,
    });
    let mirror_sh = renderer.render(&mirror_scene).unwrap();
    let mut mirror_unsh = mirror_scene.clone();
    mirror_unsh.point_lights[31].casts_shadow = false;
    let mirror_lit = renderer.render(&mirror_unsh).unwrap();
    // Project the mirrored shadow center (0, -1.4, -2.4) onto the mirror floor view:
    // note the blocker at (0, 1.4, -1.0) also reflects in front of (0, -1.4, -2.4), so sample
    // slightly offset horizontally (x = 0.55) where the reflected shadow extends past the blocker!
    let clip = mirror_scene.camera.view_projection(160, 120) * Vec4::new(0.55, -1.4, -2.4, 1.0);
    let ndc = clip.truncate() / clip.w;
    let mx = ((ndc.x * 0.5 + 0.5) * 160.0) as u32;
    let my = ((0.5 - ndc.y * 0.5) * 120.0) as u32;
    let refl_luma_sh = pixel_luma(&mirror_sh, mx, my);
    let refl_luma_lit = pixel_luma(&mirror_lit, mx, my);
    assert!(
        refl_luma_lit - refl_luma_sh > 0.10,
        "Pass 0r mirror reflection must show shadow from point_lights[31] at ({mx},{my}) (lit={refl_luma_lit:.4}, sh={refl_luma_sh:.4})"
    );

    // Also verify reflection probe bake reads slot_table and resets cleanly when transitioning to 0 shadows.
    let probe_spec = ReflectionProbeBakeSpec::new(Vec3::new(0.0, 1.4, -1.8))
        .with_face_size(32)
        .with_probe_size(32)
        .with_mip_levels(4);
    let probe_sh = renderer
        .bake_reflection_probe(&mirror_scene, &probe_spec)
        .unwrap();
    let probe_lit = renderer
        .bake_reflection_probe(&mirror_unsh, &probe_spec)
        .unwrap();
    let wall_sh = probe_sh.sample_linear(Vec3::NEG_Z, 0.0)[0];
    let wall_lit = probe_lit.sample_linear(Vec3::NEG_Z, 0.0)[0];
    assert!(
        wall_lit > wall_sh + 0.15,
        "baked probe must capture shadow from point_lights[31] and reset cleanly to 0 shadows (lit={wall_lit:.4}, sh={wall_sh:.4})"
    );
}
