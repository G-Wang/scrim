use super::frustum::Frustum;
use super::*;
use crate::ir::{
    Camera, DirectionalLight, Environment, Frame, Instance, Material, Primitive, SkinInfluenceData,
    SkinPaletteData,
};
use crate::mesh::{Aabb, SkinInfluence, build_cube};
use crate::multiview::{
    InstanceSelection, MultiviewCapture, MultiviewConfig, ViewCamera, ViewSpec,
};
use scrim_core::glam::{Mat4, Vec3};

fn frustum_test_renderer(width: u32, height: u32) -> Renderer {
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

fn base_frame() -> Frame {
    Frame {
        camera: Camera {
            eye: Vec3::new(0.0, 2.0, 6.0),
            target: Vec3::ZERO,
            up: Vec3::Y,
            fov_y_deg: 45.0,
            near: 0.5,
            far: 40.0,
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
            shadow_bias: None,
            shadow_cascade: None,
            light_filter: None,
        },
        ..Frame::default()
    }
}

fn aabb_centered(center: Vec3, half: Vec3) -> Aabb {
    Aabb {
        min: center - half,
        max: center + half,
    }
}

#[test]
fn frustum_planes_enforce_webgpu_z_zero_to_one_and_fail_open() {
    let cam = Camera {
        eye: Vec3::new(0.0, 0.0, 0.0),
        target: Vec3::new(0.0, 0.0, -10.0),
        up: Vec3::Y,
        fov_y_deg: 90.0,
        near: 2.0,
        far: 20.0,
    };
    let vp = cam.view_projection(100, 100);
    let frustum = Frustum::from_view_proj(vp).expect("valid frustum");

    // Clearly inside (z = -5 is between near=2 and far=20).
    assert!(frustum.intersects_aabb(aabb_centered(Vec3::new(0.0, 0.0, -5.0), Vec3::splat(0.5))));

    // Strictly behind eye (z = +5).
    assert!(!frustum.intersects_aabb(aabb_centered(Vec3::new(0.0, 0.0, 5.0), Vec3::splat(0.5))));

    // CRITICAL WebGPU z in [0, 1] check: between eye (0) and near (2.0) at z = -1.0 with half=0.4
    // (spans z in [-1.4, -0.6], strictly in front of eye yet strictly before near=2.0).
    // An OpenGL `r3 + r2` near plane would wrongly accept this; WebGPU `r2` MUST cull it.
    assert!(!frustum.intersects_aabb(aabb_centered(Vec3::new(0.0, 0.0, -1.0), Vec3::splat(0.4))));

    // Straddling near plane (z in [-2.5, -1.5]): MUST be kept.
    assert!(frustum.intersects_aabb(aabb_centered(Vec3::new(0.0, 0.0, -2.0), Vec3::splat(0.5))));

    // Strictly beyond far plane (z = -25, half = 1 -> z in [-26, -24] beyond far = 20).
    assert!(!frustum.intersects_aabb(aabb_centered(Vec3::new(0.0, 0.0, -25.0), Vec3::splat(1.0))));

    // Straddling far plane (z in [-21, -19]): MUST be kept.
    assert!(frustum.intersects_aabb(aabb_centered(Vec3::new(0.0, 0.0, -20.0), Vec3::splat(1.0))));

    // Left/Right/Bottom/Top: at z = -5 with 90 deg FOV & aspect 1, visible x,y in [-5, +5].
    assert!(!frustum.intersects_aabb(aabb_centered(Vec3::new(7.0, 0.0, -5.0), Vec3::splat(0.5))));
    assert!(!frustum.intersects_aabb(aabb_centered(Vec3::new(-7.0, 0.0, -5.0), Vec3::splat(0.5))));
    assert!(!frustum.intersects_aabb(aabb_centered(Vec3::new(0.0, 7.0, -5.0), Vec3::splat(0.5))));
    assert!(!frustum.intersects_aabb(aabb_centered(Vec3::new(0.0, -7.0, -5.0), Vec3::splat(0.5))));
    // Grazing the right plane at x = 5.0: MUST be kept.
    assert!(frustum.intersects_aabb(aabb_centered(Vec3::new(5.5, 0.0, -5.0), Vec3::splat(0.5))));

    // Camera strictly inside a large room box extending past near: MUST be kept.
    assert!(frustum.intersects_aabb(aabb_centered(Vec3::ZERO, Vec3::splat(10.0))));

    // Zero-volume AABB on the frustum interior / boundary: MUST be kept.
    assert!(frustum.intersects_aabb(Aabb {
        min: Vec3::new(0.0, 0.0, -5.0),
        max: Vec3::new(0.0, 0.0, -5.0),
    }));

    // Non-finite view_proj fails open (returns None).
    assert!(Frustum::from_view_proj(Mat4::from_cols_array(&[f32::NAN; 16])).is_none());

    // Three-way classify_aabb checks (Inside / Intersecting / Outside + fail-open).
    use super::frustum::CullClass;
    // Strictly inside frustum (z = -8, half = 0.5 well away from near=2, far=20, and ±8 sides).
    assert_eq!(
        frustum.classify_aabb(aabb_centered(Vec3::new(0.0, 0.0, -8.0), Vec3::splat(0.5))),
        CullClass::Inside
    );
    // Straddling near, far, right, and grazing right -> Intersecting (never Outside or Inside).
    assert_eq!(
        frustum.classify_aabb(aabb_centered(Vec3::new(0.0, 0.0, -2.0), Vec3::splat(0.5))),
        CullClass::Intersecting
    );
    assert_eq!(
        frustum.classify_aabb(aabb_centered(Vec3::new(0.0, 0.0, -20.0), Vec3::splat(1.0))),
        CullClass::Intersecting
    );
    assert_eq!(
        frustum.classify_aabb(aabb_centered(Vec3::new(5.0, 0.0, -5.0), Vec3::splat(0.5))),
        CullClass::Intersecting
    );
    assert_eq!(
        frustum.classify_aabb(aabb_centered(Vec3::new(5.5, 0.0, -5.0), Vec3::splat(0.5))),
        CullClass::Intersecting
    );
    // Strictly outside (WebGPU near z in (0, near), beyond far, and lateral).
    assert_eq!(
        frustum.classify_aabb(aabb_centered(Vec3::new(0.0, 0.0, -1.0), Vec3::splat(0.4))),
        CullClass::Outside
    );
    assert_eq!(
        frustum.classify_aabb(aabb_centered(Vec3::new(0.0, 0.0, -25.0), Vec3::splat(1.0))),
        CullClass::Outside
    );
    assert_eq!(
        frustum.classify_aabb(aabb_centered(Vec3::new(7.0, 0.0, -5.0), Vec3::splat(0.5))),
        CullClass::Outside
    );
    // Non-finite and inverted AABBs fail open as Intersecting (and intersects_aabb == true).
    let nan_aabb = Aabb {
        min: Vec3::new(f32::NAN, 0.0, -5.0),
        max: Vec3::new(1.0, 1.0, -4.0),
    };
    let inv_aabb = Aabb {
        min: Vec3::new(10.0, 0.0, -5.0),
        max: Vec3::new(5.0, 1.0, -4.0),
    };
    assert_eq!(frustum.classify_aabb(nan_aabb), CullClass::Intersecting);
    assert!(frustum.intersects_aabb(nan_aabb));
    assert_eq!(frustum.classify_aabb(inv_aabb), CullClass::Intersecting);
    assert!(frustum.intersects_aabb(inv_aabb));
}

#[test]
fn off_camera_geometry_culls_per_view_with_zero_pixel_diff_and_preserved_shadows() {
    let mut renderer = frustum_test_renderer(96, 72);
    let cube = Primitive::cube(0.5, 0.5, 0.5);
    let mat_visible = Material::matte(0.85, 0.25, 0.2, 0.6);
    let mat_hidden = Material::matte(0.2, 0.75, 0.3, 0.6);

    // 1. Flagship #72 repro: 1 visible cube at origin + 1,024 off-camera cubes at X = 96..104.
    //    Use fixed shadow bounds around the origin so the shadow map covers only the visible cube
    //    identically between the 1-cube baseline and the 1,025-cube scene.
    let fixed_bounds = Aabb {
        min: Vec3::new(-4.0, -2.0, -4.0),
        max: Vec3::new(4.0, 4.0, 4.0),
    };
    let mut baseline = base_frame();
    baseline.sun = baseline.sun.with_shadow_bounds(fixed_bounds);
    baseline.instances.push(Instance::new(
        1,
        "hero",
        cube.clone(),
        Vec3::ZERO,
        mat_visible,
    ));
    let baseline_img = renderer.render(&baseline).unwrap();

    let mut crowded = baseline.clone();
    for i in 0..1024u64 {
        let row = (i / 32) as f32;
        let col = (i % 32) as f32;
        crowded.instances.push(Instance::new(
            i + 2,
            format!("offscreen_{i}"),
            // Alternate primitives distinct from hero so without culling this takes 1,025 draws.
            if i % 2 == 0 {
                Primitive::cube(0.25, 0.25, 0.25)
            } else {
                Primitive::Sphere {
                    radius: 0.2,
                    segments: 8,
                    rings: 6,
                }
            },
            Vec3::new(96.0 + col * 0.25, 0.0, row * 0.25 - 4.0),
            mat_hidden,
        ));
    }

    let crowded_img = renderer.render(&crowded).unwrap();
    let st = renderer.last_render_stats().unwrap().clone();
    assert_eq!(st.instance_count, 1025);
    assert_eq!(st.main_draws, 1, "off-camera instances must be culled");
    assert_eq!(st.opaque_draws, 1);
    assert_eq!(st.translucent_draws, 0);
    assert_eq!(st.per_view[0].visible_instances, 1);
    assert_eq!(st.per_view[0].culled_instances, 1024);
    assert_eq!(
        st.shadow_draws, 1025,
        "Pass 0 shadows must stay unculled across the full instance slice"
    );
    assert_eq!(crowded_img.rgba(), baseline_img.rgba());

    // Host render_to_view parity: identical stats and 0 changed pixels.
    let (target_tex, target_view) = post_fx_tests::make_target(
        &renderer.device,
        renderer.target_format,
        renderer.cfg.width,
        renderer.cfg.height,
    );
    renderer
        .render_to_view(
            &crowded,
            &target_view,
            renderer.cfg.width,
            renderer.cfg.height,
        )
        .unwrap();
    let host_st = renderer.last_render_stats().unwrap().clone();
    assert_eq!(host_st.main_draws, 1);
    assert_eq!(host_st.per_view[0].visible_instances, 1);
    assert_eq!(host_st.per_view[0].culled_instances, 1024);
    let host_img = renderer
        .readback(
            renderer.device.create_command_encoder(&Default::default()),
            &target_tex,
        )
        .unwrap();
    assert_eq!(host_img.rgba(), baseline_img.rgba());

    // 2. Behind-eye / off-camera shadow caster still casts a real shadow onto a visible floor.
    let mut shadow_scene = base_frame();
    shadow_scene.camera = Camera {
        eye: Vec3::new(0.0, 2.0, 2.5),
        target: Vec3::new(0.0, 0.0, -3.0),
        up: Vec3::Y,
        fov_y_deg: 45.0,
        near: 0.5,
        far: 40.0,
    };
    // Sun shines from +Z/+Y toward -Z/-Y so a tall pillar behind the camera at z = +5 casts
    // a long shadow forward onto the floor around z = -1..+1.
    shadow_scene.sun.direction = Vec3::new(0.0, -0.5, -1.0).normalize();
    shadow_scene.sun = shadow_scene.sun.with_shadow_bounds(Aabb {
        min: Vec3::new(-6.0, -1.0, -6.0),
        max: Vec3::new(6.0, 6.0, 8.0),
    });
    shadow_scene.instances.push(Instance::new(
        1,
        "floor",
        Primitive::plane(6.0, 6.0),
        Vec3::ZERO,
        Material::matte(0.85, 0.85, 0.85, 0.9),
    ));
    let unshadowed = renderer.render(&shadow_scene).unwrap();
    shadow_scene.instances.push(Instance::new(
        2,
        "behind_eye_pillar",
        Primitive::cube(1.2, 2.5, 0.5),
        Vec3::new(0.0, 2.5, 4.5), // strictly behind eye at z = 2.5
        Material::matte(0.5, 0.5, 0.5, 0.8),
    ));
    let shadowed = renderer.render(&shadow_scene).unwrap();
    let st_sh = renderer.last_render_stats().unwrap().clone();
    assert_eq!(st_sh.per_view[0].visible_instances, 1);
    assert_eq!(st_sh.per_view[0].culled_instances, 1);
    assert_eq!(st_sh.main_draws, 1);
    assert_eq!(st_sh.shadow_draws, 2);
    assert_ne!(
        shadowed.rgba(),
        unshadowed.rgba(),
        "behind-eye caster must still shadow the visible floor"
    );
}

#[test]
fn frustum_culling_handles_multiview_skinned_translucent_interleaved_and_validation() {
    let mut renderer = frustum_test_renderer(64, 64);

    // 1. Opposite cameras in MultiviewCapture cull independently in a single frame.
    let mut opp = base_frame();
    opp.sun.casts_shadow = false;
    opp.instances.push(Instance::new(
        1,
        "north_red",
        Primitive::cube(0.7, 0.7, 0.7),
        Vec3::new(0.0, 0.0, -6.0),
        Material::matte(0.9, 0.1, 0.1, 0.6),
    ));
    opp.instances.push(Instance::new(
        2,
        "south_blue",
        Primitive::cube(0.7, 0.7, 0.7),
        Vec3::new(0.0, 0.0, 6.0),
        Material::matte(0.1, 0.2, 0.9, 0.6),
    ));
    let cam_north = Camera {
        eye: Vec3::ZERO,
        target: Vec3::new(0.0, 0.0, -6.0),
        up: Vec3::Y,
        fov_y_deg: 45.0,
        near: 0.5,
        far: 30.0,
    };
    let cam_south = Camera {
        eye: Vec3::ZERO,
        target: Vec3::new(0.0, 0.0, 6.0),
        up: Vec3::Y,
        fov_y_deg: 45.0,
        near: 0.5,
        far: 30.0,
    };
    let mut mv = MultiviewCapture::new(MultiviewConfig {
        selection: InstanceSelection::Ids(vec![1, 2]),
        isolate: false,
        views: vec![
            ViewSpec {
                name: "north".into(),
                camera: ViewCamera::Absolute(cam_north.clone()),
            },
            ViewSpec {
                name: "south".into(),
                camera: ViewCamera::Absolute(cam_south.clone()),
            },
        ],
        width: 64,
        height: 64,
        max_ticks: 1,
        cols: 2,
        pad: 0,
    })
    .unwrap();
    mv.capture_frame(&mut renderer, &opp).unwrap();
    let mv_st = renderer.last_render_stats().unwrap().clone();
    assert_eq!(mv_st.views, 2);
    assert_eq!(mv_st.per_view[0].visible_instances, 1);
    assert_eq!(mv_st.per_view[0].culled_instances, 1);
    assert_eq!(mv_st.per_view[0].main_draws, 1);
    assert_eq!(mv_st.per_view[1].visible_instances, 1);
    assert_eq!(mv_st.per_view[1].culled_instances, 1);
    assert_eq!(mv_st.per_view[1].main_draws, 1);
    let out = mv.finish().unwrap();

    let mut single_n = opp.clone();
    single_n.camera = cam_north;
    let mut single_s = opp.clone();
    single_s.camera = cam_south;
    let ref_n = renderer.render(&single_n).unwrap();
    let ref_s = renderer.render(&single_s).unwrap();
    assert_eq!(out.images[0].rgba(), ref_n.rgba());
    assert_eq!(out.images[1].rgba(), ref_s.rgba());
    assert_ne!(ref_n.rgba(), ref_s.rgba());

    // 2. Skinned mesh uses POSED bounds (never bind-pose AABB):
    //    bind pose is placed off-camera at x = +25, but skin palette translates vertices by -25
    //    right into view at the origin -> MUST NOT be culled!
    let mut sk = base_frame();
    sk.sun.casts_shadow = false;
    let cube = build_cube(Vec3::splat(0.75));
    let vcount = cube.vertices.len();
    sk.custom_meshes.insert("rig".into(), cube);
    sk.skin_influences.insert(
        "rig".into(),
        SkinInfluenceData::new(vec![SkinInfluence::rigid(0); vcount]).unwrap(),
    );
    sk.skin_palettes.insert(
        1,
        SkinPaletteData::new(vec![
            Mat4::from_translation(Vec3::new(-25.0, 0.0, 0.0)).to_cols_array(),
        ])
        .unwrap(),
    );
    sk.instances.push(
        Instance::new(
            1,
            "rigged",
            Primitive::Custom("rig".into()),
            Vec3::new(25.0, 0.0, 0.0),
            Material::matte(0.9, 0.3, 0.2, 0.6),
        )
        .with_skin_palette(1),
    );
    let sky_only = renderer.render(&base_frame()).unwrap();
    let sk_visible = renderer.render(&sk).unwrap();
    let st_sk = renderer.last_render_stats().unwrap().clone();
    assert_eq!(st_sk.per_view[0].visible_instances, 1);
    assert_eq!(st_sk.per_view[0].culled_instances, 0);
    assert_ne!(
        sk_visible.rgba(),
        sky_only.rgba(),
        "posed skinned mesh swung into view must render"
    );

    // Conversely, bind pose at origin moved off-camera by skin palette -> cleanly culled!
    let mut sk_away = sk.clone();
    sk_away.instances[0].position = Vec3::ZERO;
    sk_away.skin_palettes.insert(
        1,
        SkinPaletteData::new(vec![
            Mat4::from_translation(Vec3::new(40.0, 0.0, 0.0)).to_cols_array(),
        ])
        .unwrap(),
    );
    let sk_culled = renderer.render(&sk_away).unwrap();
    let st_sk_away = renderer.last_render_stats().unwrap().clone();
    assert_eq!(st_sk_away.per_view[0].visible_instances, 0);
    assert_eq!(st_sk_away.per_view[0].culled_instances, 1);
    assert_eq!(st_sk_away.main_draws, 0);
    assert_eq!(sk_culled.rgba(), sky_only.rgba());

    // 3. Interleaved visible + culled identical opaque runs AND translucent culling preserve exact pixels.
    let glass = Material {
        albedo: [0.2, 0.8, 0.9, 0.45],
        ..Default::default()
    };
    let mut interleaved = base_frame();
    interleaved.sun.casts_shadow = false;
    let box_mesh = Primitive::cube(0.4, 0.4, 0.4);
    let mat_op = Material::matte(0.7, 0.5, 0.2, 0.6);
    interleaved.instances.push(Instance::new(
        1,
        "v1",
        box_mesh.clone(),
        Vec3::new(-0.9, 0.0, 0.0),
        mat_op,
    ));
    interleaved.instances.push(Instance::new(
        2,
        "hidden_gap",
        box_mesh.clone(),
        Vec3::new(60.0, 0.0, 0.0),
        mat_op,
    ));
    interleaved.instances.push(Instance::new(
        3,
        "v2",
        box_mesh.clone(),
        Vec3::new(0.9, 0.0, 0.0),
        mat_op,
    ));
    interleaved.instances.push(Instance::new(
        4,
        "glass_visible",
        box_mesh.clone(),
        Vec3::new(0.0, 0.0, 1.0),
        glass,
    ));
    interleaved.instances.push(Instance::new(
        5,
        "glass_hidden",
        box_mesh,
        Vec3::new(-60.0, 0.0, 0.0),
        glass,
    ));
    let img_interleaved = renderer.render(&interleaved).unwrap();
    let st_int = renderer.last_render_stats().unwrap().clone();
    assert_eq!(st_int.per_view[0].visible_instances, 3);
    assert_eq!(st_int.per_view[0].culled_instances, 2);
    // Gap-split between slot 0 and slot 2 yields 2 opaque draws + 1 visible translucent draw.
    assert_eq!(st_int.opaque_draws, 2);
    assert_eq!(st_int.translucent_draws, 1);

    let mut only_vis = interleaved.clone();
    only_vis
        .instances
        .retain(|i| i.id == 1 || i.id == 3 || i.id == 4);
    let img_only_vis = renderer.render(&only_vis).unwrap();
    assert_eq!(img_interleaved.rgba(), img_only_vis.rgba());

    // 4. Camera-enclosing room + near-plane straddler are never culled.
    let mut close = base_frame();
    close.sun.casts_shadow = false;
    close.instances.push(Instance::new(
        1,
        "room",
        Primitive::cube(12.0, 12.0, 12.0),
        close.camera.eye,
        mat_op,
    ));
    let forward = (close.camera.target - close.camera.eye).normalize();
    close.instances.push(Instance::new(
        2,
        "straddler",
        Primitive::cube(0.4, 0.4, 0.4),
        close.camera.eye + forward * close.camera.near,
        mat_op,
    ));
    renderer.render(&close).unwrap();
    let st_close = renderer.last_render_stats().unwrap();
    assert_eq!(st_close.per_view[0].visible_instances, 2);
    assert_eq!(st_close.per_view[0].culled_instances, 0);

    // 5. Validation still runs on the full instance slice: an off-camera invalid instance MUST fail.
    let mut bad_hidden = base_frame();
    bad_hidden.instances.push(Instance::new(
        99,
        "missing_hidden",
        Primitive::Custom("nonexistent_offscreen".into()),
        Vec3::new(100.0, 0.0, 0.0),
        Material::default(),
    ));
    assert_eq!(renderer.render(&bad_hidden).unwrap_err().code, "E-RENDER");

    // 6. Overflowing non-shadow-casting instance fails open (stays visible) when a valid caster
    //    exists, but still fails with E-RENDER when no shadow caster exists (all-instance fallback).
    let mut wide_inst = Instance::new(
        2,
        "wide_non_caster",
        Primitive::cube(2.0, 2.0, 2.0),
        Vec3::ZERO,
        Material::default(),
    );
    wide_inst.scale.x = f32::MAX;
    wide_inst.cast_shadow = false;

    let mut with_caster = base_frame();
    with_caster.instances.push(Instance::new(
        1,
        "valid_caster",
        Primitive::cube(0.5, 0.5, 0.5),
        Vec3::ZERO,
        mat_op,
    ));
    with_caster.instances.push(wide_inst.clone());
    renderer.render(&with_caster).unwrap();
    let st_wide = renderer.last_render_stats().unwrap();
    assert_eq!(st_wide.per_view[0].visible_instances, 2);
    assert_eq!(st_wide.per_view[0].culled_instances, 0);

    let mut no_caster = base_frame();
    no_caster.instances.push(wide_inst);
    assert_eq!(renderer.render(&no_caster).unwrap_err().code, "E-RENDER");

    // 7. Backward-compatible ViewRenderStats deserialization when visible/culled fields are omitted.
    let legacy: ViewRenderStats = serde_json::from_str(
        r#"{"instance_count":5,"main_draws":2,"opaque_draws":2,"translucent_draws":0,"shadow_draws":2}"#,
    )
    .unwrap();
    assert_eq!(legacy.instance_count, 5);
    assert_eq!(legacy.visible_instances, 0);
    assert_eq!(legacy.culled_instances, 0);
    assert_eq!(legacy.main_draws, 2);
}

#[test]
fn issue_354_parallel_prepared_frame_matches_serial_frustum_culling_and_render() {
    use crate::ir::{
        MIN_PARALLEL_SKIN_VERTICES, OwnedPreparedFrame, PreparedFrame, PreparedMesh,
        SkinInfluenceData, SkinPaletteData,
    };
    use crate::mesh::{MeshData, SkinInfluence, Vertex};

    let mut renderer = frustum_test_renderer(96, 72);

    // Build a 6,000-vertex skinned patch (>= 32,768 cumulative vertices across 8 distinct pairs).
    let n_verts = 6_000usize;
    let mut vertices = Vec::with_capacity(n_verts);
    let mut indices = Vec::with_capacity((n_verts - 2) * 3);
    let mut influences = Vec::with_capacity(n_verts);
    for k in 0..n_verts {
        let u = (k % 100) as f32 / 99.0 - 0.5;
        let v = (k / 100) as f32 / 59.0 - 0.5;
        vertices.push(Vertex::new(
            [u, v, 0.0],
            [0.0, 0.0, 1.0],
            [u + 0.5, v + 0.5],
        ));
        if k + 2 < n_verts {
            indices.extend_from_slice(&[k as u32, (k + 1) as u32, (k + 2) as u32]);
        }
        influences.push(SkinInfluence::from_two(0, 0.7, 1, 0.3).unwrap());
    }
    let prepared_mesh = PreparedMesh::new(MeshData { vertices, indices }).unwrap();
    let skin_inf = SkinInfluenceData::new(influences).unwrap();

    let translate_mat = |tx: f32, ty: f32, tz: f32| -> [f32; 16] {
        [
            1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, tx, ty, tz, 1.0,
        ]
    };

    let mut frame = base_frame();
    frame.prepared_meshes.insert("sheet".into(), prepared_mesh);
    frame.skin_influences.insert("sheet".into(), skin_inf);

    // 8 distinct palettes: 4 keep geometry in-frustum (including one whose bind origin is
    // far off-screen at x=40 but whose skin palette pulls it back to x=0!), and 4 push
    // geometry out of the frustum (behind/far-left/far-right/above the camera).
    let shifts = [
        (0.0_f32, 0.0_f32, 0.0_f32),
        (-1.2, 0.3, -1.0),
        (1.2, -0.3, -1.5),
        (-40.0, 0.0, 0.0), // paired with instance at x=+40 -> pulled INTO frustum by skin!
        (-30.0, 0.0, 0.0), // pushed OUT of frustum (-X)
        (30.0, 0.0, 0.0),  // pushed OUT of frustum (+X)
        (0.0, 0.0, 20.0),  // pushed BEHIND camera (+Z)
        (0.0, 25.0, 0.0),  // pushed ABOVE frustum (+Y)
    ];
    for (idx, &(tx, ty, tz)) in shifts.iter().enumerate() {
        let pkey = (idx + 1) as u64;
        frame.skin_palettes.insert(
            pkey,
            SkinPaletteData::new(vec![
                translate_mat(tx, ty, tz),
                translate_mat(tx, ty + 0.05, tz),
            ])
            .unwrap(),
        );
        let pos = if idx == 3 {
            Vec3::new(40.0, 0.0, -0.5)
        } else {
            Vec3::new(0.0, 0.0, -0.2 * idx as f32)
        };
        let mut inst = Instance::new(
            pkey,
            format!("skinned_{idx}"),
            Primitive::Custom("sheet".into()),
            pos,
            Material::matte_srgb(0.2 + 0.1 * idx as f32, 0.6, 0.3, 0.4),
        );
        inst.skin_palette = Some(pkey);
        frame.instances.push(inst);
    }

    let serial = PreparedFrame::prepare(&frame).unwrap();
    let parallel = PreparedFrame::prepare_with_workers(&frame, 4).unwrap();
    let owned_par = OwnedPreparedFrame::prepare_with_workers(frame.clone(), 4).unwrap();

    assert_eq!(serial.skin_stats().distinct_posed_pairs, 8);
    assert!(serial.skin_stats().posed_vertices_walked >= MIN_PARALLEL_SKIN_VERTICES);
    assert_eq!(parallel.skin_stats(), serial.skin_stats());
    assert_eq!(owned_par.skin_stats(), serial.skin_stats());
    assert_eq!(parallel.ir_hash(), serial.ir_hash());

    // Warm up GPU mesh/pipeline caches so serial, parallel, and owned renders compare identical warm stats.
    let _ = renderer.render_prepared(&serial).unwrap();
    let img_serial = renderer.render_prepared(&serial).unwrap();
    let stats_serial = renderer.last_render_stats().unwrap().clone();
    let img_parallel = renderer.render_prepared(&parallel).unwrap();
    let stats_parallel = renderer.last_render_stats().unwrap().clone();
    let img_owned = renderer.render_prepared(&owned_par.as_prepared()).unwrap();
    let stats_owned = renderer.last_render_stats().unwrap().clone();

    assert_eq!(stats_serial.per_view[0].visible_instances, 4);
    assert_eq!(stats_serial.per_view[0].culled_instances, 4);
    assert_eq!(stats_parallel, stats_serial);
    assert_eq!(stats_owned, stats_serial);
    assert_eq!(img_parallel.rgba(), img_serial.rgba());
    assert_eq!(img_owned.rgba(), img_serial.rgba());
}
