use super::*;
use crate::ir::{
    Camera, DirectionalLight, Environment, Frame, Instance, Material, PlanarReflectionConfig,
    PointLight, PostFxConfig, PreparedFrame, Primitive, SkinInfluenceData, SkinPaletteData,
    TextureData,
};
use crate::mesh::{SkinInfluence, build_cube};
use crate::multiview::{
    InstanceSelection, MultiviewCapture, MultiviewConfig, ViewCamera, ViewSpec,
};
use scrim_core::glam::{Mat4, Vec3};

fn test_renderer(width: u32, height: u32) -> Renderer {
    Renderer::new(RenderConfig {
        width,
        height,
        shadow_size: MIN_SHADOW_SIZE,
        backend: if cfg!(target_os = "macos") {
            BackendPref::Auto
        } else {
            BackendPref::Software
        },
    })
    .unwrap()
}

fn mean_rgb(img: &RenderedImage, x0: u32, y0: u32, x1: u32, y1: u32) -> [f32; 3] {
    let rgba = img.rgba();
    let w = img.width();
    let mut sum = [0.0f64; 3];
    let mut n = 0.0f64;
    for y in y0..y1 {
        for x in x0..x1 {
            let idx = ((y * w + x) * 4) as usize;
            sum[0] += f64::from(rgba[idx]);
            sum[1] += f64::from(rgba[idx + 1]);
            sum[2] += f64::from(rgba[idx + 2]);
            n += 1.0;
        }
    }
    [
        (sum[0] / n) as f32,
        (sum[1] / n) as f32,
        (sum[2] / n) as f32,
    ]
}

fn dark_environment() -> Environment {
    Environment {
        sky_top: [0.01, 0.015, 0.025],
        sky_horizon: [0.015, 0.02, 0.03],
        ground_color: [0.01, 0.01, 0.015],
        ambient_intensity: 0.2,
        fog_color: [0.01, 0.015, 0.02],
        fog_density: 0.0,
        transparent_background: false,
    }
}

#[test]
fn planar_reflection_ir_validation_serde_hash_and_math() {
    let default_cfg = PlanarReflectionConfig::default();
    assert_eq!(default_cfg.plane_y, 0.0);
    assert_eq!(default_cfg.resolution_scale, 0.5);
    assert_eq!(default_cfg.clip_bias, 0.02);
    assert_eq!(default_cfg.distortion_scale, 0.04);
    default_cfg.validate().unwrap();

    // Serde round-trip & deny_unknown_fields.
    let json = serde_json::to_string(&default_cfg).unwrap();
    let back: PlanarReflectionConfig = serde_json::from_str(&json).unwrap();
    assert_eq!(back, default_cfg);
    assert!(serde_json::from_str::<PlanarReflectionConfig>(r#"{"unknown": 1.0}"#).is_err());

    // Reject out-of-range / non-finite config and material fields.
    for bad in [
        PlanarReflectionConfig::new(f32::NAN),
        PlanarReflectionConfig::new(0.0).with_resolution_scale(0.1),
        PlanarReflectionConfig::new(0.0).with_resolution_scale(1.5),
        PlanarReflectionConfig::new(0.0).with_clip_bias(-0.01),
        PlanarReflectionConfig::new(0.0).with_clip_bias(2.0),
        PlanarReflectionConfig::new(0.0).with_distortion_scale(-0.01),
        PlanarReflectionConfig::new(0.0).with_distortion_scale(0.8),
    ] {
        assert_eq!(bad.validate().unwrap_err().code, "E-RENDER");
    }
    for bad_strength in [-0.1, 1.01, f32::NAN, f32::INFINITY] {
        let mut f = Frame::default();
        f.instances.push(Instance::new(
            1,
            "water",
            Primitive::plane(4.0, 4.0),
            Vec3::ZERO,
            Material::default().with_reflection_strength(bad_strength),
        ));
        assert_eq!(f.validate().unwrap_err().code, "E-RENDER");
    }

    // Gated ir_hash changes when planar_reflection or reflection_strength is enabled.
    let mut base = Frame::default();
    base.instances.push(Instance::new(
        1,
        "water",
        Primitive::plane(4.0, 4.0),
        Vec3::ZERO,
        Material::default(),
    ));
    let h_base = base.ir_hash().unwrap();

    let mut with_refl = base.clone();
    with_refl.planar_reflection = Some(PlanarReflectionConfig::new(0.0));
    let h_refl = with_refl.ir_hash().unwrap();
    assert_ne!(h_refl, h_base);

    let mut with_strength = with_refl.clone();
    with_strength.instances[0].material.reflection_strength = 0.75;
    let h_strength = with_strength.ir_hash().unwrap();
    assert_ne!(h_strength, h_refl);

    // Reflection matrix properties: involution, det = -1 (diagonal product), plane fixed points.
    let m = planar_reflection::reflection_matrix(1.5);
    assert!((m.x_axis.x * m.y_axis.y * m.z_axis.z + 1.0).abs() < 1e-6);
    let m2 = m * m;
    for (a, b) in m2
        .to_cols_array()
        .iter()
        .zip(Mat4::IDENTITY.to_cols_array().iter())
    {
        assert!((a - b).abs() < 1e-5);
    }
    let on_plane = m.transform_point3(Vec3::new(3.0, 1.5, -2.0));
    assert!((on_plane - Vec3::new(3.0, 1.5, -2.0)).length() < 1e-6);
    let above = m.transform_point3(Vec3::new(3.0, 4.5, -2.0));
    assert!((above - Vec3::new(3.0, -1.5, -2.0)).length() < 1e-6);

    // Degenerate eye-on-plane returns None cleanly.
    let cam_on_plane = Camera {
        eye: Vec3::new(0.0, 1.5, 5.0),
        target: Vec3::new(0.0, 1.5, 0.0),
        up: Vec3::Y,
        fov_y_deg: 45.0,
        near: 0.1,
        far: 100.0,
    };
    let main_vp = cam_on_plane.view_projection(128, 96);
    let dummy_u = build_frame_uniforms(
        &base,
        &cam_on_plane,
        RenderConfig {
            width: 128,
            height: 96,
            shadow_size: MIN_SHADOW_SIZE,
            backend: BackendPref::Software,
        },
        SunShadowProjection::legacy(Mat4::IDENTITY),
        None,
        false,
        [MIN_SHADOW_SIZE, MIN_SHADOW_SIZE],
    );
    assert!(
        planar_reflection::build_mirrored_camera_plan(
            &dummy_u,
            &cam_on_plane,
            PlanarReflectionConfig::new(1.5),
            main_vp,
        )
        .is_none()
    );

    // CPU clip-plane culling rejects strictly submerged AABBs and keeps straddling/above AABBs.
    let submerged = Aabb {
        min: Vec3::new(-1.0, -3.0, -1.0),
        max: Vec3::new(1.0, -0.5, 1.0),
    };
    let straddling = Aabb {
        min: Vec3::new(-1.0, -1.0, -1.0),
        max: Vec3::new(1.0, 1.0, 1.0),
    };
    assert!(planar_reflection::is_culled_by_clip_plane(
        submerged, 0.0, 0.02, 1.0
    ));
    assert!(!planar_reflection::is_culled_by_clip_plane(
        straddling, 0.0, 0.02, 1.0
    ));
    assert!(!planar_reflection::is_culled_by_clip_plane(
        submerged, 0.0, 0.02, -1.0
    ));
}

#[test]
fn planar_reflection_reflects_off_camera_geometry_and_clips_submerged() {
    let mut renderer = test_renderer(128, 96);

    let mut frame = Frame {
        camera: Camera {
            eye: Vec3::new(0.0, 2.2, 5.5),
            target: Vec3::new(0.0, -0.2, 0.0),
            up: Vec3::Y,
            fov_y_deg: 36.0,
            near: 0.1,
            far: 60.0,
        },
        environment: dark_environment(),
        sun: DirectionalLight {
            direction: Vec3::new(-0.3, -1.0, -0.2).normalize(),
            color: [1.0, 1.0, 1.0],
            intensity: 0.4,
            casts_shadow: false,
            shadow_bounds: None,
            shadow_bias: None,
            shadow_cascade: None,
            light_filter: None,
        },
        instances: vec![
            // Reflective smooth dark water plane at y = 0.
            Instance::new(
                1,
                "water",
                Primitive::plane(10.0, 10.0),
                Vec3::new(0.0, 0.0, 0.0),
                Material::matte(0.02, 0.04, 0.07, 0.05).with_reflection_strength(0.95),
            )
            .with_cast_shadow(false),
            // Bright red emissive overhead cube completely ABOVE the main camera frustum!
            Instance::new(
                2,
                "overhead_beacon",
                Primitive::cube(1.8, 0.5, 1.8),
                Vec3::new(0.0, 3.2, -5.0),
                Material::emissive(1.0, 0.05, 0.05, 3.5),
            )
            .with_cast_shadow(false),
            // Fully submerged bright green cube strictly below y = 0 (CPU-culled from Pass 0r)
            // positioned directly in the mirror path of the overhead beacon.
            Instance::new(
                3,
                "submerged_green",
                Primitive::cube(2.0, 0.6, 2.0),
                Vec3::new(0.0, -1.6, -5.0),
                Material::emissive(0.05, 1.0, 0.05, 4.0),
            )
            .with_cast_shadow(false),
            // Partially submerged bright green cube straddling y = 0, centered far below the plane
            // so its top barely reaches y = 0.01 while its bulk extends to y = -2.5 (tests WGSL discard).
            Instance::new(
                4,
                "straddling_submerged_green",
                Primitive::cube(1.4, 1.25, 1.4),
                Vec3::new(-2.4, -1.24, -4.0),
                Material::emissive(0.05, 1.0, 0.05, 4.0),
            )
            .with_cast_shadow(false),
        ],
        ..Frame::default()
    };

    // Confirm the overhead beacon is genuinely off-camera in the main view (not SSR!).
    let projected = frame.project_instances(128, 96).unwrap();
    let overhead_proj = projected.iter().find(|p| p.id == 2).unwrap();
    assert!(
        !overhead_proj.on_screen,
        "overhead beacon must be outside main frustum so reflection proves true off-camera planar pass"
    );

    // 1. Disabled baseline (`planar_reflection = None`): zero reflection passes, dark water.
    let img_off = renderer.render(&frame).unwrap();
    let stats_off = renderer.last_render_stats().unwrap().clone();
    assert_eq!(stats_off.reflection_passes, 0);
    assert_eq!(stats_off.reflection_draws, 0);
    let tele_off = renderer.frame_rendering_telemetry(&frame);
    assert!(!tele_off.planar_reflection_active);
    assert_eq!(tele_off.planar_reflection_width, 0);
    assert_eq!(tele_off.planar_reflection_height, 0);
    let water_off = mean_rgb(&img_off, 52, 48, 76, 68);
    assert!(
        water_off[0] < 35.0,
        "disabled baseline water should be dark, got {water_off:?}"
    );

    // 2. Enabled planar reflection at y = 0.0.
    frame.planar_reflection = Some(PlanarReflectionConfig::new(0.0).with_clip_bias(0.0));
    let img_on = renderer.render(&frame).unwrap();
    let stats_on = renderer.last_render_stats().unwrap().clone();
    assert_eq!(stats_on.reflection_passes, 1);
    assert!(
        stats_on.reflection_draws >= 1,
        "expected reflected overhead geometry draws, got {}",
        stats_on.reflection_draws
    );
    let tele_on = renderer.frame_rendering_telemetry(&frame);
    assert!(tele_on.planar_reflection_active);
    assert_eq!(tele_on.planar_reflection_width, 64);
    assert_eq!(tele_on.planar_reflection_height, 48);
    assert_eq!(tele_on.planar_reflection_fallback_reason, None);

    // Water center must strongly reflect the off-camera red overhead beacon without green leakage.
    let water_on = mean_rgb(&img_on, 52, 48, 76, 68);
    assert!(
        water_on[0] > water_off[0] + 100.0 && water_on[0] > water_on[1] + 100.0,
        "expected strong red off-camera reflection in water center; off={water_off:?}, on={water_on:?}"
    );
    assert!(
        water_on[1] <= water_on[2] + 5.0,
        "submerged green cube must not inject green dominance into planar reflection; got {water_on:?}"
    );

    // Removing the fully submerged green cube (id=3) must produce byte-exact identical pixels,
    // proving zero submerged leakage into the reflection pass.
    let mut no_submerged = frame.clone();
    no_submerged.instances.retain(|i| i.id != 3);
    let img_no_submerged = renderer.render(&no_submerged).unwrap();
    assert_eq!(
        img_on.rgba(),
        img_no_submerged.rgba(),
        "fully submerged geometry below plane_y must produce byte-exact zero contribution"
    );

    // Left patch over straddling submerged green cube (id=4) must NOT bleed bright green from below y=0.
    let left_patch = mean_rgb(&img_on, 16, 48, 36, 72);
    assert!(
        left_patch[1] < 45.0 && left_patch[1] <= left_patch[2] + 10.0,
        "WGSL clip-plane discard must clip submerged portion below y=0; got {left_patch:?}"
    );
}

#[test]
fn planar_reflection_ripples_via_normal_map_and_roughness_attenuation() {
    let mut renderer = test_renderer(128, 96);

    // Build a tilted tangent-space normal map (+X tilt) to simulate a directional wave slope.
    let mut tilted_rgba = Vec::with_capacity(4 * 4 * 4);
    for _ in 0..16 {
        // Tangent-space normal ~(0.7, 0.0, 0.714) encoded to [0..255]: (217, 128, 219, 255)
        tilted_rgba.extend_from_slice(&[235, 128, 195, 255]);
    }
    let normal_tex = TextureData::from_rgba_linear(4, 4, tilted_rgba).unwrap();

    let mut frame = Frame {
        camera: Camera {
            eye: Vec3::new(0.0, 2.2, 5.5),
            target: Vec3::new(0.0, -0.2, 0.0),
            up: Vec3::Y,
            fov_y_deg: 40.0,
            near: 0.1,
            far: 60.0,
        },
        environment: dark_environment(),
        planar_reflection: Some(PlanarReflectionConfig::new(0.0).with_distortion_scale(0.18)),
        instances: vec![
            Instance::new(
                1,
                "water",
                Primitive::plane(10.0, 10.0),
                Vec3::ZERO,
                Material::matte(0.02, 0.03, 0.05, 0.05).with_reflection_strength(1.0),
            )
            .with_cast_shadow(false),
            // Left overhead red bar, right overhead blue bar, meeting sharply at x = 0.
            Instance::new(
                2,
                "left_red",
                Primitive::cube(1.5, 0.5, 2.0),
                Vec3::new(-1.6, 3.0, -1.0),
                Material::emissive(1.0, 0.05, 0.05, 3.5),
            )
            .with_cast_shadow(false),
            Instance::new(
                3,
                "right_blue",
                Primitive::cube(1.5, 0.5, 2.0),
                Vec3::new(1.6, 3.0, -1.0),
                Material::emissive(0.05, 0.05, 1.0, 3.5),
            )
            .with_cast_shadow(false),
        ],
        ..Frame::default()
    };
    frame.textures.insert(10, normal_tex);

    let flat_img = renderer.render(&frame).unwrap();
    let flat_left = mean_rgb(&flat_img, 24, 48, 52, 68);
    let flat_right = mean_rgb(&flat_img, 76, 48, 104, 68);
    assert!(
        flat_left[0] > flat_left[2] + 35.0,
        "left water should reflect red bar, got {flat_left:?}"
    );
    assert!(
        flat_right[2] > flat_right[0] + 35.0,
        "right water should reflect blue bar, got {flat_right:?}"
    );

    // Apply caller-authored normal map -> reflection UVs perturb visibly without hardcoded wave uniforms.
    let mut rippled = frame.clone();
    rippled.instances[0].material = rippled.instances[0].material.with_normal_texture(10, 1.5);
    let rippled_img = renderer.render(&rippled).unwrap();
    assert_ne!(
        flat_img.rgba(),
        rippled_img.rgba(),
        "normal-mapped receiver must visibly distort planar reflection"
    );

    // Rough surface attenuates planar reflection cleanly compared to smooth surface.
    let mut rough = frame.clone();
    rough.instances[0].material.roughness = 0.88;
    let rough_img = renderer.render(&rough).unwrap();
    let rough_left = mean_rgb(&rough_img, 24, 48, 52, 68);
    assert!(
        flat_left[0] > rough_left[0] + 35.0,
        "roughness must attenuate reflection; smooth={flat_left:?}, rough={rough_left:?}"
    );
}

#[test]
fn planar_reflection_works_across_hdr_skinned_point_shadows_host_view_and_multiview() {
    let mut renderer = test_renderer(128, 96);

    // Build a minimal 1-bone skinned cube hovering above the water plane.
    let cube_mesh = build_cube(Vec3::new(1.2, 0.45, 1.2));
    let influences = vec![
        SkinInfluence {
            joints: [0, 0, 0, 0],
            weights: [1.0, 0.0, 0.0, 0.0],
        };
        cube_mesh.vertices.len()
    ];
    let skin_inf = SkinInfluenceData::new(influences).unwrap();
    let skin_pal = SkinPaletteData::new(vec![
        Mat4::from_translation(Vec3::new(0.0, 0.3, 0.0)).to_cols_array(),
    ])
    .unwrap();

    let mut frame = Frame {
        camera: Camera {
            eye: Vec3::new(0.0, 2.2, 5.5),
            target: Vec3::new(0.0, -0.2, 0.0),
            up: Vec3::Y,
            fov_y_deg: 38.0,
            near: 0.1,
            far: 60.0,
        },
        environment: dark_environment(),
        sun: DirectionalLight {
            direction: Vec3::new(-0.3, -1.0, -0.2).normalize(),
            color: [1.0, 0.96, 0.9],
            intensity: 1.5,
            casts_shadow: true,
            shadow_bounds: None,
            shadow_bias: None,
            shadow_cascade: None,
            light_filter: None,
        },
        point_lights: vec![PointLight {
            position: Vec3::new(0.0, 4.5, 1.0),
            color: [1.0, 0.85, 0.7],
            intensity: 12.0,
            range: 14.0,
            casts_shadow: true,
        }],
        post_fx: PostFxConfig {
            hdr_pipeline: true,
            ..PostFxConfig::default()
        },
        planar_reflection: Some(PlanarReflectionConfig::new(0.0)),
        instances: vec![
            Instance::new(
                1,
                "water",
                Primitive::plane(10.0, 10.0),
                Vec3::ZERO,
                Material::matte(0.02, 0.04, 0.07, 0.05).with_reflection_strength(0.95),
            )
            .with_cast_shadow(false),
            Instance::new(
                2,
                "skinned_overhead",
                Primitive::Custom("skinned_beacon".to_string()),
                Vec3::new(0.0, 2.9, -5.0),
                Material::emissive(1.0, 0.15, 0.1, 3.5),
            )
            .with_skin_palette(1),
            Instance::new(
                3,
                "side_blue",
                Primitive::cube(1.6, 0.55, 1.6),
                Vec3::new(3.0, 3.1, -5.0),
                Material::emissive(0.1, 0.25, 1.0, 3.5),
            ),
        ],
        ..Frame::default()
    };
    frame
        .custom_meshes
        .insert("skinned_beacon".to_string(), cube_mesh);
    frame
        .skin_influences
        .insert("skinned_beacon".to_string(), skin_inf);
    frame.skin_palettes.insert(1, skin_pal);

    // 1. render() & render_prepared() byte-exact parity under HDR + skinned + point shadows.
    let img_direct = renderer.render(&frame).unwrap();
    let stats = renderer.last_render_stats().unwrap().clone();
    assert_eq!(stats.reflection_passes, 1);
    assert!(stats.point_shadow_passes > 0);
    assert!(stats.reflection_draws >= 1);

    let prepared = PreparedFrame::prepare(&frame).unwrap();
    let img_prepared = renderer.render_prepared(&prepared).unwrap();
    assert_eq!(img_direct.rgba(), img_prepared.rgba());
    let center = mean_rgb(&img_direct, 52, 48, 76, 68);
    assert!(
        center[0] > center[2] + 30.0,
        "skinned red overhead beacon must reflect in HDR water; got {center:?}"
    );

    // 2. Host render_to_view at a DIFFERENT size (160x120) exercises target resize + bind-group rebuild.
    let host_w = 160u32;
    let host_h = 120u32;
    let host_tex = renderer.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("planar-refl-host-target"),
        size: wgpu::Extent3d {
            width: host_w,
            height: host_h,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: renderer.target_format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let host_view = host_tex.create_view(&wgpu::TextureViewDescriptor::default());
    renderer
        .render_to_view_prepared(&prepared, &host_view, host_w, host_h)
        .unwrap();
    let host_stats = renderer.last_render_stats().unwrap().clone();
    assert_eq!(host_stats.reflection_passes, 1);

    // Read back host_tex and verify byte-exact match against a 160x120 Renderer::render().
    let mut ref_renderer = test_renderer(host_w, host_h);
    let expected_160 = ref_renderer.render(&frame).unwrap();
    let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    let padded_bpr = (host_w * 4).div_ceil(align) * align;
    let readback = renderer.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("host-readback"),
        size: u64::from(padded_bpr) * u64::from(host_h),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut enc = renderer
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    enc.copy_texture_to_buffer(
        host_tex.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &readback,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(padded_bpr),
                rows_per_image: Some(host_h),
            },
        },
        wgpu::Extent3d {
            width: host_w,
            height: host_h,
            depth_or_array_layers: 1,
        },
    );
    renderer.queue.submit([enc.finish()]);
    let slice = readback.slice(..);
    let (tx, rx) = mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |r| {
        let _ = tx.send(r);
    });
    renderer
        .device
        .poll(wgpu::PollType::wait_indefinitely())
        .unwrap();
    rx.recv().unwrap().unwrap();
    let mapped = slice.get_mapped_range().unwrap();
    let mut host_rgba = Vec::with_capacity((host_w * host_h * 4) as usize);
    for row in 0..host_h as usize {
        let start = row * padded_bpr as usize;
        host_rgba.extend_from_slice(&mapped[start..start + (host_w * 4) as usize]);
    }
    drop(mapped);
    readback.unmap();
    assert_eq!(
        host_rgba,
        expected_160.rgba(),
        "render_to_view_prepared at resized dimensions must match Renderer::render byte-for-byte"
    );

    // 3. MultiviewCapture: two cameras produce two distinct per-camera reflections.
    let cam_a = frame.camera.clone();
    let cam_b = Camera {
        eye: Vec3::new(3.0, 2.2, 5.5),
        target: Vec3::new(3.0, -0.2, 0.0),
        up: Vec3::Y,
        fov_y_deg: 38.0,
        near: 0.1,
        far: 60.0,
    };
    let mut mv = MultiviewCapture::new(MultiviewConfig {
        selection: InstanceSelection::Ids(vec![1, 2, 3]),
        isolate: false,
        views: vec![
            ViewSpec {
                name: "red_view".to_string(),
                camera: ViewCamera::Absolute(cam_a),
            },
            ViewSpec {
                name: "blue_view".to_string(),
                camera: ViewCamera::Absolute(cam_b),
            },
        ],
        width: 128,
        height: 96,
        max_ticks: 1,
        cols: 2,
        pad: 0,
    })
    .unwrap();
    mv.capture_frame(&mut renderer, &frame).unwrap();
    assert_eq!(
        renderer.last_render_stats().unwrap().reflection_passes,
        2,
        "multiview must execute one planar reflection pass per camera view"
    );
    let mv_out = mv.finish().unwrap();
    assert_eq!(mv_out.images.len(), 2);
    assert_eq!(mv_out.images[0].rgba(), img_direct.rgba());
    let blue_center = mean_rgb(&mv_out.images[1], 52, 48, 76, 68);
    assert!(
        blue_center[2] > blue_center[0] + 25.0,
        "camera B view must reflect the blue overhead cube independently; got {blue_center:?}"
    );

    // 4. Degenerate eye-on-plane camera skips Pass 0r gracefully without error.
    let mut degen = frame.clone();
    degen.camera.eye.y = 0.0;
    degen.camera.target.y = 0.0;
    let _ = renderer.render(&degen).unwrap();
    assert_eq!(renderer.last_render_stats().unwrap().reflection_passes, 0);
    let degen_tele = renderer.frame_rendering_telemetry(&degen);
    assert!(!degen_tele.planar_reflection_active);
    assert!(degen_tele.planar_reflection_fallback_reason.is_some());

    // 5. Extreme/non-finite camera-plane offsets report inactive + fallback reason 1:1 with Pass 0r.
    let supported = post_fx::HdrCaps {
        supported: true,
        filterable_hdr: true,
        copy_src_hdr: true,
        copy_src_depth: true,
        reason: "",
    };
    let msaa_supported = msaa::MsaaCaps {
        hdr_supported: true,
        hdr_reason: "",
        sdr_supported: true,
        sdr_reason: "",
    };
    let mut overflow_frame = frame.clone();
    overflow_frame.camera.eye.y = 3.0e38;
    overflow_frame.planar_reflection = Some(PlanarReflectionConfig::new(-3.0e38));
    let overflow_tele = compute_frame_rendering_telemetry(
        "Vulkan",
        supported,
        msaa_supported,
        2048,
        128,
        96,
        &overflow_frame,
    );
    assert!(!overflow_tele.planar_reflection_active);
    assert_eq!(overflow_tele.planar_reflection_width, 0);
    assert!(overflow_tele.planar_reflection_fallback_reason.is_some());
    assert!(
        planar_reflection::validate_mirrored_camera(
            &overflow_frame.camera,
            -3.0e38,
            overflow_frame.camera.view_projection(128, 96),
        )
        .is_err()
    );

    let mut nan_frame = frame.clone();
    nan_frame.camera.eye.y = f32::NAN;
    let nan_tele = compute_frame_rendering_telemetry(
        "Vulkan",
        supported,
        msaa_supported,
        2048,
        128,
        96,
        &nan_frame,
    );
    assert!(!nan_tele.planar_reflection_active);
    assert!(nan_tele.planar_reflection_fallback_reason.is_some());
}

#[test]
fn planar_reflection_underwater_plane_point_shadow_order_and_sdr_fog() {
    // 1. Allocate point_shadow_atlas BEFORE planar_reflection on a fresh renderer to verify
    //    `rebuild_shadow_bind_groups` syncs both orderings without read/write hazards.
    let mut renderer = test_renderer(128, 96);
    let mut point_first = Frame {
        camera: Camera {
            eye: Vec3::new(0.0, 2.2, 5.5),
            target: Vec3::new(0.0, -0.2, 0.0),
            up: Vec3::Y,
            fov_y_deg: 38.0,
            near: 0.1,
            far: 60.0,
        },
        environment: Environment {
            fog_density: 0.06,
            ..dark_environment()
        },
        point_lights: vec![PointLight {
            position: Vec3::new(0.0, 3.0, 1.0),
            color: [1.0, 0.9, 0.8],
            intensity: 10.0,
            range: 14.0,
            casts_shadow: true,
        }],
        instances: vec![
            Instance::new(
                1,
                "water",
                Primitive::plane(10.0, 10.0),
                Vec3::ZERO,
                Material::matte(0.02, 0.04, 0.07, 0.05).with_reflection_strength(0.9),
            )
            .with_cast_shadow(false),
            Instance::new(
                2,
                "overhead_red",
                Primitive::cube(1.8, 0.5, 1.8),
                Vec3::new(0.0, 3.2, -5.0),
                Material::emissive(1.0, 0.05, 0.05, 3.5),
            ),
        ],
        ..Frame::default()
    };
    // Frame 0: point shadows active, planar reflection disabled.
    let sdr_fog_off = renderer.render(&point_first).unwrap();
    assert!(renderer.last_render_stats().unwrap().point_shadow_passes > 0);
    assert_eq!(renderer.last_render_stats().unwrap().reflection_passes, 0);

    // Frame 1: enable planar reflection in SDR mode with non-zero fog_density (no double fog).
    point_first.planar_reflection = Some(PlanarReflectionConfig::new(0.0));
    let sdr_fog_on = renderer.render(&point_first).unwrap();
    assert_eq!(renderer.last_render_stats().unwrap().reflection_passes, 1);
    let off_px = mean_rgb(&sdr_fog_off, 52, 48, 76, 68);
    let on_px = mean_rgb(&sdr_fog_on, 52, 48, 76, 68);
    assert!(
        on_px[0] > off_px[0] + 60.0,
        "SDR planar reflection with fog_density > 0 must remain bright and crisp; off={off_px:?}, on={on_px:?}"
    );

    // 2. Underwater / inverted-ceiling camera (`eye.y < plane_y`, `clip_side == -1.0`):
    //    reflects bright blue beacon BELOW the ceiling plane while clipping red cube ABOVE it.
    let ceiling_y = 2.0;
    let mut ceiling_frame = Frame {
        camera: Camera {
            eye: Vec3::new(0.0, 0.0, 5.5),
            target: Vec3::new(0.0, 2.2, 0.0),
            up: Vec3::Y,
            fov_y_deg: 38.0,
            near: 0.1,
            far: 60.0,
        },
        environment: dark_environment(),
        planar_reflection: Some(PlanarReflectionConfig::new(ceiling_y).with_clip_bias(0.0)),
        instances: vec![
            // Downward-facing reflective ceiling plane at y = 2.0 (rotated 180° around X).
            Instance::new(
                1,
                "ceiling_mirror",
                Primitive::plane(10.0, 10.0),
                Vec3::new(0.0, ceiling_y, 0.0),
                Material::matte(0.02, 0.04, 0.07, 0.05).with_reflection_strength(0.95),
            )
            .with_rotation(scrim_math::spatial::quat_from_rotation_x(
                std::f32::consts::PI,
            ))
            .with_cast_shadow(false),
            // Bright blue beacon BELOW ceiling (should reflect, off-camera below main view).
            Instance::new(
                2,
                "below_blue",
                Primitive::cube(1.8, 0.5, 1.8),
                Vec3::new(0.0, -1.2, -5.0),
                Material::emissive(0.05, 0.1, 1.0, 3.5),
            )
            .with_cast_shadow(false),
            // Bright red cube strictly ABOVE ceiling (must be clipped when clip_side == -1.0).
            Instance::new(
                3,
                "above_red_clipped",
                Primitive::cube(2.0, 0.6, 2.0),
                Vec3::new(0.0, 3.6, -5.0),
                Material::emissive(1.0, 0.05, 0.05, 4.0),
            )
            .with_cast_shadow(false),
        ],
        ..Frame::default()
    };
    let under_on = renderer.render(&ceiling_frame).unwrap();
    assert_eq!(renderer.last_render_stats().unwrap().reflection_passes, 1);
    let under_px = mean_rgb(&under_on, 52, 28, 76, 48);
    assert!(
        under_px[2] > under_px[0] + 60.0,
        "underwater/ceiling camera (clip_side=-1) must reflect below-plane blue beacon; got {under_px:?}"
    );
    ceiling_frame.instances.retain(|i| i.id != 3);
    let under_no_above = renderer.render(&ceiling_frame).unwrap();
    assert_eq!(
        under_on.rgba(),
        under_no_above.rgba(),
        "geometry strictly above plane_y must be cleanly culled when camera is below plane_y"
    );
}

fn count_changed_pixels(a: &RenderedImage, b: &RenderedImage) -> usize {
    assert_eq!(a.width(), b.width());
    assert_eq!(a.height(), b.height());
    a.rgba()
        .as_chunks::<4>()
        .0
        .iter()
        .zip(b.rgba().as_chunks::<4>().0.iter())
        .filter(|(pa, pb)| pa != pb)
        .count()
}

fn issue_162_repro_frame(
    camera: Camera,
    planar_reflection: Option<PlanarReflectionConfig>,
) -> Frame {
    let env = Environment {
        fog_density: 0.0,
        ambient_intensity: 0.45,
        ..Environment::default()
    };
    let metallic_mat = Material {
        albedo: [0.88, 0.88, 0.88, 1.0],
        metallic: 1.0,
        roughness: 0.065,
        ..Material::default()
    };
    let receiver_mat = metallic_mat.with_reflection_strength(1.0);
    let panel_mat = Material {
        emissive: [6.0, 0.38, 0.05],
        ..Material::default()
    };

    Frame {
        camera,
        environment: env,
        sun: DirectionalLight {
            direction: Vec3::new(-0.3, -1.0, -0.2).normalize(),
            color: [1.0, 1.0, 1.0],
            intensity: 0.0,
            casts_shadow: false,
            shadow_bounds: None,
            shadow_bias: None,
            shadow_cascade: None,
            light_filter: None,
        },
        post_fx: PostFxConfig {
            hdr_pipeline: true,
            tonemap: crate::ir::TonemapMode::AgX,
            ..PostFxConfig::default()
        },
        planar_reflection,
        instances: vec![
            // Only reflective receiver in the scene: 7 x 0.05 x 6 box centered at (0, -0.05, 18),
            // behind the default camera at z = 4 looking toward z = 0.
            Instance::new(
                1,
                "receiver_behind_cam",
                Primitive::cube(3.5, 0.025, 3.0),
                Vec3::new(0.0, -0.05, 18.0),
                receiver_mat,
            ),
            Instance::new(
                2,
                "metallic_sphere",
                Primitive::sphere(0.8),
                Vec3::new(0.0, 0.8, 0.0),
                metallic_mat,
            ),
            Instance::new(
                3,
                "emissive_panel_near",
                Primitive::cube(0.315, 0.26, 0.0125),
                Vec3::new(1.95, 0.96, -0.25),
                panel_mat,
            ),
            Instance::new(
                4,
                "emissive_panel_far",
                Primitive::cube(0.315, 0.26, 0.0125),
                Vec3::new(1.95, 0.96, 17.75),
                panel_mat,
            ),
        ],
        ..Frame::default()
    }
}

#[test]
fn planar_reflection_skips_pass_when_receiver_culled_and_preserves_multiview_isolation() {
    let cfg = RenderConfig {
        width: 160,
        height: 90,
        shadow_size: MIN_SHADOW_SIZE,
        backend: if cfg!(target_os = "macos") {
            BackendPref::Auto
        } else {
            BackendPref::Software
        },
    };
    let mut renderer = Renderer::new_with_gpu_timestamps(cfg).unwrap();
    renderer.set_timing_enabled(true);

    let refl_cfg = PlanarReflectionConfig::new(0.0)
        .with_resolution_scale(1.0)
        .with_clip_bias(0.01)
        .with_distortion_scale(0.0);

    let cam_behind = Camera {
        eye: Vec3::new(0.0, 1.6, 4.0),
        target: Vec3::new(0.0, 0.8, 0.0),
        up: Vec3::Y,
        fov_y_deg: 51.0,
        near: 0.02,
        far: 100.0,
    };
    let cam_in_view = Camera {
        eye: Vec3::new(0.0, 1.6, 22.0),
        target: Vec3::new(0.0, 0.8, 18.0),
        up: Vec3::Y,
        fov_y_deg: 51.0,
        near: 0.02,
        far: 100.0,
    };

    // 1. Receiver behind camera: Pass 0r is skipped completely and output matches `None` byte-for-byte.
    let behind_off = issue_162_repro_frame(cam_behind.clone(), None);
    let behind_on = issue_162_repro_frame(cam_behind.clone(), Some(refl_cfg));
    let img_behind_off = renderer.render(&behind_off).unwrap();
    let img_behind_on = renderer.render(&behind_on).unwrap();
    let stats_behind = renderer.last_render_stats().unwrap().clone();
    assert_eq!(stats_behind.per_view[0].culled_instances, 2);
    assert_eq!(stats_behind.per_view[0].visible_instances, 2);
    assert_eq!(stats_behind.reflection_passes, 0);
    assert_eq!(stats_behind.reflection_draws, 0);
    assert_eq!(stats_behind.per_view[0].reflection_draws, 0);
    assert_eq!(
        count_changed_pixels(&img_behind_off, &img_behind_on),
        0,
        "behind-camera receiver must match planar_reflection=None with zero changed pixels"
    );
    if renderer.gpu_timestamps_supported() {
        let gpu = timing_tests::completed_gpu(&mut renderer, 0);
        assert!(
            !gpu.passes
                .iter()
                .any(|p| p.pass_name == "planar_reflection"),
            "skipped planar pass must not record a planar_reflection GPU timestamp span: {:?}",
            gpu.passes
        );
    }

    // 2. Receiver in view: Pass 0r runs, draws reflected casters, and visibly reflects them.
    let in_view_off = issue_162_repro_frame(cam_in_view.clone(), None);
    let in_view_on = issue_162_repro_frame(cam_in_view.clone(), Some(refl_cfg));
    let img_in_view_off = renderer.render(&in_view_off).unwrap();
    let img_in_view_on = renderer.render(&in_view_on).unwrap();
    let stats_in_view = renderer.last_render_stats().unwrap().clone();
    assert_eq!(stats_in_view.per_view[0].culled_instances, 0);
    assert_eq!(stats_in_view.reflection_passes, 1);
    assert!(
        stats_in_view.reflection_draws >= 2,
        "expected reflected casters when receiver is visible, got {}",
        stats_in_view.reflection_draws
    );
    assert_eq!(
        stats_in_view.per_view[0].reflection_draws,
        stats_in_view.reflection_draws
    );
    let changed_in_view = count_changed_pixels(&img_in_view_off, &img_in_view_on);
    assert!(
        changed_in_view > 500,
        "visible reflective receiver must reflect casters, changed={changed_in_view}"
    );
    if renderer.gpu_timestamps_supported() {
        let gpu = timing_tests::completed_gpu(&mut renderer, 0);
        assert!(
            gpu.passes
                .iter()
                .any(|p| p.pass_name == "planar_reflection" && p.view_index == 0),
            "visible receiver view must record a planar_reflection GPU timestamp span: {:?}",
            gpu.passes
        );
    }

    // 3. Re-render behind-camera right after in-view to confirm zero stale texture bleed across frames.
    let img_behind_after = renderer.render(&behind_on).unwrap();
    assert_eq!(renderer.last_render_stats().unwrap().reflection_passes, 0);
    assert_eq!(
        img_behind_after.rgba(),
        img_behind_off.rgba(),
        "skipped view after an active planar pass must not bleed stale reflection data"
    );

    // 4. MultiviewCapture `[in_view, behind_camera]`: exactly 1 reflection pass, zero bleed on view 1.
    let mut mv_a = MultiviewCapture::new(MultiviewConfig {
        selection: InstanceSelection::Ids(vec![1, 2, 3, 4]),
        isolate: false,
        views: vec![
            ViewSpec {
                name: "in_view".to_string(),
                camera: ViewCamera::Absolute(cam_in_view.clone()),
            },
            ViewSpec {
                name: "behind_camera".to_string(),
                camera: ViewCamera::Absolute(cam_behind.clone()),
            },
        ],
        width: 160,
        height: 90,
        max_ticks: 1,
        cols: 2,
        pad: 0,
    })
    .unwrap();
    mv_a.capture_frame(&mut renderer, &behind_on).unwrap();
    let mv_a_stats = renderer.last_render_stats().unwrap().clone();
    assert_eq!(mv_a_stats.views, 2);
    assert_eq!(mv_a_stats.reflection_passes, 1);
    assert_eq!(
        mv_a_stats.per_view[0].reflection_draws,
        stats_in_view.reflection_draws
    );
    assert_eq!(mv_a_stats.per_view[1].reflection_draws, 0);
    assert_eq!(mv_a_stats.reflection_draws, stats_in_view.reflection_draws);
    if renderer.gpu_timestamps_supported() {
        let gpu = timing_tests::completed_gpu(&mut renderer, 1);
        assert!(
            !gpu.passes
                .iter()
                .any(|p| p.pass_name == "planar_reflection"),
            "trailing skipped multiview view must not record planar_reflection GPU span: {:?}",
            gpu.passes
        );
    }
    let mv_a_out = mv_a.finish().unwrap();
    assert_eq!(mv_a_out.images[0].rgba(), img_in_view_on.rgba());
    assert_eq!(mv_a_out.images[1].rgba(), img_behind_off.rgba());

    // 5. MultiviewCapture reversed `[behind_camera, in_view]`: view 0 skips, view 1 executes Pass 0r.
    let mut mv_b = MultiviewCapture::new(MultiviewConfig {
        selection: InstanceSelection::Ids(vec![1, 2, 3, 4]),
        isolate: false,
        views: vec![
            ViewSpec {
                name: "behind_camera".to_string(),
                camera: ViewCamera::Absolute(cam_behind),
            },
            ViewSpec {
                name: "in_view".to_string(),
                camera: ViewCamera::Absolute(cam_in_view),
            },
        ],
        width: 160,
        height: 90,
        max_ticks: 1,
        cols: 2,
        pad: 0,
    })
    .unwrap();
    mv_b.capture_frame(&mut renderer, &behind_on).unwrap();
    let mv_b_stats = renderer.last_render_stats().unwrap().clone();
    assert_eq!(mv_b_stats.views, 2);
    assert_eq!(mv_b_stats.reflection_passes, 1);
    assert_eq!(mv_b_stats.per_view[0].reflection_draws, 0);
    assert_eq!(
        mv_b_stats.per_view[1].reflection_draws,
        stats_in_view.reflection_draws
    );
    assert_eq!(mv_b_stats.reflection_draws, stats_in_view.reflection_draws);
    if renderer.gpu_timestamps_supported() {
        let gpu = timing_tests::completed_gpu(&mut renderer, 1);
        assert!(
            gpu.passes
                .iter()
                .any(|p| p.pass_name == "planar_reflection" && p.view_index == 1),
            "trailing visible multiview view must record planar_reflection GPU span: {:?}",
            gpu.passes
        );
    }
    let mv_b_out = mv_b.finish().unwrap();
    assert_eq!(mv_b_out.images[0].rgba(), img_behind_off.rgba());
    assert_eq!(mv_b_out.images[1].rgba(), img_in_view_on.rgba());
}

#[test]
fn planar_reflection_unknown_bounds_and_degenerate_frustum_stay_conservative() {
    let make_item = |idx: u32, reflective_receiver: bool| DrawItem {
        idx,
        key: String::new(),
        is_custom: false,
        skin_palette: None,
        surface_shader: None,
        mat_key: texture::MaterialTextureKey::default(),
        cast_shadow: false,
        alpha_masked: false,
        translucent: false,
        reflective_receiver,
        refractive: false,
    };

    let cam = Camera {
        eye: Vec3::new(0.0, 1.6, 4.0),
        target: Vec3::new(0.0, 0.8, 0.0),
        up: Vec3::Y,
        fov_y_deg: 51.0,
        near: 0.02,
        far: 100.0,
    };
    let frustum = frustum::Frustum::from_view_proj(cam.view_projection(160, 90));
    assert!(frustum.is_some());

    let behind_aabb = Aabb {
        min: Vec3::new(-3.5, -0.075, 15.0),
        max: Vec3::new(3.5, -0.025, 21.0),
    };
    let mut mask = Vec::new();

    // Known-bounds receiver behind camera -> culled, no reflection needed.
    let items = [make_item(0, true), make_item(1, false)];
    let (vis, has_recv, _) =
        cull_view_instances(frustum, &items, &[Some(behind_aabb), None], &mut mask);
    assert_eq!(vis, 1);
    assert_eq!(mask, vec![false, true]);
    assert!(
        !has_recv,
        "unknown bounds on a non-receiver must not force planar reflection"
    );

    // Unknown-bounds receiver (`None`) -> stays conservative (`visible = true`, `has_recv = true`).
    let (vis, has_recv, _) =
        cull_view_instances(frustum, &items, &[None, Some(behind_aabb)], &mut mask);
    assert_eq!(vis, 1);
    assert_eq!(mask, vec![true, false]);
    assert!(
        has_recv,
        "unknown bounds on a reflective receiver must stay conservative"
    );

    // Degenerate frustum (`None`) -> stays conservative even when receiver AABB is behind camera.
    let (vis, has_recv, _) = cull_view_instances(
        None,
        &items,
        &[Some(behind_aabb), Some(behind_aabb)],
        &mut mask,
    );
    assert_eq!(vis, 2);
    assert_eq!(mask, vec![true, true]);
    assert!(
        has_recv,
        "degenerate frustum must stay conservative for reflective receivers"
    );

    // End-to-end GPU check: non-shadow-casting receiver whose world AABB overflows to `None`
    // in `world_aabbs` still conservatively executes Pass 0r.
    let mut renderer = test_renderer(128, 96);
    let mut frame = Frame {
        camera: cam,
        environment: dark_environment(),
        planar_reflection: Some(PlanarReflectionConfig::new(0.0)),
        instances: vec![
            // Normal shadow caster supplies valid `caster_bounds` for Pass 0a.
            Instance::new(
                1,
                "caster",
                Primitive::cube(0.5, 0.5, 0.5),
                Vec3::new(0.0, 1.0, 0.0),
                Material::default(),
            ),
            // Non-shadow-casting receiver with finite TRS whose world AABB overflows -> `world_aabbs[1] == None`.
            Instance::new(
                2,
                "overflow_receiver",
                Primitive::cube(1.0e38, 1.0, 1.0e38),
                Vec3::new(0.0, 0.0, 3.0e38),
                Material::default().with_reflection_strength(1.0),
            )
            .with_cast_shadow(false),
        ],
        ..Frame::default()
    };
    frame.sun.casts_shadow = true;
    let _ = renderer.render(&frame).unwrap();
    let stats = renderer.last_render_stats().unwrap();
    assert_eq!(stats.per_view[0].visible_instances, 2);
    assert_eq!(stats.per_view[0].culled_instances, 0);
    assert_eq!(
        stats.reflection_passes, 1,
        "receiver with unknown world bounds must conservatively run Pass 0r"
    );
}

/// Computes the median 10%-to-90% horizontal transition width (in pixels) across rows `y0..=y1`
/// over columns `x0..=x1`, matching Issue #159's contrast-span metric.
fn median_row_edge_width_10_90(img: &RenderedImage, x0: u32, x1: u32, y0: u32, y1: u32) -> u32 {
    let mut widths = Vec::new();
    for y in y0..=y1 {
        let mut row = Vec::with_capacity((x1 - x0 + 1) as usize);
        for x in x0..=x1 {
            row.push(img.pixel(x, y).unwrap()[0]);
        }
        let min_v = *row.iter().min().unwrap_or(&0);
        let max_v = *row.iter().max().unwrap_or(&0);
        let contrast = f64::from(max_v.saturating_sub(min_v));
        if contrast < 16.0 {
            continue;
        }
        let lo = f64::from(min_v) + 0.10 * contrast;
        let hi = f64::from(min_v) + 0.90 * contrast;
        let first_lo = row.iter().position(|&v| f64::from(v) >= lo);
        let first_hi = row.iter().position(|&v| f64::from(v) >= hi);
        if let (Some(a), Some(b)) = (first_lo, first_hi) {
            widths.push(b.abs_diff(a) as u32);
        }
    }
    assert!(
        !widths.is_empty(),
        "expected visible reflection edge contrast across rows {y0}..={y1}"
    );
    widths.sort_unstable();
    widths[widths.len() / 2]
}

fn issue_159_floor_frame(
    floor_roughness: f32,
    filter_mips: u32,
    surface_shader_key: Option<u64>,
) -> Frame {
    let mut floor_mat = Material {
        albedo: [0.88, 0.88, 0.88, 1.0],
        metallic: 1.0,
        roughness: floor_roughness,
        reflection_strength: 1.0,
        ..Material::default()
    };
    floor_mat.surface_shader = surface_shader_key;

    let panel_mat = Material {
        emissive: [2.0, 2.0, 2.0],
        ..Material::default()
    };

    Frame {
        camera: Camera {
            eye: Vec3::new(0.0, 1.6, 4.0),
            target: Vec3::new(0.0, 0.8, 0.0),
            up: Vec3::Y,
            fov_y_deg: 51.0,
            near: 0.02,
            far: 100.0,
        },
        environment: Environment {
            sky_top: [0.0; 3],
            sky_horizon: [0.0; 3],
            ground_color: [0.0; 3],
            ambient_intensity: 0.0,
            fog_density: 0.0,
            ..Environment::default()
        },
        sun: DirectionalLight {
            intensity: 0.0,
            casts_shadow: false,
            ..DirectionalLight::default()
        },
        post_fx: PostFxConfig {
            hdr_pipeline: true,
            tonemap: crate::ir::TonemapMode::AgX,
            ..PostFxConfig::default()
        },
        planar_reflection: Some(
            PlanarReflectionConfig::new(0.0)
                .with_resolution_scale(1.0)
                .with_clip_bias(0.01)
                .with_distortion_scale(0.0)
                .with_filter_mips(filter_mips),
        ),
        instances: vec![
            Instance::new(
                1,
                "floor",
                Primitive::cube(7.0, 0.05, 6.0),
                Vec3::new(0.0, -0.05, 0.0),
                floor_mat,
            ),
            Instance::new(
                2,
                "window",
                Primitive::cube(0.63, 0.52, 0.025),
                Vec3::new(0.85, 0.96, -0.25),
                panel_mat,
            ),
        ],
        ..Frame::default()
    }
}

#[test]
fn planar_reflection_filter_mips_ir_validation_hash_and_mip_clamping() {
    let default_cfg = PlanarReflectionConfig::default();
    assert_eq!(default_cfg.filter_mips, 0);
    // Default `filter_mips = 0` must be omitted from JSON for wire backward compatibility.
    let json_default = serde_json::to_string(&default_cfg).unwrap();
    assert!(
        !json_default.contains("filter_mips"),
        "filter_mips=0 should be omitted from JSON: {json_default}"
    );
    for mips in 0..=crate::ir::MAX_PLANAR_REFLECTION_FILTER_MIPS {
        let cfg = PlanarReflectionConfig::new(0.0).with_filter_mips(mips);
        cfg.validate().unwrap();
        let json = serde_json::to_string(&cfg).unwrap();
        let decoded: PlanarReflectionConfig = serde_json::from_str(&json).unwrap();
        assert_eq!(decoded, cfg);
    }
    let bad = PlanarReflectionConfig::new(0.0)
        .with_filter_mips(crate::ir::MAX_PLANAR_REFLECTION_FILTER_MIPS + 1);
    assert_eq!(bad.validate().unwrap_err().code, "E-RENDER");

    // Gated ir_hash: filter_mips == 0 matches legacy hash; filter_mips > 0 perturbs distinctly.
    let mut base = Frame::default();
    base.instances.push(Instance::new(
        1,
        "floor",
        Primitive::plane(4.0, 4.0),
        Vec3::ZERO,
        Material::default().with_reflection_strength(1.0),
    ));
    base.planar_reflection = Some(PlanarReflectionConfig::new(0.0));
    let h0 = base.ir_hash().unwrap();
    let mut with_3 = base.clone();
    with_3.planar_reflection = Some(PlanarReflectionConfig::new(0.0).with_filter_mips(3));
    let h3 = with_3.ir_hash().unwrap();
    let mut with_5 = base.clone();
    with_5.planar_reflection = Some(PlanarReflectionConfig::new(0.0).with_filter_mips(5));
    let h5 = with_5.ir_hash().unwrap();
    assert_ne!(h0, h3);
    assert_ne!(h3, h5);
    assert_ne!(h0, h5);

    // Mip clamping for tiny targets prevents WebGPU mip_level_count overflow.
    assert_eq!(planar_reflection::effective_mip_levels(640, 360, 0), 1);
    assert_eq!(planar_reflection::effective_mip_levels(640, 360, 5), 6);
    assert_eq!(planar_reflection::effective_mip_levels(4, 4, 5), 3);
    assert_eq!(planar_reflection::effective_mip_levels(1, 1, 5), 1);
    assert_eq!(planar_reflection::effective_filter_mips(4, 4, 5), 2);
}

#[test]
fn planar_reflection_roughness_filter_mips_soften_edges_preserve_uniform_and_surface_shader() {
    let cfg = RenderConfig {
        width: 320,
        height: 180,
        shadow_size: MIN_SHADOW_SIZE,
        backend: if cfg!(target_os = "macos") {
            BackendPref::Auto
        } else {
            BackendPref::Software
        },
    };
    let mut renderer = Renderer::new_with_gpu_timestamps(cfg).unwrap();
    renderer.set_timing_enabled(true);

    // 1. Default `filter_mips = 0` preserves sharp single-mip behavior and records zero mip passes.
    let sharp_legacy_frame = issue_159_floor_frame(0.83, 0, None);
    let sharp_legacy_img = renderer.render(&sharp_legacy_frame).unwrap();
    let tele_off = renderer.frame_rendering_telemetry(&sharp_legacy_frame);
    assert!(tele_off.planar_reflection_active);
    assert_eq!(tele_off.planar_reflection_filter_mips, 0);
    let legacy_width = median_row_edge_width_10_90(&sharp_legacy_img, 150, 247, 143, 164);
    assert!(
        legacy_width <= 1,
        "filter_mips=0 must preserve legacy sharp edge, got width={legacy_width}"
    );
    if renderer.gpu_timestamps_supported() {
        let gpu = timing_tests::completed_gpu(&mut renderer, 0);
        assert!(
            !gpu.passes
                .iter()
                .any(|p| p.pass_name.starts_with("planar_reflection_mip_")),
            "filter_mips=0 must not execute mip blur passes: {:?}",
            gpu.passes
        );
    }

    // 2. Sharp endpoint (`roughness = 0.04`) with `filter_mips = 5` matches `filter_mips = 0` bit-for-bit.
    let endpoint_0 = renderer
        .render(&issue_159_floor_frame(0.04, 0, None))
        .unwrap();
    let endpoint_5 = renderer
        .render(&issue_159_floor_frame(0.04, 5, None))
        .unwrap();
    assert_eq!(
        endpoint_0.rgba(),
        endpoint_5.rgba(),
        "roughness=0.04 sharp endpoint must sample exact mip 0 with zero softening"
    );

    // 3. Monotonic edge softening across Astro's roughness ladder with `filter_mips = 5`.
    let r_0065_frame = issue_159_floor_frame(0.065, 5, None);
    let tele_on = renderer.frame_rendering_telemetry(&r_0065_frame);
    assert_eq!(tele_on.planar_reflection_filter_mips, 5);
    let img_0065 = renderer.render(&r_0065_frame).unwrap();
    if renderer.gpu_timestamps_supported() {
        let gpu = timing_tests::completed_gpu(&mut renderer, 0);
        let mip_passes: Vec<&str> = gpu
            .passes
            .iter()
            .filter(|p| p.pass_name.starts_with("planar_reflection_mip_"))
            .map(|p| p.pass_name.as_str())
            .collect();
        assert_eq!(
            mip_passes,
            vec![
                "planar_reflection_mip_1",
                "planar_reflection_mip_2",
                "planar_reflection_mip_3",
                "planar_reflection_mip_4",
                "planar_reflection_mip_5",
            ],
            "filter_mips=5 must report per-mip GPU timestamp spans"
        );
    }
    let img_0325 = renderer
        .render(&issue_159_floor_frame(0.325, 5, None))
        .unwrap();
    let img_065 = renderer
        .render(&issue_159_floor_frame(0.65, 5, None))
        .unwrap();
    let img_083 = renderer
        .render(&issue_159_floor_frame(0.83, 5, None))
        .unwrap();

    let w_0065 = median_row_edge_width_10_90(&img_0065, 150, 247, 143, 164);
    let w_0325 = median_row_edge_width_10_90(&img_0325, 150, 247, 143, 164);
    let w_065 = median_row_edge_width_10_90(&img_065, 150, 247, 143, 164);
    let w_083 = median_row_edge_width_10_90(&img_083, 150, 247, 143, 164);
    assert!(
        w_0065 <= 1,
        "wet puddle roughness=0.065 should remain sharp, got width={w_0065}"
    );
    assert!(
        w_0325 >= w_0065 && w_065 > w_0065 + 2 && w_083 > w_065 && w_083 >= 6,
        "expected monotonic roughness softening across 0.065/0.325/0.65/0.83: widths=({w_0065}, {w_0325}, {w_065}, {w_083})"
    );

    // 4. Spatially varying SurfaceShader (`eval_surface`) on ONE receiver:
    //    the reflected window spans floor world_pos.z in ~[0.67, 1.79], so splitting at z = 1.25
    //    puts the upper half in a smooth wet puddle (roughness 0.05) and the lower half on
    //    rough damp flagstone (roughness 0.82).
    let mut split_frame = issue_159_floor_frame(0.5, 5, Some(77));
    split_frame.surface_shaders.insert(
        77,
        crate::SurfaceShaderData::new(
            "fn eval_surface(in: SurfaceInput) -> SurfaceOutput {\n\
             var out = surface_output_from_input(in);\n\
             out.roughness = select(0.05, 0.82, in.world_pos.z >= 1.25);\n\
             return out;\n\
             }",
        )
        .unwrap(),
    );
    let split_img = renderer.render(&split_frame).unwrap();
    let wet_edge = median_row_edge_width_10_90(&split_img, 150, 247, 134, 142);
    let rough_edge = median_row_edge_width_10_90(&split_img, 150, 247, 158, 166);
    assert!(
        wet_edge <= 1 && rough_edge >= wet_edge + 5,
        "single SurfaceShader receiver must stay crisp on wet side and soften on rough side: wet={wet_edge}, rough={rough_edge}"
    );

    // 5. Uniform-patch brightness conservation & zero viewport-edge color bleed:
    //    Uniform bright sky above the mirror plane must produce identical brightness across
    //    interior and viewport border pixels between filter_mips=0 and filter_mips=5.
    let mut uniform_base = issue_159_floor_frame(0.80, 0, None);
    uniform_base.instances.retain(|i| i.id == 1);
    uniform_base.environment.sky_top = [1.2, 0.9, 0.6];
    uniform_base.environment.sky_horizon = [1.2, 0.9, 0.6];
    uniform_base.environment.ground_color = [1.2, 0.9, 0.6];
    let uniform_0 = renderer.render(&uniform_base).unwrap();
    let mut uniform_filtered = uniform_base.clone();
    uniform_filtered.planar_reflection =
        Some(uniform_base.planar_reflection.unwrap().with_filter_mips(5));
    let uniform_5 = renderer.render(&uniform_filtered).unwrap();
    let center_0 = mean_rgb(&uniform_0, 120, 130, 200, 170);
    let center_5 = mean_rgb(&uniform_5, 120, 130, 200, 170);
    let edge_0 = mean_rgb(&uniform_0, 0, 130, 12, 170);
    let edge_5 = mean_rgb(&uniform_5, 0, 130, 12, 170);
    for ch in 0..3 {
        assert!(
            (center_0[ch] - center_5[ch]).abs() <= 2.0,
            "uniform interior brightness drifted on ch {ch}: off={center_0:?}, on={center_5:?}"
        );
        assert!(
            (edge_0[ch] - edge_5[ch]).abs() <= 2.0,
            "viewport-edge brightness bled on ch {ch}: off={edge_0:?}, on={edge_5:?}"
        );
    }

    // 6. Reused-renderer resize at constant `filter_mips = 5` (`320x180 -> 160x90`) rebuilds
    //    per-mip bind groups cleanly, and switching `filter_mips` 5 -> 0 restores legacy output.
    let mut half_res_frame = issue_159_floor_frame(0.83, 5, None);
    half_res_frame.planar_reflection = Some(
        half_res_frame
            .planar_reflection
            .unwrap()
            .with_resolution_scale(0.5),
    );
    let half_res_img = renderer.render(&half_res_frame).unwrap();
    let half_res_width = median_row_edge_width_10_90(&half_res_img, 150, 247, 143, 164);
    assert!(
        half_res_width >= 6,
        "resized filter_mips=5 target must keep rough reflection softened, got width={half_res_width}"
    );
    let back_to_0 = renderer.render(&sharp_legacy_frame).unwrap();
    assert_eq!(
        back_to_0.rgba(),
        sharp_legacy_img.rgba(),
        "switching filter_mips 5 -> 0 on a reused renderer must restore bit-exact single-mip output"
    );

    // 7. Tiny target mip clamping (`4x4` reflection target with `filter_mips=5`) renders cleanly
    //    without WebGPU mip_level_count panic, and non-filterable `textureLoad` blur path
    //    (`filterable_hdr = false`) executes identically on the GPU device.
    let mut tiny_renderer = test_renderer(16, 16);
    let mut tiny_frame = issue_159_floor_frame(0.75, 5, None);
    tiny_frame.planar_reflection = Some(
        PlanarReflectionConfig::new(0.0)
            .with_resolution_scale(0.25)
            .with_filter_mips(5),
    );
    let _ = tiny_renderer.render(&tiny_frame).unwrap();
    assert_eq!(
        tiny_renderer
            .frame_rendering_telemetry(&tiny_frame)
            .planar_reflection_filter_mips,
        2
    );

    // Directly exercise the non-filterable `fs_planar_downsample_load` pipeline on the same GPU
    // device so strict downlevel WebGPU coverage is verified in CI.
    let mut load_renderer = test_renderer(320, 180);
    load_renderer.hdr_caps.filterable_hdr = false;
    let img_load_083 = load_renderer
        .render(&issue_159_floor_frame(0.83, 5, None))
        .unwrap();
    let max_diff_load = img_083
        .rgba()
        .iter()
        .zip(img_load_083.rgba().iter())
        .map(|(&a, &b)| a.abs_diff(b))
        .max()
        .unwrap_or(0);
    assert!(
        max_diff_load <= 2,
        "non-filterable textureLoad mip blur must match hardware linear mip blur within 2 levels, got {max_diff_load}"
    );
}
