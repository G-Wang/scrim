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
        reason: "",
    };
    let mut overflow_frame = frame.clone();
    overflow_frame.camera.eye.y = 3.0e38;
    overflow_frame.planar_reflection = Some(PlanarReflectionConfig::new(-3.0e38));
    let overflow_tele =
        compute_frame_rendering_telemetry("Vulkan", supported, 2048, 128, 96, &overflow_frame);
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
    let nan_tele =
        compute_frame_rendering_telemetry("Vulkan", supported, 2048, 128, 96, &nan_frame);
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
