use super::*;
use crate::ir::{
    Camera, DirectionalLight, Environment, Frame, Instance, LocalFogVolume, MAX_LOCAL_FOG_VOLUMES,
    MAX_SUN_SHAFT_STEPS, Material, PostFxConfig, PreparedFrame, Primitive, SpatialAaConfig,
    SunShaftsConfig,
};
use crate::multiview::{
    InstanceSelection, MultiviewCapture, MultiviewConfig, ViewCamera, ViewSpec,
};
use scrim_core::glam::Vec3;

fn test_renderer(width: u32, height: u32) -> Renderer {
    Renderer::new(RenderConfig {
        width,
        height,
        shadow_size: 256,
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
        sky_top: [0.005, 0.008, 0.012],
        sky_horizon: [0.008, 0.01, 0.015],
        ground_color: [0.005, 0.005, 0.008],
        ambient_intensity: 0.15,
        fog_color: [0.05, 0.08, 0.12],
        fog_density: 0.0,
        transparent_background: false,
    }
}

#[test]
fn atmosphere_ir_validation_serde_bounds_and_gated_hash() {
    let vol = LocalFogVolume::new(
        Vec3::new(1.0, 2.0, -3.0),
        Vec3::new(2.0, 1.5, 2.5),
        [0.2, 0.9, 0.4],
        0.5,
    )
    .with_falloff(0.8);
    vol.validate(0).unwrap();

    // Serde round-trip & deny_unknown_fields.
    let vj = serde_json::to_string(&vol).unwrap();
    let vback: LocalFogVolume = serde_json::from_str(&vj).unwrap();
    assert_eq!(vback, vol);
    assert!(serde_json::from_str::<LocalFogVolume>(r#"{"unknown": 1.0}"#).is_err());

    let ss = SunShaftsConfig {
        enabled: true,
        intensity: 1.2,
        density: 0.12,
        anisotropy: 0.7,
        max_distance: 35.0,
        steps: 20,
    };
    let sj = serde_json::to_string(&ss).unwrap();
    let sback: SunShaftsConfig = serde_json::from_str(&sj).unwrap();
    assert_eq!(sback, ss);
    assert!(serde_json::from_str::<SunShaftsConfig>(r#"{"unknown": 1}"#).is_err());

    // Bounded serde deserialization rejects > MAX_LOCAL_FOG_VOLUMES.
    let excess_vols = vec![vol; MAX_LOCAL_FOG_VOLUMES + 1];
    let excess_json = format!(
        r#"{{"tick":0,"elapsed_s":0.0,"camera":{},"environment":{},"sun":{},"point_lights":[],"custom_meshes":{{}},"instances":[],"local_fog_volumes":{}}}"#,
        serde_json::to_string(&Camera::default()).unwrap(),
        serde_json::to_string(&Environment::default()).unwrap(),
        serde_json::to_string(&DirectionalLight::default()).unwrap(),
        serde_json::to_string(&excess_vols).unwrap(),
    );
    assert!(serde_json::from_str::<Frame>(&excess_json).is_err());

    // Reject out-of-range / non-finite LocalFogVolume fields.
    for bad in [
        LocalFogVolume::new(Vec3::new(f32::NAN, 0.0, 0.0), Vec3::ONE, [1.0; 3], 0.5),
        LocalFogVolume::new(Vec3::ZERO, Vec3::new(0.0, 1.0, 1.0), [1.0; 3], 0.5),
        LocalFogVolume::new(Vec3::ZERO, Vec3::new(20_000.0, 1.0, 1.0), [1.0; 3], 0.5),
        LocalFogVolume::new(Vec3::ZERO, Vec3::ONE, [-0.1, 0.5, 0.5], 0.5),
        LocalFogVolume::new(Vec3::ZERO, Vec3::ONE, [1.0; 3], -0.01),
        LocalFogVolume::new(Vec3::ZERO, Vec3::ONE, [1.0; 3], 10.5),
        LocalFogVolume::new(Vec3::ZERO, Vec3::ONE, [1.0; 3], 0.5).with_falloff(-0.1),
        LocalFogVolume::new(Vec3::ZERO, Vec3::ONE, [1.0; 3], 0.5).with_falloff(1.1),
    ] {
        assert_eq!(bad.validate(0).unwrap_err().code, "E-RENDER");
    }

    // Reject out-of-range PostFxConfig fog_max_distance and sun_shafts fields.
    for bad_pfx in [
        PostFxConfig {
            fog_max_distance: Some(0.0),
            ..PostFxConfig::default()
        },
        PostFxConfig {
            fog_max_distance: Some(f32::NAN),
            ..PostFxConfig::default()
        },
        PostFxConfig {
            fog_max_distance: Some(200_000.0),
            ..PostFxConfig::default()
        },
        PostFxConfig {
            sun_shafts: SunShaftsConfig {
                intensity: 5.0,
                ..SunShaftsConfig::default()
            },
            ..PostFxConfig::default()
        },
        PostFxConfig {
            sun_shafts: SunShaftsConfig {
                density: -0.1,
                ..SunShaftsConfig::default()
            },
            ..PostFxConfig::default()
        },
        PostFxConfig {
            sun_shafts: SunShaftsConfig {
                anisotropy: 0.99,
                ..SunShaftsConfig::default()
            },
            ..PostFxConfig::default()
        },
        PostFxConfig {
            sun_shafts: SunShaftsConfig {
                max_distance: 0.0,
                ..SunShaftsConfig::default()
            },
            ..PostFxConfig::default()
        },
        PostFxConfig {
            sun_shafts: SunShaftsConfig {
                steps: 0,
                ..SunShaftsConfig::default()
            },
            ..PostFxConfig::default()
        },
        PostFxConfig {
            sun_shafts: SunShaftsConfig {
                steps: MAX_SUN_SHAFT_STEPS + 1,
                ..SunShaftsConfig::default()
            },
            ..PostFxConfig::default()
        },
    ] {
        assert_eq!(bad_pfx.validate().unwrap_err().code, "E-RENDER");
    }

    // Gated ir_hash changes deterministically for every new field while leaving defaults untouched.
    let base = Frame::default();
    let h_base = base.ir_hash().unwrap();

    let mut f_vol = base.clone();
    f_vol.local_fog_volumes.push(vol);
    let h_vol = f_vol.ir_hash().unwrap();
    assert_ne!(h_vol, h_base);

    let mut f_max = base.clone();
    f_max.post_fx.fog_max_distance = Some(25.0);
    let h_max = f_max.ir_hash().unwrap();
    assert_ne!(h_max, h_base);
    assert_ne!(h_max, h_vol);

    let mut f_shaft = base.clone();
    f_shaft.post_fx.sun_shafts = ss;
    let h_shaft = f_shaft.ir_hash().unwrap();
    assert_ne!(h_shaft, h_base);
    assert_ne!(h_shaft, h_max);
}

#[test]
fn local_fog_volumes_clip_at_opaque_depth_support_large_offsets_and_merge_with_depth_fog() {
    let mut renderer = test_renderer(128, 96);

    let base_frame = Frame {
        camera: Camera {
            eye: Vec3::new(0.0, 1.0, 6.0),
            target: Vec3::new(0.0, 1.0, 0.0),
            up: Vec3::Y,
            fov_y_deg: 45.0,
            near: 0.1,
            far: 100.0,
        },
        environment: dark_environment(),
        sun: DirectionalLight {
            direction: Vec3::new(-0.3, -1.0, -0.4).normalize(),
            color: [1.0, 1.0, 1.0],
            intensity: 0.3,
            casts_shadow: false,
            shadow_bounds: None,
            shadow_bias: None,
            shadow_cascade: None,
            light_filter: None,
        },
        post_fx: PostFxConfig {
            hdr_pipeline: true,
            ..PostFxConfig::default()
        },
        instances: vec![
            // Opaque dark wall on the LEFT half (`x in [-5.0, -0.3]`, `z = 1.5`), strictly in FRONT
            // of the fog volume (`z in [-6.5, -1.5]`).
            Instance::new(
                1,
                "near_left_wall",
                Primitive::cube(2.35, 3.0, 0.2),
                Vec3::new(-2.65, 1.0, 1.5),
                Material::matte(0.04, 0.04, 0.05, 0.9),
            )
            .with_cast_shadow(false),
        ],
        ..Frame::default()
    };

    let img_no_fog = renderer.render(&base_frame).unwrap();
    let left_no_fog = mean_rgb(&img_no_fog, 14, 34, 42, 62);
    let right_no_fog = mean_rgb(&img_no_fog, 82, 34, 110, 62);

    // Add a bright emerald local fog volume BEHIND the wall (`z = -4.0`, spanning both sides).
    let mut with_vol = base_frame.clone();
    with_vol.local_fog_volumes.push(LocalFogVolume::new(
        Vec3::new(0.0, 1.0, -4.0),
        Vec3::new(5.5, 3.5, 2.5),
        [0.05, 0.95, 0.2],
        0.9,
    ));

    let tele = renderer.frame_rendering_telemetry(&with_vol);
    assert_eq!(tele.local_fog_volumes, 1);
    assert_eq!(tele.sun_shaft_steps, 0);

    let img_vol = renderer.render(&with_vol).unwrap();
    let left_vol = mean_rgb(&img_vol, 14, 34, 42, 62);
    let right_vol = mean_rgb(&img_vol, 82, 34, 110, 62);

    // Open-air right half must show strong emerald fog volume.
    assert!(
        right_vol[1] > right_no_fog[1] + 90.0 && right_vol[1] > right_vol[0] + 60.0,
        "local fog volume must appear strongly in open right half; before={right_no_fog:?}, after={right_vol:?}"
    );
    // Opaque left wall strictly in front of the fog volume must receive ZERO fog leakage!
    assert_eq!(
        left_vol, left_no_fog,
        "local fog volume behind opaque wall must be 100% depth-clipped; before={left_no_fog:?}, after={left_vol:?}"
    );

    // Clamping `fog_max_distance` ahead of the volume eliminates it byte-identically.
    let mut clamped = with_vol.clone();
    clamped.post_fx.fog_max_distance = Some(3.0);
    let img_clamped = renderer.render(&clamped).unwrap();
    assert_eq!(
        img_clamped.rgba(),
        img_no_fog.rgba(),
        "fog_max_distance ahead of local volume must clip it byte-for-byte"
    );

    // Large world offset stability (1e5 offset): closest-approach + midpoint formula must NOT cancel to 0!
    let huge_offset = Vec3::new(100_000.0, 0.0, 100_000.0);
    let mut far_frame = Frame {
        camera: Camera {
            eye: huge_offset + Vec3::new(0.0, 1.0, 6.0),
            target: huge_offset + Vec3::new(0.0, 1.0, 0.0),
            up: Vec3::Y,
            fov_y_deg: 45.0,
            near: 0.1,
            far: 100.0,
        },
        environment: dark_environment(),
        post_fx: PostFxConfig {
            hdr_pipeline: true,
            depth_fog: true,
            spatial_aa: SpatialAaConfig {
                enabled: true,
                strength: 0.75,
                edge_threshold: 0.1,
            },
            ..PostFxConfig::default()
        },
        local_fog_volumes: vec![LocalFogVolume::new(
            huge_offset + Vec3::new(0.0, 1.0, -3.0),
            Vec3::new(3.5, 3.0, 2.5),
            [0.05, 0.95, 0.25],
            0.9,
        )],
        ..Frame::default()
    };
    let img_far = renderer.render(&far_frame).unwrap();
    let far_center = mean_rgb(&img_far, 48, 34, 80, 62);
    assert!(
        far_center[1] > 100.0 && far_center[1] > far_center[0] + 50.0,
        "local fog integral must stay numerically accurate at 1e5 world offset; got {far_center:?}"
    );

    // Huge-offset f32 overflow regression: a valid finite volume whose `(center - eye) / radii`
    // overflows f32 must be skipped cleanly without NaN-poisoning pixels.
    let mut overflow_frame = base_frame.clone();
    overflow_frame.local_fog_volumes.push(LocalFogVolume::new(
        Vec3::new(3.0e38, 0.0, 0.0),
        Vec3::splat(0.1),
        [0.05, 0.95, 0.25],
        0.9,
    ));
    let img_overflow = renderer.render(&overflow_frame).unwrap();
    assert_eq!(
        img_overflow.rgba(),
        img_no_fog.rgba(),
        "overflowing (center - eye)/radii volume must skip cleanly without NaN pixel poisoning"
    );

    // Wide-FOV `depth_fog` backward compatibility: when `fog_max_distance == None`, distant
    // screen-corner geometry (where Euclidean `nz * length(ray) > camera.far`) must NOT be
    // silently clamped at `camera.far` (strictly more fog than `fog_max_distance = Some(far)`).
    let mut wide_uncapped = Frame {
        camera: Camera {
            eye: Vec3::new(0.0, 0.0, 0.0),
            target: Vec3::new(0.0, 0.0, -10.0),
            up: Vec3::Y,
            fov_y_deg: 100.0,
            near: 0.1,
            far: 12.0,
        },
        environment: Environment {
            sky_top: [0.0, 0.0, 0.0],
            sky_horizon: [0.0, 0.0, 0.0],
            ground_color: [0.0, 0.0, 0.0],
            fog_color: [0.9, 0.9, 0.9],
            fog_density: 0.06,
            ambient_intensity: 0.0,
            transparent_background: false,
        },
        post_fx: PostFxConfig {
            hdr_pipeline: true,
            depth_fog: true,
            fog_max_distance: None,
            ..PostFxConfig::default()
        },
        instances: vec![Instance::new(
            1,
            "far_back_wall",
            Primitive::cube(60.0, 60.0, 0.2),
            Vec3::new(0.0, 0.0, -11.5),
            Material::matte(0.0, 0.0, 0.0, 0.9),
        )],
        ..Frame::default()
    };
    let img_wide_uncapped = renderer.render(&wide_uncapped).unwrap();
    wide_uncapped.post_fx.fog_max_distance = Some(12.0);
    let img_wide_capped = renderer.render(&wide_uncapped).unwrap();
    let corner_uncapped = mean_rgb(&img_wide_uncapped, 2, 2, 16, 16);
    let corner_capped = mean_rgb(&img_wide_capped, 2, 2, 16, 16);
    assert!(
        corner_uncapped[0] > corner_capped[0] + 15.0,
        "wide-FOV fog_max_distance=None must preserve unclamped Euclidean corner depth_fog; uncapped={corner_uncapped:?}, capped={corner_capped:?}"
    );

    // SDR (`hdr_pipeline = false`) gracefully disables local fog volumes and reports 0 in telemetry.
    far_frame.post_fx.hdr_pipeline = false;
    assert_eq!(
        renderer
            .frame_rendering_telemetry(&far_frame)
            .local_fog_volumes,
        0
    );
    let _ = renderer.render(&far_frame).unwrap();
}

#[test]
fn shadowed_sun_shafts_carve_occluder_gap_clip_walls_and_preserve_seek_and_multiview_parity() {
    let mut renderer = test_renderer(128, 96);

    // Camera looks toward `-Z`, sun shines from `-Z` and above (`sun.direction = (0, -0.45, 0.893)`),
    // so `to_sun` aligns closely with camera forward for crisp forward-scattered sun shafts.
    // An overhead canopy over `x <= 0.0` casts a clean shadow curtain across the entire left half
    // of the air volume (`x < 0`), while the open right half stays sunlit. A close dark pillar on
    // the far right (`z = +1.5`) verifies that opaque depth clips the raymarch before the far air.
    let base = Frame {
        tick: 42,
        elapsed_s: 0.7,
        camera: Camera {
            eye: Vec3::new(0.0, 1.5, 5.0),
            target: Vec3::new(0.0, 1.5, -5.0),
            up: Vec3::Y,
            fov_y_deg: 48.0,
            near: 0.1,
            far: 80.0,
        },
        environment: dark_environment(),
        sun: DirectionalLight {
            direction: Vec3::new(0.0, -0.45, 0.893).normalize(),
            color: [1.0, 0.88, 0.65],
            intensity: 3.0,
            casts_shadow: true,
            shadow_bounds: None,
            shadow_bias: None,
            shadow_cascade: None,
            light_filter: None,
        },
        post_fx: PostFxConfig {
            hdr_pipeline: true,
            ..PostFxConfig::default()
        },
        instances: vec![
            // Dark floor bounding the shadow frustum around the camera sightline.
            Instance::new(
                1,
                "floor",
                Primitive::plane(16.0, 20.0),
                Vec3::new(0.0, -1.0, -2.0),
                Material::matte(0.04, 0.04, 0.05, 0.9),
            ),
            // Overhead canopy covering the entire left half (`x in [-8.0, 0.0]`, `y = 4.2`, `z in [-14.0, +6.0]`)
            // so 100% of left-ROI camera rays travel through shadow while right-ROI rays stay sunlit.
            Instance::new(
                2,
                "shadow_canopy",
                Primitive::cube(4.0, 0.25, 10.0),
                Vec3::new(-4.0, 4.2, -4.0),
                Material::matte(0.03, 0.03, 0.04, 0.9),
            ),
            // Close dark pillar on the far right (`x in [1.15, 2.35]`, `z = +1.5`, depth = 3.5 m from camera)
            // to prove opaque scene depth clips sun shafts rather than leaking shafts from behind it.
            Instance::new(
                3,
                "near_clip_pillar",
                Primitive::cube(0.6, 2.5, 0.2),
                Vec3::new(1.75, 1.5, 1.5),
                Material::matte(0.02, 0.02, 0.02, 0.95),
            ),
        ],
        ..Frame::default()
    };

    let img_off = renderer.render(&base).unwrap();
    assert_eq!(renderer.frame_rendering_telemetry(&base).sun_shaft_steps, 0);

    let mut with_shafts = base.clone();
    with_shafts.post_fx.sun_shafts = SunShaftsConfig {
        enabled: true,
        intensity: 1.8,
        density: 0.16,
        anisotropy: 0.65,
        max_distance: 20.0,
        steps: 24,
    };
    assert_eq!(
        renderer
            .frame_rendering_telemetry(&with_shafts)
            .sun_shaft_steps,
        24
    );

    let img_on = renderer.render(&with_shafts).unwrap();
    // Open sunlit right corridor (`x in 72..92`, between `x = 0` shadow curtain and far-right pillar).
    let off_right = mean_rgb(&img_off, 72, 34, 92, 62);
    let on_right = mean_rgb(&img_on, 72, 34, 92, 62);
    // Shadowed left corridor underneath `shadow_canopy`.
    let on_left = mean_rgb(&img_on, 16, 34, 48, 62);
    // Close opaque pillar on the far right (`x in 108..122`) whose depth clips the shaft raymarch.
    let on_pillar = mean_rgb(&img_on, 108, 34, 122, 62);

    // Unoccluded right air volume glows warmly with forward-scattered sun shafts.
    assert!(
        on_right[0] > off_right[0] + 45.0,
        "sunlit right half must gain strong warm sun shafts; off={off_right:?}, on={on_right:?}"
    );
    // Shadowed left half under `shadow_canopy` must stay substantially dimmer than the sunlit shaft!
    assert!(
        on_right[0] > on_left[0] + 40.0,
        "shadowed region under shadow_canopy must carve a dark shadow gap; right={on_right:?}, left={on_left:?}"
    );
    // Foreground pillar must clip the raymarch at ~3.3 m so it stays substantially dimmer than the 20 m open shaft!
    assert!(
        on_right[0] > on_pillar[0] + 30.0,
        "opaque foreground pillar must clip sun shafts at its depth; open_right={on_right:?}, pillar={on_pillar:?}"
    );

    // Stateless determinism: repeated render / direct seek is bit-exact identical.
    let prepared = PreparedFrame::prepare(&with_shafts).unwrap();
    let img_repeat = renderer.render_prepared(&prepared).unwrap();
    assert_eq!(img_on.rgba(), img_repeat.rgba());

    // Disabling `sun.casts_shadow` cleanly disables shadowed sun shafts (telemetry == 0 and byte-exact parity).
    let mut no_shadow = with_shafts.clone();
    no_shadow.sun.casts_shadow = false;
    let mut base_no_shadow = base.clone();
    base_no_shadow.sun.casts_shadow = false;
    assert_eq!(
        renderer
            .frame_rendering_telemetry(&no_shadow)
            .sun_shaft_steps,
        0
    );
    assert_eq!(
        renderer.render(&no_shadow).unwrap().rgba(),
        renderer.render(&base_no_shadow).unwrap().rgba(),
        "sun_shafts.enabled=true with sun.casts_shadow=false must match baseline byte-for-byte"
    );

    // Host render_to_view parity.
    let (target_tex, target_view) = post_fx_tests::make_target(
        &renderer.device,
        renderer.target_format,
        renderer.cfg.width,
        renderer.cfg.height,
    );
    renderer
        .render_to_view_prepared(
            &prepared,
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
    assert_eq!(host_img.rgba(), img_on.rgba());

    // MultiviewCapture shares view 0's directional shadow map across cameras cleanly.
    let cam_b = Camera {
        eye: Vec3::new(2.0, 1.5, 5.0),
        target: Vec3::new(2.0, 1.5, -5.0),
        up: Vec3::Y,
        fov_y_deg: 48.0,
        near: 0.1,
        far: 80.0,
    };
    let mut mv = MultiviewCapture::new(MultiviewConfig {
        selection: InstanceSelection::Ids(vec![1, 2]),
        isolate: false,
        views: vec![
            ViewSpec {
                name: "center".to_string(),
                camera: ViewCamera::Absolute(with_shafts.camera.clone()),
            },
            ViewSpec {
                name: "right".to_string(),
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
    mv.capture_frame(&mut renderer, &with_shafts).unwrap();
    let mv_out = mv.finish().unwrap();
    assert_eq!(mv_out.images[0].rgba(), img_on.rgba());
}
