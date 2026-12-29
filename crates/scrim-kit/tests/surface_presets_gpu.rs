#![forbid(unsafe_code)]

use scrim_core::glam::Vec3;
use scrim_kit::surface_presets::{
    BrushedMetalParams, ForgeGlowParams, TurbulentWaterParams, WetStoneParams,
    brushed_metal_shader, forge_glow_shader, turbulent_water_shader, wet_stone_shader,
};
use scrim_render::{
    BackendPref, BloomConfig, Camera, DirectionalLight, Environment, Frame, Instance, Material,
    PlanarReflectionConfig, PostFxConfig, Primitive, RenderConfig, RenderedImage, Renderer,
    TonemapMode,
};

fn headless_renderer(width: u32, height: u32) -> Renderer {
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
    .expect("headless Lavapipe/Metal renderer should initialize")
}

fn px_rgb(img: &RenderedImage, x: u32, y: u32) -> [u8; 3] {
    let idx = ((y * img.width() + x) * 4) as usize;
    let b = img.rgba();
    [b[idx], b[idx + 1], b[idx + 2]]
}

fn luma_u8(rgb: [u8; 3]) -> f64 {
    0.2126 * f64::from(rgb[0]) + 0.7152 * f64::from(rgb[1]) + 0.0722 * f64::from(rgb[2])
}

#[test]
fn surface_presets_validate_params_layouts_and_compile_all_four_shaders_on_gpu() {
    // 1. Validate machine-readable PARAM_LAYOUT tables and negative parameter bounds.
    assert_eq!(WetStoneParams::PARAM_LAYOUT.len(), 8);
    assert_eq!(TurbulentWaterParams::PARAM_LAYOUT.len(), 12);
    assert_eq!(BrushedMetalParams::PARAM_LAYOUT.len(), 7);
    assert_eq!(ForgeGlowParams::PARAM_LAYOUT.len(), 12);

    assert_eq!(
        WetStoneParams {
            puddle_coverage: 1.5,
            ..Default::default()
        }
        .to_params()
        .unwrap_err()
        .code,
        "E-RENDER"
    );
    assert_eq!(
        TurbulentWaterParams {
            roughness: 0.01,
            ..Default::default()
        }
        .to_params()
        .unwrap_err()
        .code,
        "E-RENDER"
    );
    assert_eq!(
        BrushedMetalParams {
            grain_freq: f32::NAN,
            ..Default::default()
        }
        .to_params()
        .unwrap_err()
        .code,
        "E-RENDER"
    );
    assert_eq!(
        ForgeGlowParams {
            core_intensity: -1.0,
            ..Default::default()
        }
        .to_params()
        .unwrap_err()
        .code,
        "E-RENDER"
    );

    // 2. Compile and render all four WGSL presets together in one Frame on Lavapipe/Metal!
    let mut renderer = headless_renderer(160, 96);
    let mut frame = Frame {
        elapsed_s: 1.25,
        camera: Camera {
            eye: Vec3::new(0.0, 1.4, 5.2),
            target: Vec3::new(0.0, 0.2, 0.0),
            up: Vec3::Y,
            fov_y_deg: 45.0,
            near: 0.1,
            far: 40.0,
        },
        sun: DirectionalLight {
            direction: Vec3::new(-0.3, -0.7, -0.6).normalize(),
            color: [1.0, 0.98, 0.94],
            intensity: 2.6,
            casts_shadow: true,
            shadow_bounds: None,
            shadow_bias: None,
        },
        ..Frame::default()
    };

    frame.surface_shaders.insert(1, wet_stone_shader());
    frame.surface_shaders.insert(2, turbulent_water_shader());
    frame.surface_shaders.insert(3, brushed_metal_shader());
    frame.surface_shaders.insert(4, forge_glow_shader());

    let mat_stone = WetStoneParams::default()
        .apply_to_material(Material::matte(0.55, 0.54, 0.52, 0.75), 1)
        .unwrap();
    let mat_water = TurbulentWaterParams::default()
        .apply_to_material(Material::matte(0.08, 0.20, 0.25, 0.08), 2)
        .unwrap();
    let mat_metal = BrushedMetalParams::default()
        .apply_to_material(Material::matte(0.82, 0.84, 0.86, 0.26), 3)
        .unwrap();
    let mat_forge = ForgeGlowParams::default()
        .apply_to_material(Material::matte(0.15, 0.12, 0.11, 0.85), 4)
        .unwrap();

    frame.instances.push(Instance::new(
        1,
        "wet_stone",
        Primitive::cube(0.5, 0.5, 0.5),
        Vec3::new(-1.8, 0.0, 0.0),
        mat_stone,
    ));
    frame.instances.push(Instance::new(
        2,
        "water",
        Primitive::cube(0.5, 0.5, 0.5),
        Vec3::new(-0.6, 0.0, 0.0),
        mat_water,
    ));
    frame.instances.push(Instance::new(
        3,
        "brushed_metal",
        Primitive::cube(0.5, 0.5, 0.5),
        Vec3::new(0.6, 0.0, 0.0),
        mat_metal,
    ));
    frame.instances.push(Instance::new(
        4,
        "forge_glow",
        Primitive::cube(0.5, 0.5, 0.5),
        Vec3::new(1.8, 0.0, 0.0),
        mat_forge,
    ));

    let ir1 = frame.ir_hash().unwrap();
    let img1 = renderer
        .render(&frame)
        .expect("all 4 presets compile and render");
    let img2 = renderer.render(&frame).expect("repeat render succeeds");
    assert_eq!(frame.ir_hash().unwrap(), ir1);
    assert_eq!(
        img1.rgba(),
        img2.rgba(),
        "identical ir_hash renders bit-exact pixels"
    );
}

/// #181 acceptance fixture: wet-stone floor under grazing light with planar reflections
/// toggled OFF vs ON, verifying grazing puddle/stone contrast, visible reflection delta,
/// and measured CPU render timing telemetry.
#[test]
fn wet_stone_grazing_light_and_planar_reflection_pass_delta() {
    let mut renderer = headless_renderer(160, 120);
    renderer.set_timing_enabled(true);

    let build_frame = |enable_reflection: bool| -> Frame {
        let mut f = Frame {
            elapsed_s: 0.75,
            camera: Camera {
                eye: Vec3::new(0.0, 0.85, 3.8),
                target: Vec3::new(0.0, 0.15, 0.0),
                up: Vec3::Y,
                fov_y_deg: 42.0,
                near: 0.1,
                far: 40.0,
            },
            environment: Environment {
                sky_top: [0.06, 0.09, 0.16],
                sky_horizon: [0.16, 0.22, 0.30],
                ground_color: [0.04, 0.04, 0.05],
                ambient_intensity: 0.35,
                fog_color: [0.0, 0.0, 0.0],
                fog_density: 0.0,
                transparent_background: false,
            },
            // Low grazing directional key light across the wet stone floor.
            sun: DirectionalLight {
                direction: Vec3::new(0.0, -0.22, -0.975).normalize(),
                color: [1.0, 0.94, 0.84],
                intensity: 3.4,
                casts_shadow: true,
                shadow_bounds: None,
                shadow_bias: None,
            },
            planar_reflection: if enable_reflection {
                Some(
                    PlanarReflectionConfig::new(0.0)
                        .with_resolution_scale(0.5)
                        .with_clip_bias(0.002)
                        .with_distortion_scale(0.04)
                        .with_filter_mips(3),
                )
            } else {
                None
            },
            ..Frame::default()
        };

        f.surface_shaders.insert(10, wet_stone_shader());
        let mut wet_mat = WetStoneParams {
            puddle_coverage: 0.55,
            puddle_scale: 1.1,
            wet_roughness: 0.05,
            dry_roughness: 0.82,
            wet_darken: 0.42,
            ripple_amp: 0.015,
            ripple_speed: 1.5,
            slope_dry_threshold: 0.7,
        }
        .apply_to_material(Material::matte(0.55, 0.53, 0.50, 0.8), 10)
        .unwrap();
        wet_mat.reflection_strength = 1.0;

        // Wet stone floor slab (top at y = 0.0).
        f.instances.push(Instance::new(
            1,
            "wet_floor",
            Primitive::cube(3.5, 0.05, 3.5),
            Vec3::new(0.0, -0.05, 0.0),
            wet_mat,
        ));
        // Bright warm beacon pillar standing on the floor to cast a clear reflection into puddles.
        let mut beacon = Material::matte(1.0, 0.45, 0.15, 0.3);
        beacon.emissive = [3.5, 1.4, 0.3];
        f.instances.push(Instance::new(
            2,
            "beacon",
            Primitive::cube(0.45, 0.7, 0.45),
            Vec3::new(0.0, 0.7, -0.4),
            beacon,
        ));
        f
    };

    // Warm up once, then measure OFF vs ON.
    let f_off = build_frame(false);
    let f_on = build_frame(true);
    let _ = renderer.render(&f_off).unwrap();
    let img_off = renderer.render(&f_off).unwrap();
    let timing_off = renderer
        .last_frame_timing()
        .expect("timing enabled OFF")
        .clone();

    let _ = renderer.render(&f_on).unwrap();
    let img_on = renderer.render(&f_on).unwrap();
    let timing_on = renderer
        .last_frame_timing()
        .expect("timing enabled ON")
        .clone();

    assert!(timing_off.cpu.total_wall_ms > 0.0);
    assert!(timing_on.cpu.total_wall_ms > 0.0);

    // Inspect the lower floor region (rows 72..114, cols 20..140):
    // 1. Grazing contrast across wet puddles vs dry stone patches.
    // 2. Reflection ON vs OFF produces a clear measurable pixel delta on the wet floor.
    let mut min_luma = 255.0_f64;
    let mut max_luma = 0.0_f64;
    let mut diff_sum = 0u64;
    let mut diff_px = 0u64;
    let mut floor_px = 0u64;
    for y in 72..114u32 {
        for x in 20..140u32 {
            let a = px_rgb(&img_off, x, y);
            let b = px_rgb(&img_on, x, y);
            let la = luma_u8(a);
            if la < min_luma {
                min_luma = la;
            }
            if la > max_luma {
                max_luma = la;
            }
            let d = u64::from(a[0].abs_diff(b[0]))
                + u64::from(a[1].abs_diff(b[1]))
                + u64::from(a[2].abs_diff(b[2]));
            diff_sum += d;
            if d > 6 {
                diff_px += 1;
            }
            floor_px += 1;
        }
    }
    let grazing_contrast = max_luma - min_luma;
    let mean_diff = (diff_sum as f64) / ((floor_px * 3) as f64);
    assert!(
        grazing_contrast > 30.0,
        "wet-stone floor under grazing light must exhibit strong wet/dry contrast (got {grazing_contrast:.1})"
    );
    assert!(
        diff_px > 200 && mean_diff > 1.5,
        "planar reflection ON vs OFF must visibly reflect into wet puddles (diff_px={diff_px}, mean_diff={mean_diff:.2})"
    );
}

/// #181 acceptance fixture: forge-glow hot core legibility under AgX tone mapping,
/// HDR bloom, and a second planar-reflected view.
#[test]
fn forge_glow_hot_core_remains_legible_under_agx_bloom_and_planar_reflection() {
    let mut renderer = headless_renderer(160, 120);

    let build_frame = |bloom: bool, reflection: bool| -> Frame {
        let mut f = Frame {
            elapsed_s: 0.4,
            camera: Camera {
                eye: Vec3::new(0.0, 0.9, 3.6),
                target: Vec3::new(0.0, 0.35, 0.0),
                up: Vec3::Y,
                fov_y_deg: 42.0,
                near: 0.1,
                far: 40.0,
            },
            environment: Environment {
                sky_top: [0.01, 0.01, 0.02],
                sky_horizon: [0.02, 0.02, 0.03],
                ground_color: [0.01, 0.01, 0.01],
                ambient_intensity: 0.12,
                fog_color: [0.0, 0.0, 0.0],
                fog_density: 0.0,
                transparent_background: false,
            },
            sun: DirectionalLight {
                direction: Vec3::new(-0.3, -0.8, -0.5).normalize(),
                color: [0.9, 0.9, 1.0],
                intensity: 0.5,
                casts_shadow: false,
                shadow_bounds: None,
                shadow_bias: None,
            },
            post_fx: PostFxConfig {
                hdr_pipeline: true,
                tonemap: TonemapMode::AgX,
                exposure: 1.0,
                bloom: if bloom {
                    BloomConfig {
                        enabled: true,
                        threshold: 1.0,
                        soft_knee: 0.5,
                        intensity: 0.45,
                        mip_levels: 4,
                        spread: 1.0,
                    }
                } else {
                    BloomConfig::default()
                },
                ..PostFxConfig::default()
            },
            planar_reflection: if reflection {
                Some(
                    PlanarReflectionConfig::new(0.0)
                        .with_resolution_scale(0.5)
                        .with_clip_bias(0.002)
                        .with_distortion_scale(0.02)
                        .with_filter_mips(2),
                )
            } else {
                None
            },
            ..Frame::default()
        };

        f.surface_shaders.insert(20, forge_glow_shader());
        let forge_mat = ForgeGlowParams::default()
            .apply_to_material(Material::matte(0.20, 0.15, 0.13, 0.88), 20)
            .unwrap();
        // Forge slab centered at (0, 0.85, 0) with half-extents (0.75, 0.65, 0.12)
        // so its center (`local_pos.xy = 0`) is incandescent hot core and its corners are dark crust.
        f.instances.push(Instance::new(
            1,
            "forge_slab",
            Primitive::cube(0.75, 0.65, 0.12),
            Vec3::new(0.0, 0.85, 0.0),
            forge_mat,
        ));
        // Mirror-smooth dark stone floor at y = 0.0 to catch the reflected forge core.
        let mut floor_mat = Material::matte(0.08, 0.08, 0.09, 0.05);
        floor_mat.reflection_strength = 1.0;
        f.instances.push(Instance::new(
            2,
            "dark_floor",
            Primitive::cube(3.5, 0.05, 3.5),
            Vec3::new(0.0, -0.05, 0.0),
            floor_mat,
        ));
        f
    };

    let img_no_fx = renderer.render(&build_frame(false, false)).unwrap();
    let img_full = renderer.render(&build_frame(true, true)).unwrap();

    // 1. Hot core vs mid-ember vs outer char crust legibility under AgX + bloom:
    //    Sample center of forge slab (x=80, y=42), mid-radius (x=96, y=42), and outer crust (x=108, y=26).
    let core_luma = luma_u8(px_rgb(&img_full, 80, 42));
    let mid_luma = luma_u8(px_rgb(&img_full, 96, 42));
    let crust_luma = luma_u8(px_rgb(&img_full, 108, 26));
    assert!(
        core_luma > mid_luma + 15.0 && mid_luma > crust_luma + 15.0,
        "forge core must stay legible under AgX+bloom (core={core_luma:.1}, mid={mid_luma:.1}, crust={crust_luma:.1})"
    );

    // 2. Bloom halo lifts dark sky just above/beside the forge slab (`x=122, y=42`).
    let halo_no_bloom = luma_u8(px_rgb(&img_no_fx, 122, 42));
    let halo_bloom = luma_u8(px_rgb(&img_full, 122, 42));
    assert!(
        halo_bloom > halo_no_bloom + 3.0,
        "bloom must visibly lift halo pixels outside hot core (no_bloom={halo_no_bloom:.1}, bloom={halo_bloom:.1})"
    );

    // 3. Planar reflection reflects the warm forge glow onto the dark floor below (`y=82..112, x=60..100`).
    let mut refl_red_sum = 0u64;
    let mut base_red_sum = 0u64;
    let mut count = 0u64;
    for y in 82..112u32 {
        for x in 60..100u32 {
            refl_red_sum += u64::from(px_rgb(&img_full, x, y)[0]);
            base_red_sum += u64::from(px_rgb(&img_no_fx, x, y)[0]);
            count += 1;
        }
    }
    let mean_refl_red = (refl_red_sum as f64) / (count as f64);
    let mean_base_red = (base_red_sum as f64) / (count as f64);
    assert!(
        mean_refl_red > mean_base_red + 15.0,
        "planar reflection must clearly carry forge glow into floor (refl_r={mean_refl_red:.1}, base_r={mean_base_red:.1})"
    );
}
