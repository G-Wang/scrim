//! End-to-end Lavapipe GPU tests for opt-in built-in pass pre-warming
//! (`Renderer::warm_passes*`), per-family setup counters (`BuiltInPassSetupCounts`),
//! and CPU setup timing attribution (`CpuTimingBreakdown::pass_setup_ms` /
//! `surface_shader_compile_ms`, Issue #236).

use super::{
    BackendPref, BuiltInPassSetupCounts, BuiltInPassSetupTimings, CpuTimingBreakdown,
    FrameRenderStats, MAX_DIMENSION, MIN_SHADOW_SIZE, RenderConfig, Renderer, post_fx_tests,
};
use crate::ir::{
    BloomConfig, Camera, DirectionalLight, DirectionalLightFilter, DirectionalShadowCascadeConfig,
    Frame, Instance, Material, OccludedHighlightConfig, PlanarReflectionConfig, PointLight,
    PostFxConfig, PreparedFrame, Primitive, ReflectionProbeConfig, ReflectionProbeData,
    SkinInfluenceData, SkinPaletteData, SsgiConfig, SurfaceFieldConfig, TextureData,
    TransmissionConfig,
};
use crate::mesh::{SkinInfluence, build_cube};
use crate::surface_shader::SurfaceShaderData;
use scrim_core::glam::{Mat4, Vec3};

fn test_cfg(width: u32, height: u32, shadow_size: u32) -> RenderConfig {
    RenderConfig {
        width,
        height,
        shadow_size,
        backend: if cfg!(target_os = "macos") {
            BackendPref::Auto
        } else {
            BackendPref::Software
        },
    }
}

fn issue_236_two_plane_frame(hdr: bool, reflect: bool) -> Frame {
    let mut f = Frame::default();
    f.camera.eye = Vec3::new(0.0, 3.0, 1.0);
    f.camera.target = Vec3::ZERO;
    f.sun.casts_shadow = false;
    f.post_fx.hdr_pipeline = hdr;
    f.planar_reflection = reflect.then(PlanarReflectionConfig::default);
    let mut m0 = Material::matte_srgb(0.4, 0.3, 0.1, 0.6);
    m0.reflection_strength = if reflect { 0.5 } else { 0.0 };
    let m1 = Material::matte_srgb(0.4, 0.3, 0.1, 0.6);
    f.instances.push(Instance::new(
        1,
        "base",
        Primitive::plane(6.0, 6.0),
        Vec3::ZERO,
        m0,
    ));
    f.instances.push(Instance::new(
        2,
        "patch",
        Primitive::plane(2.0, 2.0),
        Vec3::Y * 0.5,
        m1,
    ));
    f
}

#[test]
fn issue_236_hdr_and_planar_lazy_vs_prewarmed_exact_counters_and_pixel_parity() {
    let cfg = test_cfg(320, 180, 512);
    let mut r_lazy = Renderer::new(cfg).unwrap();
    r_lazy.set_timing_enabled(true);

    let stages = [
        (false, false),
        (true, false),
        (true, true),
        (false, false),
        (true, true),
    ];
    let mut lazy_hdr_planar_img = None;

    for (stage_idx, &(hdr, reflect)) in stages.iter().enumerate() {
        let f = issue_236_two_plane_frame(hdr, reflect);
        let warm_ss = r_lazy.warm_surface_shaders(&f).unwrap();
        assert_eq!(
            (warm_ss.referenced_modules, warm_ss.referenced_pipelines),
            (0, 0)
        );
        assert_eq!(r_lazy.frame_rendering_telemetry(&f).hdr_active, hdr);

        for draw_idx in 0..2 {
            let img = r_lazy.render(&f).unwrap();
            let stats = r_lazy.last_render_stats().unwrap().clone();
            let timing = r_lazy.last_frame_timing().unwrap().clone();
            assert_eq!(stats.surface_shader_module_misses, 0);
            assert_eq!(stats.surface_shader_pipeline_misses, 0);
            assert_eq!(timing.cpu.surface_shader_compile_ms, 0.0);
            assert_eq!(stats.reflection_passes > 0, reflect);
            assert!(timing.cpu.pass_setup_ms >= 0.0 && timing.cpu.pass_setup_ms.is_finite());
            assert_eq!(
                timing.cpu.pass_setup_ms,
                timing.cpu.pass_setup_breakdown.total_ms
            );
            assert!(
                timing.cpu.upload_prep_ms
                    >= timing.cpu.pass_setup_ms + timing.cpu.surface_shader_compile_ms
            );

            match (stage_idx, draw_idx) {
                (1, 0) => {
                    // First HDR draw builds HdrState pipelines + targets lazily.
                    assert_eq!(stats.pass_setup.hdr_pipelines_built, 1);
                    assert_eq!(stats.pass_setup.hdr_targets_resized, 1);
                    assert_eq!(stats.pass_setup.planar_reflection_pipelines_built, 0);
                    assert_eq!(stats.pass_setup.planar_reflection_targets_resized, 0);
                    assert_eq!(
                        timing.cpu.pass_setup_breakdown.hdr_ms,
                        timing.cpu.pass_setup_ms
                    );
                    assert_eq!(timing.cpu.pass_setup_breakdown.planar_reflection_ms, 0.0);
                }
                (2, 0) => {
                    // First planar draw builds PlanarReflectionState lazily while HDR stays warm.
                    assert_eq!(stats.pass_setup.hdr_pipelines_built, 0);
                    assert_eq!(stats.pass_setup.hdr_targets_resized, 0);
                    assert_eq!(stats.pass_setup.planar_reflection_pipelines_built, 1);
                    assert_eq!(stats.pass_setup.planar_reflection_targets_resized, 1);
                    assert_eq!(stats.pass_setup.shadow_bind_group_rebuilds, 1);
                    assert_eq!(timing.cpu.pass_setup_breakdown.hdr_ms, 0.0);
                    lazy_hdr_planar_img = Some(img);
                }
                _ => {
                    // Steady draws, LDR stage, and re-enabling both in process perform zero setup.
                    assert!(
                        stats.pass_setup.is_empty(),
                        "stage={stage_idx} draw={draw_idx} unexpectedly ran pass setup: {:?}",
                        stats.pass_setup
                    );
                    assert_eq!(timing.cpu.pass_setup_ms, 0.0);
                    assert_eq!(
                        timing.cpu.pass_setup_breakdown,
                        BuiltInPassSetupTimings::default()
                    );
                }
            }
        }
    }

    // Pre-warmed renderer: prepare HDR + planar passes BEFORE frame 0.
    let mut r_warm = Renderer::new(cfg).unwrap();
    r_warm.set_timing_enabled(true);
    let hdr_planar = issue_236_two_plane_frame(true, true);

    let w1 = r_warm.warm_passes(&hdr_planar).unwrap();
    assert_eq!(w1.target_size, [320, 180]);
    assert!(!w1.is_noop());
    assert_eq!(w1.counts.hdr_pipelines_built, 1);
    assert_eq!(w1.counts.hdr_targets_resized, 1);
    assert_eq!(w1.counts.planar_reflection_pipelines_built, 1);
    assert_eq!(w1.counts.planar_reflection_targets_resized, 1);
    assert_eq!(w1.counts.shadow_bind_group_rebuilds, 1);
    assert_eq!(w1.total_pipelines_built(), 2);
    assert_eq!(w1.total_targets_resized(), 2);
    assert!(w1.cpu_ms.total_ms >= 0.0 && w1.cpu_ms.total_ms.is_finite());
    assert_eq!(w1.cpu_ms.refraction_ms, 0.0);
    assert_eq!(w1.cpu_ms.shadow_atlas_ms, 0.0);
    assert_eq!(w1.cpu_ms.skin_pipelines_ms, 0.0);
    assert_eq!(w1.cpu_ms.highlight_ms, 0.0);

    // Pre-warming must NOT submit a frame, advance frame_seq, or touch last-frame observers.
    assert!(r_warm.last_render_stats().is_none());
    assert!(r_warm.last_shadow_diagnostics().is_empty());
    assert!(r_warm.last_surface_shader_misses().is_none());
    assert!(r_warm.last_frame_timing().is_none());

    // Second identical warm call is an exact no-op.
    let w2 = r_warm.warm_passes(&hdr_planar).unwrap();
    assert!(w2.is_noop());
    assert_eq!(w2.counts, BuiltInPassSetupCounts::default());
    assert_eq!(w2.cpu_ms, BuiltInPassSetupTimings::default());
    assert!(r_warm.last_render_stats().is_none());
    assert!(r_warm.last_surface_shader_misses().is_none());
    assert!(r_warm.last_frame_timing().is_none());

    // First live draw hits 0 built-in pass setup, 0 custom misses, frame_seq == 1, and bit-exact pixels!
    let warm_img = r_warm.render(&hdr_planar).unwrap();
    let stats = r_warm.last_render_stats().unwrap();
    let timing = r_warm.last_frame_timing().unwrap();
    assert_eq!(timing.frame_seq, 1);
    assert_eq!(timing.sample_count, 1);
    assert!(stats.pass_setup.is_empty(), "{:?}", stats.pass_setup);
    assert_eq!(stats.surface_shader_module_misses, 0);
    assert_eq!(stats.surface_shader_pipeline_misses, 0);
    assert_eq!(stats.reflection_passes, 1);
    assert_eq!(timing.cpu.pass_setup_ms, 0.0);
    assert_eq!(timing.cpu.surface_shader_compile_ms, 0.0);
    assert_eq!(
        warm_img.rgba(),
        lazy_hdr_planar_img.unwrap().rgba(),
        "pre-warmed HDR + planar frame must match lazy draw pixels bit-for-bit"
    );
}

#[test]
fn warm_passes_for_size_resizes_only_size_dependent_targets_with_zero_pipeline_rebuilds() {
    let mut renderer = Renderer::new(test_cfg(96, 64, MIN_SHADOW_SIZE)).unwrap();
    renderer.set_timing_enabled(true);

    let cube = build_cube(Vec3::splat(0.35));
    let influences = vec![
        SkinInfluence {
            joints: [0, 0, 0, 0],
            weights: [1.0, 0.0, 0.0, 0.0],
        };
        cube.vertices.len()
    ];

    let mut frame = Frame {
        camera: Camera {
            eye: Vec3::new(0.0, 2.2, 5.0),
            target: Vec3::new(0.0, 0.3, 0.0),
            up: Vec3::Y,
            fov_y_deg: 48.0,
            near: 0.1,
            far: 60.0,
        },
        sun: DirectionalLight {
            direction: Vec3::new(-0.35, -0.85, -0.4).normalize(),
            color: [1.0, 0.96, 0.9],
            intensity: 2.0,
            casts_shadow: true,
            shadow_bounds: None,
            shadow_bias: None,
            shadow_cascade: Some(DirectionalShadowCascadeConfig::new(8.0)),
            light_filter: None,
        },
        post_fx: PostFxConfig {
            hdr_pipeline: true,
            bloom: BloomConfig {
                enabled: true,
                intensity: 0.25,
                mip_levels: 3,
                ..BloomConfig::default()
            },
            ssgi: SsgiConfig {
                enabled: true,
                intensity: 0.4,
                ..SsgiConfig::default()
            },
            ..PostFxConfig::default()
        },
        planar_reflection: Some(PlanarReflectionConfig {
            plane_y: 0.0,
            resolution_scale: 0.5,
            filter_mips: 2,
            ..PlanarReflectionConfig::default()
        }),
        occluded_highlight: Some(OccludedHighlightConfig {
            ids: vec![2],
            color: [0.2, 0.9, 1.0],
            opacity: 0.65,
            depth_threshold: 0.01,
        }),
        point_lights: vec![PointLight {
            position: Vec3::new(1.5, 2.0, 1.5),
            color: [1.0, 0.85, 0.6],
            intensity: 4.0,
            range: 12.0,
            casts_shadow: true,
        }],
        ..Frame::default()
    };
    frame.custom_meshes.insert("skin_cube".into(), cube);
    frame.skin_influences.insert(
        "skin_cube".into(),
        SkinInfluenceData::new(influences).unwrap(),
    );
    frame.skin_palettes.insert(
        1,
        SkinPaletteData::new(vec![Mat4::IDENTITY.to_cols_array()]).unwrap(),
    );
    let mut floor_mat = Material::matte(0.4, 0.45, 0.5, 0.25);
    floor_mat.reflection_strength = 0.6;
    frame.instances.push(Instance::new(
        1,
        "floor",
        Primitive::plane(8.0, 8.0),
        Vec3::ZERO,
        floor_mat,
    ));
    frame.instances.push(
        Instance::new(
            2,
            "skinned_prop",
            Primitive::Custom("skin_cube".into()),
            Vec3::new(-0.8, 0.45, 0.0),
            Material::matte(0.8, 0.35, 0.25, 0.5),
        )
        .with_skin_palette(1),
    );
    let glass = Material::matte(0.85, 0.92, 0.98, 0.08).with_transmission(TransmissionConfig {
        factor: 0.85,
        ior: 1.5,
        thickness: 0.1,
        attenuation_color: [0.95, 0.98, 1.0],
        attenuation_distance: None,
    });
    frame.instances.push(Instance::new(
        3,
        "glass_pane",
        Primitive::cube(0.4, 0.5, 0.05),
        Vec3::new(0.8, 0.5, 0.4),
        glass,
    ));

    let prepared = PreparedFrame::prepare(&frame).unwrap();

    // 1. Warm every active built-in pass family at 160x90 (differs from cfg 96x64).
    let w1 = renderer
        .warm_passes_for_size_prepared(&prepared, 160, 90)
        .unwrap();
    assert_eq!(w1.target_size, [160, 90]);
    assert_eq!(w1.counts.hdr_pipelines_built, 1);
    assert_eq!(w1.counts.hdr_targets_resized, 1);
    assert_eq!(w1.counts.refraction_targets_resized, 1);
    // Planar reflection built both mirrored Pass 0r pipelines + blur mip pipeline.
    assert_eq!(w1.counts.planar_reflection_pipelines_built, 2);
    assert_eq!(w1.counts.planar_reflection_targets_resized, 1);
    assert_eq!(w1.counts.sun_shadow_targets_resized, 1);
    assert_eq!(w1.counts.point_shadow_targets_resized, 1);
    // SkinState base + HDR skin + planar-reflection skin.
    assert_eq!(w1.counts.skin_pipelines_built, 3);
    // Highlight base/rigid + skinned silhouette.
    assert_eq!(w1.counts.highlight_pipelines_built, 2);
    assert_eq!(w1.counts.highlight_targets_resized, 1);
    assert_eq!(w1.counts.shadow_bind_group_rebuilds, 1);

    // 2. Repeat at same 160x90 -> exact no-op.
    let w2 = renderer.warm_passes_for_size(&frame, 160, 90).unwrap();
    assert!(w2.is_noop(), "{w2:?}");
    assert_eq!(w2.cpu_ms, BuiltInPassSetupTimings::default());

    // 3. Live render_to_view_prepared at 160x90 -> zero built-in pass setup and all passes execute!
    let (_t1, v1) = post_fx_tests::make_target(&renderer.device, renderer.target_format, 160, 90);
    renderer
        .render_to_view_prepared(&prepared, &v1, 160, 90)
        .unwrap();
    let s1 = renderer.last_render_stats().unwrap().clone();
    let t1 = renderer.last_frame_timing().unwrap().clone();
    assert!(s1.pass_setup.is_empty(), "{:?}", s1.pass_setup);
    assert_eq!(t1.cpu.pass_setup_ms, 0.0);
    assert_eq!(s1.reflection_passes, 1);
    assert_eq!(s1.refraction_passes, 1);
    assert!(s1.point_shadow_passes > 0);
    assert_eq!(s1.shadow_passes, 2);

    // 4. Resize to 224x126 -> ZERO pipelines rebuilt, ONLY size-dependent targets resized!
    let w_resize = renderer
        .warm_passes_for_size_prepared(&prepared, 224, 126)
        .unwrap();
    assert_eq!(w_resize.target_size, [224, 126]);
    assert_eq!(
        w_resize.total_pipelines_built(),
        0,
        "viewport resize must never rebuild pipelines: {w_resize:?}"
    );
    assert_eq!(w_resize.counts.hdr_targets_resized, 1);
    assert_eq!(w_resize.counts.refraction_targets_resized, 1);
    assert_eq!(w_resize.counts.planar_reflection_targets_resized, 1);
    assert_eq!(w_resize.counts.highlight_targets_resized, 1);
    assert_eq!(w_resize.counts.sun_shadow_targets_resized, 0);
    assert_eq!(w_resize.counts.point_shadow_targets_resized, 0);
    assert_eq!(w_resize.counts.shadow_bind_group_rebuilds, 1);

    // Last-frame stats and frame_seq remain untouched by warm_passes_for_size!
    assert_eq!(renderer.last_render_stats(), Some(&s1));
    assert_eq!(renderer.last_frame_timing(), Some(&t1));

    // 5. Live render_to_view_prepared at 224x126 -> zero built-in pass setup!
    let (_t2, v2) = post_fx_tests::make_target(&renderer.device, renderer.target_format, 224, 126);
    renderer
        .render_to_view_prepared(&prepared, &v2, 224, 126)
        .unwrap();
    let s2 = renderer.last_render_stats().unwrap();
    let t2 = renderer.last_frame_timing().unwrap();
    assert!(s2.pass_setup.is_empty(), "{:?}", s2.pass_setup);
    assert_eq!(t2.cpu.pass_setup_ms, 0.0);
    assert_eq!(t2.frame_seq, 2);
}

#[test]
fn warm_passes_keeps_custom_shaders_separate_and_covers_sdr_transparent_highlight_and_blur_upgrade()
{
    // 1. SDR transparent_background + static & skinned translucent + custom SurfaceShader.
    let mut r = Renderer::new(test_cfg(96, 64, MIN_SHADOW_SIZE)).unwrap();
    r.set_timing_enabled(true);

    let cube = build_cube(Vec3::splat(0.3));
    let influences = vec![
        SkinInfluence {
            joints: [0, 0, 0, 0],
            weights: [1.0, 0.0, 0.0, 0.0],
        };
        cube.vertices.len()
    ];
    let shader = SurfaceShaderData::new(
        r#"
fn eval_surface(in: SurfaceInput) -> SurfaceOutput {
    var out = surface_output_from_input(in);
    out.albedo = vec3<f32>(0.25, 0.7, 0.4);
    out.alpha = 0.6;
    return out;
}
"#,
    )
    .unwrap();

    let mut frame = Frame::default();
    frame.environment.transparent_background = true;
    frame.custom_meshes.insert("skin_cube".into(), cube);
    frame.skin_influences.insert(
        "skin_cube".into(),
        SkinInfluenceData::new(influences).unwrap(),
    );
    frame.skin_palettes.insert(
        1,
        SkinPaletteData::new(vec![Mat4::IDENTITY.to_cols_array()]).unwrap(),
    );
    frame.surface_shaders.insert(7, shader);

    let mut static_translucent = Material::matte(0.8, 0.4, 0.2, 0.5);
    static_translucent.albedo[3] = 0.5;
    let mut skinned_translucent = Material::matte(0.2, 0.6, 0.8, 0.5);
    skinned_translucent.albedo[3] = 0.5;
    let custom_mat = Material::matte(0.5, 0.5, 0.5, 0.5).with_surface_shader(7, [[0.0; 4]; 4]);

    frame.instances.push(Instance::new(
        1,
        "static_glass",
        Primitive::cube(0.3, 0.3, 0.3),
        Vec3::new(-0.9, 0.0, 0.0),
        static_translucent,
    ));
    frame.instances.push(
        Instance::new(
            2,
            "skin_glass",
            Primitive::Custom("skin_cube".into()),
            Vec3::new(0.0, 0.0, 0.0),
            skinned_translucent,
        )
        .with_skin_palette(1),
    );
    frame.instances.push(Instance::new(
        3,
        "custom_card",
        Primitive::cube(0.3, 0.3, 0.3),
        Vec3::new(0.9, 0.0, 0.0),
        custom_mat,
    ));

    let warm = r.warm_passes(&frame).unwrap();
    assert_eq!(warm.counts.transparent_translucent_pipelines_built, 1);
    // Base SkinState + transparent_background translucent skin pipeline.
    assert_eq!(warm.counts.skin_pipelines_built, 2);
    // Custom SurfaceShader cache must NOT be touched by warm_passes.
    assert_eq!(r.surface_shader_cache_stats(), (0, 0, 0, 0));

    // Drawing without warm_surface_shaders reports 0 built-in pass setup and isolates custom compile!
    r.render(&frame).unwrap();
    let s1 = r.last_render_stats().unwrap().clone();
    let t1 = r.last_frame_timing().unwrap().clone();
    assert!(s1.pass_setup.is_empty(), "{:?}", s1.pass_setup);
    assert_eq!(t1.cpu.pass_setup_ms, 0.0);
    assert_eq!(s1.surface_shader_module_misses, 1);
    assert_eq!(s1.surface_shader_pipeline_misses, 1);
    assert!(
        t1.cpu.surface_shader_compile_ms >= 0.0
            && t1.cpu.surface_shader_compile_ms <= t1.cpu.upload_prep_ms
    );

    // Second draw hits 0 on BOTH built-in setup and custom surface shaders.
    r.render(&frame).unwrap();
    let s2 = r.last_render_stats().unwrap();
    let t2 = r.last_frame_timing().unwrap();
    assert!(s2.pass_setup.is_empty());
    assert_eq!(s2.surface_shader_module_misses, 0);
    assert_eq!(s2.surface_shader_pipeline_misses, 0);
    assert_eq!(t2.cpu.pass_setup_ms, 0.0);
    assert_eq!(t2.cpu.surface_shader_compile_ms, 0.0);

    // 2. SDR occluded_highlight depth upgrade + resize.
    let mut r_sdr = Renderer::new(test_cfg(96, 64, MIN_SHADOW_SIZE)).unwrap();
    let mut sdr_hl = Frame::default();
    sdr_hl.instances.push(Instance::new(
        10,
        "box",
        Primitive::cube(0.5, 0.5, 0.5),
        Vec3::ZERO,
        Material::matte(0.6, 0.4, 0.3, 0.5),
    ));
    sdr_hl.occluded_highlight = Some(OccludedHighlightConfig {
        ids: vec![10],
        color: [1.0, 0.8, 0.2],
        opacity: 0.7,
        depth_threshold: 0.01,
    });
    let w_hl = r_sdr.warm_passes(&sdr_hl).unwrap();
    assert_eq!(w_hl.counts.sdr_depth_resized, 1);
    assert_eq!(w_hl.counts.highlight_pipelines_built, 1);
    assert_eq!(w_hl.counts.highlight_targets_resized, 1);
    let w_hl_resize = r_sdr.warm_passes_for_size(&sdr_hl, 128, 80).unwrap();
    assert_eq!(w_hl_resize.total_pipelines_built(), 0);
    assert_eq!(w_hl_resize.counts.sdr_depth_resized, 1);
    assert_eq!(w_hl_resize.counts.highlight_targets_resized, 1);

    // 3. Lazy planar blur pipeline upgrade (`filter_mips: 0 -> 2`) builds only the blur pipeline.
    let mut r_blur = Renderer::new(test_cfg(128, 72, MIN_SHADOW_SIZE)).unwrap();
    let mut refl_frame = issue_236_two_plane_frame(true, true);
    let w_no_blur = r_blur.warm_passes(&refl_frame).unwrap();
    assert_eq!(w_no_blur.counts.planar_reflection_pipelines_built, 1);
    refl_frame.planar_reflection = Some(PlanarReflectionConfig {
        filter_mips: 2,
        ..PlanarReflectionConfig::default()
    });
    let w_with_blur = r_blur.warm_passes(&refl_frame).unwrap();
    assert_eq!(w_with_blur.counts.hdr_pipelines_built, 0);
    assert_eq!(w_with_blur.counts.hdr_targets_resized, 0);
    assert_eq!(w_with_blur.counts.planar_reflection_pipelines_built, 1);
    assert_eq!(w_with_blur.counts.planar_reflection_targets_resized, 1);
    assert_eq!(w_with_blur.counts.shadow_bind_group_rebuilds, 1);
    assert!(r_blur.warm_passes(&refl_frame).unwrap().is_noop());
}

#[test]
fn warm_passes_rejects_invalid_inputs_atomically_and_preserves_serde_defaults() {
    let mut renderer = Renderer::new(test_cfg(96, 64, MIN_SHADOW_SIZE)).unwrap();
    renderer.set_timing_enabled(true);

    // Establish baseline last-frame observers on an SDR draw (neither HDR nor planar created).
    let sdr = issue_236_two_plane_frame(false, false);
    renderer.render(&sdr).unwrap();
    let baseline_stats = renderer.last_render_stats().unwrap().clone();
    let baseline_timing = renderer.last_frame_timing().unwrap().clone();
    let baseline_shadow = renderer.last_shadow_diagnostics().to_vec();
    assert!(renderer.hdr.is_none());
    assert!(renderer.planar_reflection.is_none());

    // Invalid size (0 width and > MAX_DIMENSION).
    let hdr_planar = issue_236_two_plane_frame(true, true);
    assert_eq!(
        renderer
            .warm_passes_for_size(&hdr_planar, 0, 64)
            .unwrap_err()
            .code,
        "E-RENDER"
    );
    assert_eq!(
        renderer
            .warm_passes_for_size(&hdr_planar, MAX_DIMENSION + 1, 64)
            .unwrap_err()
            .code,
        "E-RENDER"
    );

    // Invalid mode combination (transparent_background + hdr_pipeline).
    let mut bad_mode = hdr_planar.clone();
    bad_mode.environment.transparent_background = true;
    assert_eq!(
        renderer.warm_passes(&bad_mode).unwrap_err().code,
        "E-RENDER"
    );

    // Invalid camera.
    let mut bad_cam = hdr_planar.clone();
    bad_cam.camera.fov_y_deg = 0.0;
    assert_eq!(renderer.warm_passes(&bad_cam).unwrap_err().code, "E-RENDER");

    // Failed warm calls must leave GPU state and last-frame observers 100% untouched.
    assert!(renderer.hdr.is_none());
    assert!(renderer.planar_reflection.is_none());
    assert_eq!(renderer.last_render_stats(), Some(&baseline_stats));
    assert_eq!(renderer.last_frame_timing(), Some(&baseline_timing));
    assert_eq!(
        renderer.last_shadow_diagnostics(),
        baseline_shadow.as_slice()
    );

    // Backward-compatible serde deserialization without the new fields.
    let mut stats_json = serde_json::to_value(FrameRenderStats::default()).unwrap();
    stats_json.as_object_mut().unwrap().remove("pass_setup");
    let decoded_stats: FrameRenderStats = serde_json::from_value(stats_json).unwrap();
    assert!(decoded_stats.pass_setup.is_empty());

    let mut cpu_json = serde_json::to_value(CpuTimingBreakdown::default()).unwrap();
    let cpu_obj = cpu_json.as_object_mut().unwrap();
    cpu_obj.remove("pass_setup_ms");
    cpu_obj.remove("surface_shader_compile_ms");
    cpu_obj.remove("pass_setup_breakdown");
    let decoded_cpu: CpuTimingBreakdown = serde_json::from_value(cpu_json).unwrap();
    assert_eq!(decoded_cpu.pass_setup_ms, 0.0);
    assert_eq!(decoded_cpu.surface_shader_compile_ms, 0.0);
    assert_eq!(
        decoded_cpu.pass_setup_breakdown,
        BuiltInPassSetupTimings::default()
    );
}

#[test]
fn live_unwarmed_hdr_refraction_planar_coalesces_group1_rebuild_and_matches_timing_buckets() {
    // Regression for P1-1 & P1-2: cold and resized live `draw_views` with HDR + refraction +
    // planar reflection must coalesce `@group(1)` rebuilds into a single rebuild (`== 1`, never 2)
    // and attribute target allocation strictly to `refraction_ms` while attributing `@group(1)`
    // rebuilds strictly to `other_ms`, matching `warm_passes` 1:1 while preserving lazy frustum
    // culling when all refractive instances are off-screen.
    let mut frame = issue_236_two_plane_frame(true, true);
    frame.camera.eye = Vec3::new(0.0, 2.0, 4.5);
    frame.camera.target = Vec3::new(0.0, 0.5, 0.0);
    frame.instances.push(Instance::new(
        3,
        "glass",
        Primitive::cube(0.5, 0.5, 0.15),
        Vec3::new(0.0, 0.7, 1.0),
        Material::matte(0.95, 0.98, 1.0, 0.08)
            .with_transmission(TransmissionConfig::new(0.85, 1.5, 0.25)),
    ));

    // 1. Cold unwarmed live render(): single @group(1) rebuild + matching bucket attribution.
    let mut live = Renderer::new(test_cfg(160, 90, MIN_SHADOW_SIZE)).unwrap();
    live.set_timing_enabled(true);
    let img_live = live.render(&frame).unwrap();
    let s_cold = live.last_render_stats().unwrap().clone();
    let t_cold = live.last_frame_timing().unwrap().clone();
    assert_eq!(s_cold.reflection_passes, 1);
    assert_eq!(s_cold.refraction_passes, 1);
    assert_eq!(s_cold.pass_setup.hdr_pipelines_built, 1);
    assert_eq!(s_cold.pass_setup.refraction_targets_resized, 1);
    assert_eq!(s_cold.pass_setup.planar_reflection_pipelines_built, 1);
    assert_eq!(
        s_cold.pass_setup.shadow_bind_group_rebuilds, 1,
        "cold HDR+planar+refraction draw must coalesce @group(1) into 1 rebuild: {:?}",
        s_cold.pass_setup
    );
    assert!(t_cold.cpu.pass_setup_breakdown.refraction_ms > 0.0);
    assert!(t_cold.cpu.pass_setup_breakdown.other_ms > 0.0);

    // Bit-exact pixel parity against pre-warmed renderer on the same HDR+planar+refraction frame.
    let mut warmed = Renderer::new(test_cfg(160, 90, MIN_SHADOW_SIZE)).unwrap();
    warmed.set_timing_enabled(true);
    let w = warmed.warm_passes(&frame).unwrap();
    assert_eq!(w.counts.refraction_targets_resized, 1);
    assert_eq!(w.counts.shadow_bind_group_rebuilds, 1);
    assert!(w.cpu_ms.refraction_ms > 0.0);
    assert!(w.cpu_ms.other_ms > 0.0);
    let img_warmed = warmed.render(&frame).unwrap();
    assert_eq!(img_live.rgba(), img_warmed.rgba());
    assert!(warmed.last_render_stats().unwrap().pass_setup.is_empty());

    // 2. Unwarmed live resize via render_to_view (160x90 -> 224x126): single @group(1) rebuild,
    // zero pipeline rebuilds, and consistent refraction_ms + other_ms attribution.
    let (_t2, v2) = post_fx_tests::make_target(&live.device, live.target_format, 224, 126);
    live.render_to_view(&frame, &v2, 224, 126).unwrap();
    let s_resize = live.last_render_stats().unwrap().clone();
    let t_resize = live.last_frame_timing().unwrap().clone();
    assert_eq!(s_resize.refraction_passes, 1);
    assert_eq!(s_resize.pass_setup.total_pipelines_built(), 0);
    assert_eq!(s_resize.pass_setup.hdr_targets_resized, 1);
    assert_eq!(s_resize.pass_setup.refraction_targets_resized, 1);
    assert_eq!(s_resize.pass_setup.planar_reflection_targets_resized, 1);
    assert_eq!(
        s_resize.pass_setup.shadow_bind_group_rebuilds, 1,
        "resized HDR+planar+refraction draw must coalesce @group(1) into 1 rebuild: {:?}",
        s_resize.pass_setup
    );
    assert!(t_resize.cpu.pass_setup_breakdown.refraction_ms > 0.0);
    assert!(t_resize.cpu.pass_setup_breakdown.other_ms > 0.0);

    // 3. Resize to 192x108 with the refractive cube behind the camera (frustum-culled):
    // lazy culling must skip refraction target allocation while still clearing stale @group(1).
    let mut culled = frame.clone();
    culled.instances[2].position = Vec3::new(0.0, 0.7, 50.0);
    let (_t3, v3) = post_fx_tests::make_target(&live.device, live.target_format, 192, 108);
    live.render_to_view(&culled, &v3, 192, 108).unwrap();
    let s_culled = live.last_render_stats().unwrap();
    assert_eq!(s_culled.refraction_passes, 0);
    assert_eq!(s_culled.pass_setup.refraction_targets_resized, 0);
    assert_eq!(s_culled.pass_setup.shadow_bind_group_rebuilds, 1);
    assert!(live.refraction_shadow_bind_group.is_none());

    // 4. Standalone refraction activation on an already-warm HDR+planar renderer (192x108):
    // proves refraction allocation lands in `refraction_ms` and the `@group(1)` rebuild lands in
    // `other_ms` with zero planar/HDR setup piggybacking.
    let (_t4, v4) = post_fx_tests::make_target(&live.device, live.target_format, 192, 108);
    live.render_to_view(&frame, &v4, 192, 108).unwrap();
    let s_refr_only = live.last_render_stats().unwrap();
    let t_refr_only = live.last_frame_timing().unwrap();
    assert_eq!(s_refr_only.refraction_passes, 1);
    assert_eq!(s_refr_only.pass_setup.hdr_targets_resized, 0);
    assert_eq!(s_refr_only.pass_setup.planar_reflection_targets_resized, 0);
    assert_eq!(s_refr_only.pass_setup.refraction_targets_resized, 1);
    assert_eq!(s_refr_only.pass_setup.shadow_bind_group_rebuilds, 1);
    assert!(t_refr_only.cpu.pass_setup_breakdown.refraction_ms > 0.0);
    assert!(t_refr_only.cpu.pass_setup_breakdown.other_ms > 0.0);
    assert_eq!(t_refr_only.cpu.pass_setup_breakdown.hdr_ms, 0.0);
    assert_eq!(
        t_refr_only.cpu.pass_setup_breakdown.planar_reflection_ms,
        0.0
    );
}

#[test]
fn warm_edge_cases_shader_first_timing_off_resource_bg_and_csm_upgrade() {
    // 1. warm_surface_shaders BEFORE warm_passes on a skinned custom shader (`skin_bgl` created
    // first while `skin` is still None): warm_passes must still build built-in skin pipelines.
    let cube = build_cube(Vec3::splat(0.3));
    let influences = vec![
        SkinInfluence {
            joints: [0, 0, 0, 0],
            weights: [1.0, 0.0, 0.0, 0.0],
        };
        cube.vertices.len()
    ];
    let shader = SurfaceShaderData::new(
        "fn eval_surface(in: SurfaceInput) -> SurfaceOutput { return surface_output_from_input(in); }",
    )
    .unwrap();
    let mut frame = Frame::default();
    frame.post_fx.hdr_pipeline = true;
    frame.custom_meshes.insert("skin_cube".into(), cube);
    frame.skin_influences.insert(
        "skin_cube".into(),
        SkinInfluenceData::new(influences).unwrap(),
    );
    frame.skin_palettes.insert(
        1,
        SkinPaletteData::new(vec![Mat4::IDENTITY.to_cols_array()]).unwrap(),
    );
    frame.surface_shaders.insert(9, shader);
    frame.instances.push(
        Instance::new(
            1,
            "skinned_custom",
            Primitive::Custom("skin_cube".into()),
            Vec3::new(0.0, 0.5, 0.0),
            Material::matte(0.5, 0.6, 0.7, 0.4).with_surface_shader(9, [[0.0; 4]; 4]),
        )
        .with_skin_palette(1),
    );

    let mut r1 = Renderer::new(test_cfg(96, 64, MIN_SHADOW_SIZE)).unwrap();
    r1.set_timing_enabled(true);
    let sw = r1.warm_surface_shaders(&frame).unwrap();
    assert_eq!(sw.compiled_pipelines, 1);
    assert!(r1.skin_bgl.is_some());
    assert!(r1.skin.is_none());

    let pw = r1.warm_passes(&frame).unwrap();
    assert_eq!(pw.counts.hdr_pipelines_built, 1);
    assert_eq!(pw.counts.skin_pipelines_built, 2); // base + HDR

    r1.render(&frame).unwrap();
    let s1 = r1.last_render_stats().unwrap();
    let t1 = r1.last_frame_timing().unwrap();
    assert!(s1.pass_setup.is_empty(), "{:?}", s1.pass_setup);
    assert_eq!(s1.surface_shader_module_misses, 0);
    assert_eq!(s1.surface_shader_pipeline_misses, 0);
    assert_eq!(t1.cpu.pass_setup_ms, 0.0);
    assert_eq!(t1.cpu.surface_shader_compile_ms, 0.0);

    // 2. Timing disabled (`set_timing_enabled(false)`): pass_setup counts still record accurately
    // while `last_frame_timing()` stays `None`.
    let mut r2 = Renderer::new(test_cfg(96, 64, MIN_SHADOW_SIZE)).unwrap();
    assert!(!r2.timing_enabled());
    let hdr_planar = issue_236_two_plane_frame(true, true);
    r2.render(&hdr_planar).unwrap();
    assert!(r2.last_frame_timing().is_none());
    let s2 = r2.last_render_stats().unwrap();
    assert_eq!(s2.pass_setup.hdr_pipelines_built, 1);
    assert_eq!(s2.pass_setup.planar_reflection_pipelines_built, 1);
    assert_eq!(s2.pass_setup.shadow_bind_group_rebuilds, 1);

    // 3. Resource-only @group(1) refreshes (`sun.light_filter`, `surface_field`, `reflection_probe`)
    // on an already-warm HDR renderer must NOT increment `pass_setup.shadow_bind_group_rebuilds`.
    let mut res_frame = hdr_planar.clone();
    res_frame.sun.casts_shadow = true;
    res_frame.textures.insert(
        10,
        TextureData::from_rgba_srgb(2, 2, [[255u8, 200, 120, 255]; 4].concat()).unwrap(),
    );
    res_frame.textures.insert(
        11,
        TextureData::from_rgba_linear(2, 2, [[128u8, 64, 32, 255]; 4].concat()).unwrap(),
    );
    res_frame.sun = res_frame.sun.with_light_filter(DirectionalLightFilter::new(
        10,
        Vec3::new(0.0, 2.0, 0.0),
        Vec3::X * 4.0,
        Vec3::Z * 4.0,
    ));
    res_frame.surface_field = Some(SurfaceFieldConfig::world_xz(11, [-4.0, -4.0], [4.0, 4.0]));
    let probe = ReflectionProbeData::from_linear_env_fn(16, 2, |_| [0.2, 0.3, 0.4]).unwrap();
    res_frame.reflection_probe = Some(ReflectionProbeConfig::new(Vec3::Y, probe));
    r2.render(&res_frame).unwrap();
    assert!(r2.bound_sun_filter_upload_id.is_some());
    assert!(r2.bound_surface_field_upload_id.is_some());
    assert!(r2.reflection_probe_cache.is_some());
    let s3 = r2.last_render_stats().unwrap();
    assert!(
        s3.pass_setup.is_empty(),
        "resource-only @group(1) upload/refresh must not count as built-in pass setup: {:?}",
        s3.pass_setup
    );

    // 4. In-place single-map -> 2-split CSM upgrade on an already-warm shadowed renderer.
    res_frame.sun.shadow_cascade = Some(DirectionalShadowCascadeConfig::new(8.0));
    r2.render(&res_frame).unwrap();
    let s4 = r2.last_render_stats().unwrap();
    assert_eq!(s4.shadow_passes, 2);
    assert_eq!(s4.pass_setup.sun_shadow_targets_resized, 1);
    assert_eq!(s4.pass_setup.shadow_bind_group_rebuilds, 1);
    assert_eq!(s4.pass_setup.total_pipelines_built(), 0);
    r2.render(&res_frame).unwrap();
    assert!(r2.last_render_stats().unwrap().pass_setup.is_empty());
}
