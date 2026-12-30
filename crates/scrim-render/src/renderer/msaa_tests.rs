//! End-to-end Lavapipe GPU and capability-probe tests for opt-in stateless
//! 4× hardware MSAA (`PostFxConfig::msaa_samples = 1 | 4`, Issue #156).

use super::*;
use crate::ir::{
    Camera, ContactAoConfig, DirectionalLight, DofConfig, Environment, Frame, Instance,
    LocalFogVolume, Material, OccludedHighlightConfig, OutlineConfig, PlanarReflectionConfig,
    PostFxConfig, PreparedFrame, Primitive, SkinInfluenceData, SkinPaletteData, SsgiConfig,
    SunShaftsConfig, TonemapMode, TransmissionConfig,
};
use crate::mesh::{MeshData, SkinInfluence, Vertex, build_cube};
use crate::multiview::{
    InstanceSelection, MultiviewCapture, MultiviewConfig, ViewCamera, ViewSpec,
};
use crate::surface_shader::SurfaceShaderData;
use scrim_core::glam::{Mat4, Vec3};
use scrim_math::{dmath, spatial};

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
    .expect("renderer init")
}

fn attach_rigid_skin_cube(frame: &mut Frame, mesh_name: &str, half_extents: Vec3, palette_id: u64) {
    let cube = build_cube(half_extents);
    let influences = vec![SkinInfluence::rigid(0); cube.vertices.len()];
    frame.custom_meshes.insert(mesh_name.into(), cube);
    frame.skin_influences.insert(
        mesh_name.into(),
        SkinInfluenceData::new(influences).expect("skin influences"),
    );
    frame.skin_palettes.insert(
        palette_id,
        SkinPaletteData::new(vec![Mat4::IDENTITY.to_cols_array()]).expect("skin palette"),
    );
}

fn assert_skin_msaa_all_none(renderer: &Renderer) {
    let skin = renderer
        .skin
        .as_ref()
        .expect("skin state initialized for skinned scene");
    assert!(skin.msaa_opaque_pipeline.is_none());
    assert!(skin.msaa_translucent_pipeline.is_none());
    assert!(skin.msaa_transparent_translucent_pipeline.is_none());
    assert!(skin.msaa_hdr_opaque_pipeline.is_none());
    assert!(skin.msaa_hdr_translucent_pipeline.is_none());
}

/// Astro's 12-bar subpixel lead-strip fixture (Issue #156), parameterized across HDR/SDR.
fn astro_window_frame(
    hdr_pipeline: bool,
    msaa_samples: u32,
    spatial_aa: bool,
    dx: f32,
    bar_width_px: f32,
) -> Frame {
    const H: u32 = 180;
    const PITCH: f32 = 4.0 / H as f32;
    const N: u32 = 12;
    let pan = dx * PITCH * Vec3::X;
    let sky_emissive = if hdr_pipeline { 2.0 } else { 1.0 };
    let mut f = Frame {
        camera: Camera {
            eye: pan + 2.0 * Vec3::Z,
            target: pan,
            up: Vec3::Y,
            fov_y_deg: 90.0,
            near: 0.1,
            far: 50.0,
        },
        environment: Environment {
            sky_top: [0.0; 3],
            sky_horizon: [0.0; 3],
            ground_color: [0.0; 3],
            ambient_intensity: 0.0,
            fog_color: [0.0; 3],
            fog_density: 0.0,
            transparent_background: false,
        },
        sun: DirectionalLight {
            direction: Vec3::Y,
            color: [0.0; 3],
            intensity: 0.0,
            casts_shadow: false,
            ..DirectionalLight::default()
        },
        post_fx: PostFxConfig {
            hdr_pipeline,
            tonemap: if hdr_pipeline {
                TonemapMode::AgX
            } else {
                TonemapMode::Aces
            },
            msaa_samples,
            ..PostFxConfig::default()
        },
        ..Frame::default()
    };
    f.post_fx.spatial_aa.enabled = spatial_aa;
    f.instances.push(
        Instance::new(
            1,
            "sky",
            Primitive::cube(10.0, 8.0, 0.1),
            -Vec3::Z * 0.4,
            Material {
                emissive: [sky_emissive; 3],
                ..Default::default()
            },
        )
        .with_cast_shadow(false),
    );
    for i in 0..N {
        let x = (i as f32 - 5.5) * 20.0;
        f.instances.push(
            Instance::new(
                u64::from(i) + 2,
                "lead",
                Primitive::cube(bar_width_px * 0.5 * PITCH, 3.0, 0.0004),
                Vec3::X * x * PITCH,
                Material {
                    emissive: [0.003; 3],
                    ..Default::default()
                },
            )
            .with_cast_shadow(false),
        );
    }
    f
}

fn measure_bar_contrast(img: &RenderedImage) -> f32 {
    let w = img.width();
    let mid_y = img.height() / 2;
    let sky = u32::from(img.pixel(1, mid_y).unwrap()[0]).max(1);
    let sum: u32 = (0..w)
        .map(|x| sky.saturating_sub(u32::from(img.pixel(x, mid_y).unwrap()[0])))
        .sum();
    sum as f32 / (sky * 12) as f32
}

fn measure_refraction_edge(img: &RenderedImage) -> (u8, u8, u32) {
    let y = img.height() / 2;
    let x_lo = img.width() * 11 / 32;
    let x_hi = img.width() * 21 / 32;
    let red_left = img.pixel(x_lo, y).unwrap()[0];
    let red_right = img.pixel(x_hi, y).unwrap()[0];
    let mid = ((u16::from(red_left) + u16::from(red_right)) / 2) as u8;
    let mut edge = x_hi;
    for x in x_lo..=x_hi {
        if img.pixel(x, y).unwrap()[0] < mid {
            edge = x;
            break;
        }
    }
    (red_left, red_right, edge)
}

#[test]
fn msaa_1x_zero_overhead_and_vram_release_on_4x_to_1x_toggle() {
    let mut r = test_renderer(128, 96);

    let mut frame = Frame {
        camera: Camera {
            eye: Vec3::new(0.0, 0.0, 4.0),
            target: Vec3::ZERO,
            up: Vec3::Y,
            fov_y_deg: 50.0,
            near: 0.1,
            far: 40.0,
        },
        sun: DirectionalLight {
            casts_shadow: false,
            ..DirectionalLight::default()
        },
        ..Frame::default()
    };
    attach_rigid_skin_cube(&mut frame, "skin_box", Vec3::splat(0.4), 1);
    frame.instances.push(Instance::new(
        1,
        "blocker",
        Primitive::cube(1.0, 1.0, 0.15),
        Vec3::new(0.0, 0.0, 0.8),
        Material::matte(0.15, 0.15, 0.2, 0.7),
    ));
    frame.instances.push(
        Instance::new(
            2,
            "skinned_target",
            Primitive::Custom("skin_box".into()),
            Vec3::new(0.0, 0.0, -0.5),
            Material::matte(0.8, 0.2, 0.2, 0.5),
        )
        .with_skin_palette(1),
    );
    let hl_cfg = OccludedHighlightConfig {
        ids: vec![2],
        color: [0.0, 1.0, 0.0],
        opacity: 1.0,
        depth_threshold: 0.02,
    };

    // 1. SDR 1x (skinned + occluded_highlight): zero MSAA allocations, pipelines, or resolves.
    frame.post_fx.hdr_pipeline = false;
    frame.post_fx.msaa_samples = 1;
    frame.occluded_highlight = Some(hl_cfg.clone());
    let sdr_hl_1x = r.render(&frame).expect("SDR 1x with highlight");
    let s_sdr1 = r.last_render_stats().unwrap();
    assert!(r.msaa.is_none());
    assert!(r.msaa_sdr.is_none());
    assert!(r.hdr.is_none());
    assert_skin_msaa_all_none(&r);
    assert!(!r.highlight.as_ref().unwrap().has_msaa_targets());
    assert_eq!(s_sdr1.msaa_depth_resolves, 0);
    assert_eq!(s_sdr1.pass_setup.msaa_pipelines_built, 0);
    assert_eq!(s_sdr1.pass_setup.msaa_targets_resized, 0);

    // 2. HDR 1x (no highlight, then with highlight): still zero MSAA state or pipelines.
    frame.post_fx.hdr_pipeline = true;
    frame.occluded_highlight = None;
    let hdr_no_hl_1x = r.render(&frame).expect("HDR 1x without highlight");
    let s_hdr1_plain = r.last_render_stats().unwrap();
    assert!(r.msaa.is_none());
    assert!(r.msaa_sdr.is_none());
    assert!(r.hdr.as_ref().unwrap().msaa_pipelines.is_none());
    assert_skin_msaa_all_none(&r);
    assert!(!r.highlight.as_ref().unwrap().has_msaa_targets());
    assert_eq!(s_hdr1_plain.msaa_depth_resolves, 0);
    assert_eq!(s_hdr1_plain.pass_setup.msaa_pipelines_built, 0);
    assert_eq!(s_hdr1_plain.pass_setup.msaa_targets_resized, 0);

    frame.occluded_highlight = Some(hl_cfg.clone());
    let hdr_hl_1x = r.render(&frame).expect("HDR 1x with highlight");
    let s_hdr1_hl = r.last_render_stats().unwrap();
    assert!(r.msaa.is_none());
    assert!(r.msaa_sdr.is_none());
    assert!(r.hdr.as_ref().unwrap().msaa_pipelines.is_none());
    assert_skin_msaa_all_none(&r);
    assert!(!r.highlight.as_ref().unwrap().has_msaa_targets());
    assert_eq!(s_hdr1_hl.msaa_depth_resolves, 0);
    assert_eq!(s_hdr1_hl.pass_setup.msaa_pipelines_built, 0);
    assert_eq!(s_hdr1_hl.pass_setup.msaa_targets_resized, 0);

    // 3. Toggle to HDR 4x (with highlight + skinned): builds pipelines, allocates targets,
    //    and runs strictly 2 depth resolves (1 scene + 1 highlight).
    frame.post_fx.msaa_samples = 4;
    let hdr_hl_4x = r.render(&frame).expect("HDR 4x with highlight");
    let s_hdr4 = r.last_render_stats().unwrap();
    assert!(r.msaa.as_ref().unwrap().has_targets());
    assert!(r.highlight.as_ref().unwrap().has_msaa_targets());
    assert!(r.hdr.as_ref().unwrap().msaa_pipelines.is_some());
    assert!(r.skin.as_ref().unwrap().msaa_hdr_opaque_pipeline.is_some());
    assert_eq!(s_hdr4.msaa_depth_resolves, 2);
    assert!(s_hdr4.pass_setup.msaa_pipelines_built > 0);
    assert_eq!(s_hdr4.pass_setup.msaa_targets_resized, 1);
    assert!(
        hdr_hl_4x.diff(&hdr_hl_1x).unwrap().diff_pixels > 0,
        "HDR 4x with highlight must differ from 1x baseline"
    );
    let hl_center = hdr_hl_4x.pixel(64, 48).unwrap();
    assert!(
        hl_center[1] > 150 && hl_center[3] == 255,
        "HDR 4x with highlight must be non-blank with visible green highlight: {hl_center:?}"
    );
    assert!(
        hdr_hl_4x.diff(&hdr_no_hl_1x).unwrap().diff_pixels > 20,
        "HDR 4x with highlight must visibly differ from unhighlighted 1x frame"
    );

    // 4. Toggle back to 1x while ALSO disabling occluded_highlight: BOTH scene and highlight
    //    4x VRAM targets must be released immediately, and pixels match original 1x bit-for-bit.
    frame.post_fx.msaa_samples = 1;
    frame.occluded_highlight = None;
    let hdr_no_hl_after = r.render(&frame).expect("HDR 1x without highlight after 4x");
    let s_after1 = r.last_render_stats().unwrap();
    assert!(!r.msaa.as_ref().unwrap().has_targets());
    assert!(!r.highlight.as_ref().unwrap().has_msaa_targets());
    assert_eq!(s_after1.msaa_depth_resolves, 0);
    assert_eq!(
        hdr_no_hl_after.rgba(),
        hdr_no_hl_1x.rgba(),
        "4x -> 1x toggle (with highlight disabled) must match original 1x bit-for-bit"
    );

    frame.occluded_highlight = Some(hl_cfg);
    let hdr_hl_after = r.render(&frame).expect("HDR 1x with highlight after 4x");
    assert!(!r.msaa.as_ref().unwrap().has_targets());
    assert!(!r.highlight.as_ref().unwrap().has_msaa_targets());
    assert_eq!(hdr_hl_after.rgba(), hdr_hl_1x.rgba());

    // 5. Toggle back to HDR 4x: compiled MSAA pipelines stay cached (`== 0` rebuilt) while
    //    targets cleanly reallocate (`== 1` resized).
    frame.post_fx.msaa_samples = 4;
    let _hdr_hl_4x_again = r.render(&frame).expect("HDR 4x re-enabled");
    let s_reenable = r.last_render_stats().unwrap();
    assert_eq!(s_reenable.pass_setup.msaa_pipelines_built, 0);
    assert_eq!(s_reenable.pass_setup.msaa_targets_resized, 1);
    assert!(r.msaa.as_ref().unwrap().has_targets());
    assert!(r.highlight.as_ref().unwrap().has_msaa_targets());
    assert_eq!(s_reenable.msaa_depth_resolves, 2);

    // 6. Toggle SDR 4x (with translucent skinned mesh + transparent_background), then back to 1x.
    frame.post_fx.hdr_pipeline = false;
    frame.environment.transparent_background = true;
    frame.occluded_highlight = None;
    frame.instances[1].material.albedo[3] = 0.5;
    let _sdr_4x = r.render(&frame).expect("SDR 4x transparent");
    assert_eq!(r.last_render_stats().unwrap().msaa_depth_resolves, 0);
    assert!(r.msaa_sdr.is_some());
    assert!(r.skin.as_ref().unwrap().msaa_opaque_pipeline.is_some());
    assert!(r.skin.as_ref().unwrap().msaa_translucent_pipeline.is_some());
    assert!(
        r.skin
            .as_ref()
            .unwrap()
            .msaa_transparent_translucent_pipeline
            .is_some()
    );
    assert!(r.msaa.as_ref().unwrap().has_targets());

    frame.post_fx.msaa_samples = 1;
    frame.environment.transparent_background = false;
    frame.instances[1].material.albedo[3] = 1.0;
    frame.occluded_highlight = Some(OccludedHighlightConfig {
        ids: vec![2],
        color: [0.0, 1.0, 0.0],
        opacity: 1.0,
        depth_threshold: 0.02,
    });
    let sdr_hl_after = r.render(&frame).expect("SDR 1x after SDR 4x");
    assert!(!r.msaa.as_ref().unwrap().has_targets());
    assert!(!r.highlight.as_ref().unwrap().has_msaa_targets());
    assert_eq!(sdr_hl_after.rgba(), sdr_hl_1x.rgba());
}

#[test]
fn msaa_4x_eliminates_subpixel_thin_bar_contrast_swing_on_hdr_and_sdr() {
    let mut renderer = test_renderer(320, 180);
    assert!(
        renderer.msaa_4x_supported(true),
        "test device should support 4x HDR MSAA: {:?}",
        renderer.msaa_4x_fallback_reason(true)
    );
    assert!(
        renderer.msaa_4x_supported(false),
        "test device should support 4x SDR MSAA: {:?}",
        renderer.msaa_4x_fallback_reason(false)
    );

    for hdr in [true, false] {
        // Control: at 1x MSAA, 0.6 px bars drop out on multiple phases with near-full swing.
        let mut missed_1x = 0usize;
        let mut min_1x = f32::INFINITY;
        let mut max_1x = 0.0_f32;
        for k in 0..12 {
            let dx = (k as f32 + 0.5) / 12.0;
            let img = renderer
                .render(&astro_window_frame(hdr, 1, false, dx, 0.6))
                .expect("render 1x 0.6px");
            let c = measure_bar_contrast(&img);
            if c < 0.05 {
                missed_1x += 1;
            }
            min_1x = dmath::min(min_1x, c);
            max_1x = dmath::max(max_1x, c);
        }
        let swing_1x = max_1x - min_1x;
        assert!(
            missed_1x >= 2 && swing_1x > 0.5,
            "hdr={hdr} 1x control must reproduce 0.6 px bar dropout (missed={missed_1x}/12, swing_1x={swing_1x:.3})"
        );

        // 4x MSAA on 0.6 px lead bar (plus spatial_aa on HDR): zero dropped phases and tightly
        // bounded contrast swing vs 1x.
        let aa_modes: &[bool] = if hdr { &[false, true] } else { &[false] };
        for &spatial_aa in aa_modes {
            let mut min_c = f32::INFINITY;
            let mut max_c = 0.0_f32;
            let mut missed = 0usize;
            for k in 0..12 {
                let dx = (k as f32 + 0.5) / 12.0;
                let frame = astro_window_frame(hdr, 4, spatial_aa, dx, 0.6);
                let tel = renderer.frame_rendering_telemetry(&frame);
                assert_eq!(tel.msaa_samples, 4);
                assert_eq!(tel.msaa_fallback_reason, None);
                let img = renderer.render(&frame).expect("render 4x 0.6px");
                let c = measure_bar_contrast(&img);
                if c < 0.05 {
                    missed += 1;
                }
                min_c = dmath::min(min_c, c);
                max_c = dmath::max(max_c, c);
            }
            let swing_4x = max_c - min_c;
            let min_floor = if hdr { 0.06 } else { 0.25 };
            assert_eq!(
                missed, 0,
                "hdr={hdr} spatial_aa={spatial_aa} 4x MSAA dropped 0.6 px bars (min={min_c:.3}, max={max_c:.3})"
            );
            assert!(
                min_c > min_floor && swing_4x < swing_1x * 0.45,
                "hdr={hdr} spatial_aa={spatial_aa} expected reduced 0.6 px swing: min={min_c:.3}, max={max_c:.3}, swing_4x={swing_4x:.3}, swing_1x={swing_1x:.3}"
            );
        }

        // 1.0 px and 1.5 px bar controls keep strong, dropout-free coverage across all 12 phases.
        // Note: on linear HDR + AgX against a 2.0-nit emissive sky, integrated darkness spans
        // 4/4 dark (~1.0) vs 2/4+2/4 (~0.20) for 1.0 px, and 4/4+2/4 (~1.21) vs 3/4+3/4 (~0.45)
        // for 1.5 px due to AgX highlight compression of resolved linear midtones.
        for &(bar_w, min_floor, max_swing) in &[
            (
                1.0_f32,
                if hdr { 0.15 } else { 0.45 },
                if hdr { 0.90 } else { 0.40 },
            ),
            (
                1.5_f32,
                if hdr { 0.35 } else { 0.65 },
                if hdr { 0.85 } else { 0.40 },
            ),
        ] {
            let mut min_c = f32::INFINITY;
            let mut max_c = 0.0_f32;
            let mut missed = 0usize;
            for k in 0..12 {
                let dx = (k as f32 + 0.5) / 12.0;
                let img = renderer
                    .render(&astro_window_frame(hdr, 4, false, dx, bar_w))
                    .expect("render 4x bar control");
                let c = measure_bar_contrast(&img);
                if c < 0.05 {
                    missed += 1;
                }
                min_c = dmath::min(min_c, c);
                max_c = dmath::max(max_c, c);
            }
            assert_eq!(
                missed, 0,
                "hdr={hdr} bar_w={bar_w} 4x MSAA must never drop bar across 12 phases"
            );
            assert!(
                min_c > min_floor,
                "hdr={hdr} bar_w={bar_w} expected strong coverage across 12 phases: min={min_c:.3}, max={max_c:.3}"
            );
            assert!(
                max_c - min_c < max_swing,
                "hdr={hdr} bar_w={bar_w} swing exceeded bound {max_swing}: min={min_c:.3}, max={max_c:.3}"
            );
        }

        // Stateless repeatability: render(A) -> render(B) -> render(A) is bit-exact.
        let f_a = astro_window_frame(hdr, 4, false, 1.5 / 12.0, 0.6);
        let f_b = astro_window_frame(hdr, 4, false, 7.5 / 12.0, 1.5);
        let img_a1 = renderer.render(&f_a).expect("a1");
        let _img_b = renderer.render(&f_b).expect("b");
        let img_a2 = renderer.render(&f_a).expect("a2");
        assert_eq!(
            img_a1.rgba(),
            img_a2.rgba(),
            "hdr={hdr} 4x MSAA must stay strictly stateless and bit-exact"
        );
    }
}

#[test]
fn msaa_4x_occluded_highlight_zero_threshold_sloped_mesh_has_zero_false_positives() {
    let mut r = test_renderer(160, 120);
    let tilt = spatial::quat_mul(
        spatial::quat_from_rotation_y(0.25),
        spatial::quat_from_rotation_x(core::f32::consts::FRAC_PI_4),
    );
    let hl_cfg = OccludedHighlightConfig {
        ids: vec![1],
        color: [0.0, 1.0, 0.0],
        opacity: 1.0,
        depth_threshold: 0.0,
    };
    let is_green_hl = |p: [u8; 4]| p[1] > 200 && p[0] < 30 && p[2] < 30;

    for hdr in [false, true] {
        for skinned in [false, true] {
            let mut f = Frame {
                camera: Camera {
                    eye: Vec3::new(0.0, 0.0, 4.0),
                    target: Vec3::ZERO,
                    up: Vec3::Y,
                    fov_y_deg: 50.0,
                    near: 0.1,
                    far: 40.0,
                },
                environment: Environment {
                    sky_top: [0.04, 0.05, 0.08],
                    sky_horizon: [0.04, 0.05, 0.08],
                    ground_color: [0.04, 0.05, 0.08],
                    ambient_intensity: 0.2,
                    fog_density: 0.0,
                    ..Environment::default()
                },
                sun: DirectionalLight {
                    direction: Vec3::new(-0.3, -0.5, -0.8).normalize(),
                    color: [1.0, 0.96, 0.9],
                    intensity: 1.8,
                    casts_shadow: false,
                    ..DirectionalLight::default()
                },
                post_fx: PostFxConfig {
                    hdr_pipeline: hdr,
                    msaa_samples: 4,
                    ..PostFxConfig::default()
                },
                ..Frame::default()
            };

            let target_mat = Material::matte(0.55, 0.12, 0.12, 0.7);
            let target_inst = if skinned {
                let cube = build_cube(Vec3::new(1.1, 0.85, 0.15));
                let influences = vec![SkinInfluence::rigid(0); cube.vertices.len()];
                f.custom_meshes.insert("sloped_slab".into(), cube);
                f.skin_influences.insert(
                    "sloped_slab".into(),
                    SkinInfluenceData::new(influences).unwrap(),
                );
                f.skin_palettes.insert(
                    1,
                    SkinPaletteData::new(vec![
                        Mat4::from_translation(Vec3::new(0.05, -0.04, 0.0)).to_cols_array(),
                    ])
                    .unwrap(),
                );
                Instance::new(
                    1,
                    "sloped_target",
                    Primitive::Custom("sloped_slab".into()),
                    Vec3::ZERO,
                    target_mat,
                )
                .with_rotation(tilt)
                .with_skin_palette(1)
            } else {
                Instance::new(
                    1,
                    "sloped_target",
                    Primitive::cube(1.1, 0.85, 0.15),
                    Vec3::ZERO,
                    target_mat,
                )
                .with_rotation(tilt)
            };
            f.instances.push(target_inst);

            // 1. Unoccluded 45-degree sloped mesh at depth_threshold = 0.0: ZERO false positives.
            f.occluded_highlight = None;
            let base = r.render(&f).expect("unoccluded base");
            f.occluded_highlight = Some(hl_cfg.clone());
            let hl = r.render(&f).expect("unoccluded highlight");
            assert_eq!(r.last_render_stats().unwrap().msaa_depth_resolves, 2);
            let mut false_green = 0usize;
            for y in 0..hl.height() {
                for x in 0..hl.width() {
                    if is_green_hl(hl.pixel(x, y).unwrap()) {
                        false_green += 1;
                    }
                }
            }
            assert_eq!(
                false_green, 0,
                "hdr={hdr} skinned={skinned} unoccluded 45-deg mesh must emit 0 green pixels"
            );
            assert_eq!(
                hl.diff(&base).unwrap().diff_pixels,
                0,
                "hdr={hdr} skinned={skinned} unoccluded 45-deg mesh must match base bit-for-bit"
            );

            // 2. Place an opaque occluder strictly in front of the left half: green highlight
            //    must appear behind it (>= 40 px) while the unoccluded right half stays at 0.
            f.instances.push(Instance::new(
                2,
                "left_occluder",
                Primitive::cube(0.75, 1.0, 0.1),
                Vec3::new(-0.75, 0.0, 1.4),
                Material::matte(0.08, 0.08, 0.1, 0.8),
            ));
            f.occluded_highlight = None;
            let occ_base = r.render(&f).expect("occluded base");
            f.occluded_highlight = Some(hl_cfg.clone());
            let occ_hl = r.render(&f).expect("occluded highlight");
            assert_eq!(r.last_render_stats().unwrap().msaa_depth_resolves, 2);

            let mut green_left = 0usize;
            let mut right_diff = 0usize;
            let mut green_right = 0usize;
            let mid_x = occ_hl.width() / 2;
            for y in 0..occ_hl.height() {
                for x in 0..occ_hl.width() {
                    let p = occ_hl.pixel(x, y).unwrap();
                    let bp = occ_base.pixel(x, y).unwrap();
                    if x < mid_x.saturating_sub(4) && is_green_hl(p) && p != bp {
                        green_left += 1;
                    } else if x > mid_x + 4 {
                        if is_green_hl(p) {
                            green_right += 1;
                        }
                        if p != bp {
                            right_diff += 1;
                        }
                    }
                }
            }
            assert!(
                green_left >= 40,
                "hdr={hdr} skinned={skinned} expected >= 40 green highlight pixels behind occluder, got {green_left}"
            );
            assert_eq!(
                green_right, 0,
                "hdr={hdr} skinned={skinned} unoccluded right half leaked {green_right} green pixels"
            );
            assert_eq!(
                right_diff, 0,
                "hdr={hdr} skinned={skinned} unoccluded right half drifted on {right_diff} pixels"
            );
        }
    }
}

#[test]
fn msaa_4x_coexists_with_full_hdr_post_fx_refraction_skin_surface_shader_outline_and_planar() {
    let mut r = test_renderer(160, 120);

    // Part A: Full HDR post-FX coexistence (contact_ao, ssgi, dof, depth_fog, sun_shafts,
    //         local_fog_volumes, outline) with thin bar exercising min-depth resolve.
    let base_scene = || -> Frame {
        let mut f = Frame {
            camera: Camera {
                eye: Vec3::new(0.0, 1.5, 5.5),
                target: Vec3::new(0.0, 0.8, 0.0),
                up: Vec3::Y,
                fov_y_deg: 50.0,
                near: 0.1,
                far: 60.0,
            },
            environment: Environment {
                sky_top: [0.05, 0.07, 0.12],
                sky_horizon: [0.12, 0.14, 0.18],
                ground_color: [0.04, 0.04, 0.05],
                ambient_intensity: 0.35,
                fog_color: [0.45, 0.65, 0.95],
                fog_density: 0.0,
                transparent_background: false,
            },
            sun: DirectionalLight {
                direction: Vec3::new(0.18, -0.35, 0.92).normalize(),
                color: [1.0, 0.92, 0.78],
                intensity: 3.5,
                casts_shadow: true,
                ..DirectionalLight::default()
            },
            post_fx: PostFxConfig {
                hdr_pipeline: true,
                tonemap: TonemapMode::AgX,
                msaa_samples: 4,
                ..PostFxConfig::default()
            },
            ..Frame::default()
        };
        f.instances.push(Instance::new(
            1,
            "floor",
            Primitive::plane(8.0, 8.0),
            Vec3::ZERO,
            Material::matte(0.65, 0.65, 0.68, 0.75),
        ));
        f.instances.push(Instance::new(
            2,
            "back_wall",
            Primitive::cube(5.0, 1.6, 0.1),
            Vec3::new(0.0, 1.6, -3.5),
            Material::matte(0.55, 0.58, 0.62, 0.8),
        ));
        f.instances.push(Instance::new(
            3,
            "red_emitter",
            Primitive::cube(0.55, 0.55, 0.55),
            Vec3::new(-0.9, 0.55, 0.0),
            Material {
                albedo: [0.9, 0.15, 0.1, 1.0],
                emissive: [8.0, 0.3, 0.2],
                ..Material::matte(0.9, 0.15, 0.1, 0.6)
            },
        ));
        f.instances.push(Instance::new(
            4,
            "pillar",
            Primitive::cube(0.35, 1.6, 0.35),
            Vec3::new(0.9, 1.6, 1.2),
            Material::matte(0.35, 0.4, 0.5, 0.5),
        ));
        // Thin foreground bar exercising min(d0..d3) depth resolve for post-FX passes.
        f.instances.push(Instance::new(
            5,
            "thin_bar",
            Primitive::cube(0.015, 1.2, 0.015),
            Vec3::new(0.0, 1.2, 2.5),
            Material::matte(0.15, 0.18, 0.22, 0.5),
        ));
        f
    };

    let assert_opaque_hdr = |img: &RenderedImage, label: &str| {
        assert!(
            img.rgba().as_chunks::<4>().0.iter().all(|px| px[3] == 255),
            "{label} must preserve opaque alpha=255"
        );
    };

    let hdr_base_frame = base_scene();
    let hdr_base = r.render(&hdr_base_frame).expect("HDR 4x base");
    assert_eq!(r.last_render_stats().unwrap().msaa_depth_resolves, 1);
    assert_opaque_hdr(&hdr_base, "hdr_base");

    type FrameMutator = fn(&mut Frame);
    let effects: [(&str, FrameMutator); 7] = [
        ("contact_ao", |f| {
            f.post_fx.contact_ao = ContactAoConfig {
                enabled: true,
                radius_px: 14.0,
                world_radius: 1.2,
                bias: 0.02,
                strength: 1.6,
            };
        }),
        ("ssgi", |f| {
            f.post_fx.ssgi = SsgiConfig {
                enabled: true,
                radius_px: 16.0,
                intensity: 2.0,
                depth_falloff: 2.0,
            };
        }),
        ("dof", |f| {
            f.post_fx.dof = DofConfig {
                enabled: true,
                focus_dist: 20.0,
                focus_range: 1.0,
                max_blur_px: 10.0,
            };
        }),
        ("depth_fog", |f| {
            f.environment.fog_density = 0.18;
            f.post_fx.depth_fog = true;
        }),
        ("sun_shafts", |f| {
            f.post_fx.sun_shafts = SunShaftsConfig {
                enabled: true,
                intensity: 1.5,
                density: 0.3,
                anisotropy: 0.65,
                max_distance: 25.0,
                steps: 16,
            };
        }),
        ("local_fog_volumes", |f| {
            f.local_fog_volumes.push(LocalFogVolume::new(
                Vec3::new(0.0, 0.9, 0.0),
                Vec3::splat(2.2),
                [0.2, 0.85, 1.0],
                0.9,
            ));
        }),
        ("outline", |f| {
            f.post_fx.outline = OutlineConfig {
                enabled: true,
                color: [0.0, 1.0, 0.0],
                strength: 1.0,
                depth_threshold: 0.08,
            };
        }),
    ];

    for (name, apply) in effects {
        let mut f = base_scene();
        apply(&mut f);
        let img = r.render(&f).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(
            r.last_render_stats().unwrap().msaa_depth_resolves,
            1,
            "{name} must perform strictly 1 scene depth resolve"
        );
        assert_opaque_hdr(&img, name);
        let diff = img.diff(&hdr_base).unwrap().diff_pixels;
        assert!(
            diff >= 20,
            "{name} under 4x HDR MSAA must visibly affect the frame (diff={diff})"
        );
        if name == "depth_fog" {
            // Sky top pixel sits at depth == 1.0 and must remain untouched by post-pass depth fog.
            assert_eq!(img.pixel(0, 0), hdr_base.pixel(0, 0));
        }
        if name == "outline" {
            // Outline blends in linear HDR before AgX tonemapping (which adds small R/B via inset).
            let green_edges = img
                .rgba()
                .as_chunks::<4>()
                .0
                .iter()
                .zip(hdr_base.rgba().as_chunks::<4>().0.iter())
                .filter(|(px, base)| {
                    px[1] > px[0].saturating_add(40)
                        && px[1] > px[2].saturating_add(40)
                        && px[1] > base[1].saturating_add(20)
                })
                .count();
            assert!(
                green_edges >= 10,
                "outline under 4x MSAA must draw visible green silhouette pixels, got {green_edges}"
            );
            // Isolate `thin_bar` (`id == 5`) inside its projected screen column band against a
            // bar-free control so returning `max(d0..d3)` (which drops subpixel foreground samples)
            // fails this assertion directly.
            let mut f_no_bar_base = base_scene();
            f_no_bar_base.instances.retain(|inst| inst.id != 5);
            let mut f_no_bar_outline = f_no_bar_base.clone();
            apply(&mut f_no_bar_outline);
            let no_bar_base = r.render(&f_no_bar_base).expect("HDR 4x no_bar base");
            let no_bar_outline = r.render(&f_no_bar_outline).expect("HDR 4x no_bar outline");
            let vp = f.camera.view_projection(img.width(), img.height());
            let project_px = |p: Vec3| -> (i32, i32) {
                let ndc = vp.project_point3(p);
                let x = ((ndc.x * 0.5 + 0.5) * img.width() as f32).round() as i32;
                let y = ((1.0 - (ndc.y * 0.5 + 0.5)) * img.height() as f32).round() as i32;
                (x, y)
            };
            let (bar_x, y_top) = project_px(Vec3::new(0.0, 2.0, 2.5));
            let (_, y_bot) = project_px(Vec3::new(0.0, 1.0, 2.5));
            let x_lo = (bar_x - 3).max(0) as u32;
            let x_hi = (bar_x + 3).min(img.width() as i32 - 1) as u32;
            let y_lo = y_top.min(y_bot).max(0) as u32;
            let y_hi = y_top.max(y_bot).min(img.height() as i32 - 1) as u32;
            let mut bar_outline_pixels = 0usize;
            for y in y_lo..=y_hi {
                for x in x_lo..=x_hi {
                    let px = img.pixel(x, y).unwrap();
                    let base = hdr_base.pixel(x, y).unwrap();
                    let nb = no_bar_outline.pixel(x, y).unwrap();
                    let nb_base = no_bar_base.pixel(x, y).unwrap();
                    if px[1] > px[0].saturating_add(40)
                        && px[1] > px[2].saturating_add(40)
                        && px[1] > base[1].saturating_add(20)
                        && nb[1] <= nb_base[1].saturating_add(5)
                    {
                        bar_outline_pixels += 1;
                    }
                }
            }
            assert!(
                bar_outline_pixels >= 10,
                "thin_bar min(d0..d3) depth resolve must trigger outline pixels in bar band x={x_lo}..={x_hi} y={y_lo}..={y_hi}, got {bar_outline_pixels}"
            );
        }
    }

    // Part B: Pass 1a/1b HDR refraction + 4x MSAA: strictly ONE depth resolve and concrete shift.
    let mut r_refr = test_renderer(320, 180);
    let make_refr_frame = |factor: f32| -> Frame {
        let mut f = Frame {
            camera: Camera {
                eye: Vec3::new(0.0, 0.0, 0.55),
                target: Vec3::ZERO,
                up: Vec3::Y,
                fov_y_deg: 40.0,
                near: 0.01,
                far: 10.0,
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
                tonemap: TonemapMode::AgX,
                msaa_samples: 4,
                ..PostFxConfig::default()
            },
            ..Frame::default()
        };
        f.surface_shaders.insert(
            1,
            SurfaceShaderData::new(
                r#"
fn eval_surface(in: SurfaceInput) -> SurfaceOutput {
    var o = surface_output_from_input(in);
    o.normal_offset = vec3f(0.8, 0.0, 0.0);
    return o;
}
"#,
            )
            .expect("refraction shader"),
        );
        f.instances.push(Instance::new(
            1,
            "bg_card",
            Primitive::Cube {
                half_extents: Vec3::new(1.0, 1.0, 0.001),
            },
            Vec3::new(0.0, 0.0, -0.001),
            Material::emissive(0.005, 0.005, 0.005, 1.0),
        ));
        f.instances.push(Instance::new(
            2,
            "left_red_card",
            Primitive::Cube {
                half_extents: Vec3::new(0.5, 1.0, 0.001),
            },
            Vec3::new(-0.5, 0.0, 0.08),
            Material::emissive(1.0, 0.0, 0.0, 1.0),
        ));
        let mut glass = Material::matte(0.0, 0.0, 0.0, 0.1);
        glass.albedo[3] = 0.34;
        glass.surface_shader = Some(1);
        glass.transmission = TransmissionConfig::new(factor, 1.5, 0.15);
        f.instances.push(Instance::new(
            3,
            "water_sheet",
            Primitive::Cube {
                half_extents: Vec3::new(0.175, 0.104, 0.001),
            },
            Vec3::new(0.0, 0.0, 0.176),
            glass,
        ));
        f
    };

    let img_no_refr = r_refr
        .render(&make_refr_frame(0.0))
        .expect("4x HDR factor=0 control");
    assert_eq!(r_refr.last_render_stats().unwrap().refraction_passes, 0);
    assert_eq!(r_refr.last_render_stats().unwrap().msaa_depth_resolves, 1);

    let img_refr = r_refr
        .render(&make_refr_frame(1.0))
        .expect("4x HDR refraction");
    let s_refr = r_refr.last_render_stats().unwrap();
    assert_eq!(s_refr.refraction_passes, 1);
    assert_eq!(
        s_refr.msaa_depth_resolves, 1,
        "Pass 1a/1b refraction under 4x MSAA must perform strictly 1 depth resolve"
    );
    let (rl_ctrl, rr_ctrl, edge_ctrl) = measure_refraction_edge(&img_no_refr);
    let (rl_refr, rr_refr, edge_refr) = measure_refraction_edge(&img_refr);
    assert!(
        rl_ctrl > 120 && rr_ctrl < 30 && rl_refr > 120 && rr_refr < 30,
        "contrast lost across 4x refraction: ctrl=({rl_ctrl},{rr_ctrl}) refr=({rl_refr},{rr_refr})"
    );
    assert!(
        edge_refr >= edge_ctrl + 4,
        "4x HDR refraction must shift red edge visibly right: ctrl={edge_ctrl}, refr={edge_refr}"
    );

    // Part C: Skinned + SurfaceShader + planar_reflection (4x main + 1x Pass 0r),
    //         SDR transparent_background, and MultiviewCapture (2 views).
    let quad = MeshData {
        vertices: vec![
            Vertex::new([-0.5, -0.5, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0]),
            Vertex::new([0.5, -0.5, 0.0], [0.0, 0.0, 1.0], [1.0, 1.0]),
            Vertex::new([0.5, 0.5, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0]),
            Vertex::new([-0.5, 0.5, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0]),
        ],
        indices: vec![0, 1, 2, 0, 2, 3],
    };
    let mut f_planar = Frame {
        camera: Camera {
            eye: Vec3::new(0.0, 1.0, 3.2),
            target: Vec3::new(0.0, 0.3, 0.0),
            up: Vec3::Y,
            fov_y_deg: 50.0,
            near: 0.1,
            far: 50.0,
        },
        post_fx: PostFxConfig {
            hdr_pipeline: true,
            tonemap: TonemapMode::AgX,
            outline: OutlineConfig {
                enabled: true,
                color: [0.0, 1.0, 0.0],
                strength: 1.0,
                depth_threshold: 0.1,
            },
            msaa_samples: 4,
            ..PostFxConfig::default()
        },
        planar_reflection: Some(PlanarReflectionConfig {
            plane_y: 0.0,
            resolution_scale: 0.5,
            clip_bias: 0.002,
            distortion_scale: 0.0,
            filter_mips: 0,
        }),
        ..Frame::default()
    };
    f_planar.custom_meshes.insert("rig".into(), quad);
    f_planar.skin_influences.insert(
        "rig".into(),
        SkinInfluenceData::new(vec![SkinInfluence::rigid(0); 4]).unwrap(),
    );
    f_planar.skin_palettes.insert(
        1,
        SkinPaletteData::new(vec![Mat4::IDENTITY.to_cols_array()]).unwrap(),
    );
    f_planar.surface_shaders.insert(
        1,
        SurfaceShaderData::new(
            r#"
fn eval_surface(in: SurfaceInput) -> SurfaceOutput {
    var o = surface_output_from_input(in);
    o.emissive = vec3<f32>(1.4, 0.2, 0.1);
    return o;
}
"#,
        )
        .unwrap(),
    );
    let mut floor_mat = Material::matte(0.05, 0.05, 0.05, 0.06);
    floor_mat.reflection_strength = 0.9;
    f_planar.instances = vec![
        Instance::new(
            1,
            "skinned_hook",
            Primitive::Custom("rig".into()),
            Vec3::new(0.0, 0.7, -0.2),
            Material::matte(0.8, 0.8, 0.8, 0.7).with_surface_shader(1, [[0.0; 4]; 4]),
        )
        .with_skin_palette(1),
        Instance::new(
            2,
            "translucent_hook",
            Primitive::cube(0.3, 0.3, 0.1),
            Vec3::new(0.6, 0.6, 0.2),
            Material {
                albedo: [0.2, 0.5, 0.9, 0.5],
                ..Material::matte(0.2, 0.5, 0.9, 0.4)
            }
            .with_surface_shader(1, [[0.0; 4]; 4]),
        ),
        Instance::new(
            3,
            "floor",
            Primitive::plane(4.0, 4.0),
            Vec3::ZERO,
            floor_mat,
        ),
    ];

    let img_refl = r.render(&f_planar).expect("4x HDR planar + skin + shader");
    let s_refl = r.last_render_stats().unwrap();
    assert_eq!(s_refl.reflection_passes, 1);
    assert_eq!(s_refl.msaa_depth_resolves, 1);

    let mut f_no_refl = f_planar.clone();
    f_no_refl.planar_reflection = None;
    let img_no_refl = r.render(&f_no_refl).expect("4x HDR without planar");
    assert!(
        img_refl.diff(&img_no_refl).unwrap().diff_pixels > 20,
        "planar reflection must visibly reflect skinned SurfaceShader mesh under 4x MSAA"
    );

    // 4x -> 1x -> 4x remains bit-exact.
    let mut f_planar_1x = f_planar.clone();
    f_planar_1x.post_fx.msaa_samples = 1;
    let _ = r.render(&f_planar_1x).expect("1x planar");
    let img_refl_2 = r.render(&f_planar).expect("4x planar repeat");
    assert_eq!(img_refl.rgba(), img_refl_2.rgba());

    // SDR transparent_background with skinned mesh + translucent foreground.
    let mut f_sdr_trans = f_planar.clone();
    f_sdr_trans.post_fx.hdr_pipeline = false;
    f_sdr_trans.post_fx.outline.enabled = false;
    f_sdr_trans.planar_reflection = None;
    f_sdr_trans.environment.transparent_background = true;
    f_sdr_trans.instances.pop(); // Remove opaque floor so sky stays transparent.
    f_sdr_trans.instances[0].position = Vec3::new(-0.3, 0.25, 0.0);
    f_sdr_trans.instances[1].position = Vec3::new(0.45, 0.2, 0.1);
    let img_trans = r
        .render(&f_sdr_trans)
        .expect("4x SDR transparent skinned + translucent");
    assert_eq!(r.last_render_stats().unwrap().msaa_depth_resolves, 0);
    assert_eq!(img_trans.pixel(0, 0).unwrap()[3], 0);
    let mut partial_alpha = 0usize;
    for px in img_trans.rgba().as_chunks::<4>().0 {
        if px[3] > 0 && px[3] < 255 {
            partial_alpha += 1;
            assert!(
                px[0] <= px[3].saturating_add(1)
                    && px[1] <= px[3].saturating_add(1)
                    && px[2] <= px[3].saturating_add(1),
                "premultiplied alpha invariant violated under 4x SDR: {px:?}"
            );
        }
    }
    assert!(
        partial_alpha > 0,
        "4x SDR transparent_background must produce partial alpha edge coverage"
    );

    // Isolate the opaque skinned SurfaceShader quad alone (removing translucent instances[1])
    // to prove partial alpha comes from 4x MSAA edge antialiasing rather than albedo alpha = 0.5.
    let mut f_sdr_opaque_only = f_sdr_trans.clone();
    f_sdr_opaque_only.instances.retain(|inst| inst.id == 1);
    assert_eq!(f_sdr_opaque_only.instances[0].material.albedo[3], 1.0);
    let img_opaque_trans = r
        .render(&f_sdr_opaque_only)
        .expect("4x SDR transparent opaque skinned SurfaceShader only");
    assert_eq!(r.last_render_stats().unwrap().msaa_depth_resolves, 0);
    assert_eq!(img_opaque_trans.pixel(0, 0).unwrap()[3], 0);
    let mut opaque_partial_alpha = 0usize;
    for px in img_opaque_trans.rgba().as_chunks::<4>().0 {
        if px[3] > 0 && px[3] < 255 {
            opaque_partial_alpha += 1;
            assert!(
                px[0] <= px[3].saturating_add(1)
                    && px[1] <= px[3].saturating_add(1)
                    && px[2] <= px[3].saturating_add(1),
                "premultiplied alpha invariant violated on opaque skinned edge under 4x SDR: {px:?}"
            );
        }
    }
    assert!(
        opaque_partial_alpha > 0,
        "4x SDR transparent_background must produce partial alpha on opaque skinned SurfaceShader quad edge"
    );

    // MultiviewCapture (2 views) under 4x HDR -> msaa_depth_resolves == 2 and bit-exact parity.
    let alt_cam = Camera {
        eye: Vec3::new(-1.8, 1.3, 2.8),
        ..f_planar.camera.clone()
    };
    let mut f_alt = f_planar.clone();
    f_alt.camera = alt_cam.clone();
    let expected_0 = r.render(&f_planar).expect("mv view 0 single");
    let expected_1 = r.render(&f_alt).expect("mv view 1 single");

    let mut mv = MultiviewCapture::new(MultiviewConfig {
        selection: InstanceSelection::IdRange(1..=3),
        isolate: false,
        views: vec![
            ViewSpec {
                name: "front".into(),
                camera: ViewCamera::Absolute(f_planar.camera.clone()),
            },
            ViewSpec {
                name: "side".into(),
                camera: ViewCamera::Absolute(alt_cam),
            },
        ],
        max_ticks: 1,
        width: 160,
        height: 120,
        cols: 2,
        pad: 0,
    })
    .expect("multiview config");
    mv.capture_frame(&mut r, &f_planar).expect("mv capture");
    let s_mv = r.last_render_stats().unwrap();
    assert_eq!(s_mv.views, 2);
    assert_eq!(s_mv.msaa_depth_resolves, 2);
    let out = mv.finish().expect("mv finish");
    assert_eq!(out.images[0].rgba(), expected_0.rgba());
    assert_eq!(out.images[1].rgba(), expected_1.rgba());
}

#[test]
fn msaa_4x_host_targets_formats_paced_and_npot_1x1_resize() {
    let formats = [
        wgpu::TextureFormat::Rgba8Unorm,
        wgpu::TextureFormat::Bgra8Unorm,
        wgpu::TextureFormat::Rgba8UnormSrgb,
        wgpu::TextureFormat::Bgra8UnormSrgb,
    ];

    let mut ran_4x_formats = 0usize;
    for fmt in formats {
        let (device, queue, mut r) = post_fx_tests::host_device(fmt, 128, 96);
        let mut base = Frame {
            camera: Camera {
                eye: Vec3::new(0.0, 0.0, 3.2),
                target: Vec3::ZERO,
                up: Vec3::Y,
                fov_y_deg: 50.0,
                near: 0.1,
                far: 20.0,
            },
            post_fx: PostFxConfig {
                hdr_pipeline: false,
                msaa_samples: 4,
                ..PostFxConfig::default()
            },
            occluded_highlight: Some(OccludedHighlightConfig {
                ids: vec![2],
                color: [0.0, 1.0, 0.0],
                opacity: 0.8,
                depth_threshold: 0.02,
            }),
            instances: vec![
                Instance::new(
                    1,
                    "front",
                    Primitive::cube(0.8, 0.8, 0.1),
                    Vec3::new(0.0, 0.0, 0.6),
                    Material::matte(0.25, 0.3, 0.4, 0.6),
                ),
                Instance::new(
                    2,
                    "back",
                    Primitive::cube(0.45, 0.45, 0.2),
                    Vec3::new(0.0, 0.0, -0.5),
                    Material::matte(0.9, 0.2, 0.2, 0.5),
                ),
            ],
            ..Frame::default()
        };

        if !r.msaa_4x_supported(false) || !r.msaa_4x_supported(true) {
            let (_tex, view) = post_fx_tests::make_target(&device, fmt, 137, 79);
            for hdr in [false, true] {
                if !r.msaa_4x_supported(hdr) {
                    assert!(
                        r.msaa_4x_fallback_reason(hdr).is_some(),
                        "{fmt:?} hdr={hdr} unsupported without fallback reason"
                    );
                    base.post_fx.hdr_pipeline = hdr;
                    assert_eq!(r.frame_rendering_telemetry(&base).msaa_samples, 1);
                    if !hdr || r.hdr_caps.supported {
                        r.render_to_view(&base, &view, 137, 79)
                            .expect("fallback render_to_view succeeds");
                        assert_eq!(r.last_render_stats().unwrap().msaa_depth_resolves, 0);
                        assert!(r.msaa.as_ref().is_none_or(|m| !m.has_targets()));
                    }
                }
            }
            continue;
        }
        ran_4x_formats += 1;

        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let mut pacer = FramePacer::new(2).expect("pacer");

        for hdr in [false, true] {
            base.post_fx.hdr_pipeline = hdr;
            let prepared = PreparedFrame::prepare(&base).expect("prepare");

            for (w, h) in [(137_u32, 79_u32), (1_u32, 1_u32), (137_u32, 79_u32)] {
                let (tex, view) = post_fx_tests::make_target(&device, fmt, w, h);
                r.render_to_view(&base, &view, w, h)
                    .unwrap_or_else(|e| panic!("{fmt:?} hdr={hdr} {w}x{h} render_to_view: {e}"));
                assert_eq!(r.frame_rendering_telemetry(&base).msaa_samples, 4);
                assert!(r.msaa.as_ref().is_some_and(|m| m.has_targets()));
                assert_eq!(
                    r.last_render_stats().unwrap().msaa_depth_resolves,
                    2,
                    "{fmt:?} hdr={hdr} {w}x{h} render_to_view must resolve scene + highlight depth"
                );
                r.render_to_view_prepared(&prepared, &view, w, h)
                    .unwrap_or_else(|e| {
                        panic!("{fmt:?} hdr={hdr} {w}x{h} render_to_view_prepared: {e}")
                    });
                assert_eq!(r.frame_rendering_telemetry(&base).msaa_samples, 4);
                assert!(r.msaa.as_ref().is_some_and(|m| m.has_targets()));
                assert_eq!(
                    r.last_render_stats().unwrap().msaa_depth_resolves,
                    2,
                    "{fmt:?} hdr={hdr} {w}x{h} render_to_view_prepared must resolve scene + highlight depth"
                );
                let sub = r
                    .render_to_view_paced(&base, &view, w, h)
                    .unwrap_or_else(|e| {
                        panic!("{fmt:?} hdr={hdr} {w}x{h} render_to_view_paced: {e}")
                    });
                assert_eq!(r.frame_rendering_telemetry(&base).msaa_samples, 4);
                assert!(r.msaa.as_ref().is_some_and(|m| m.has_targets()));
                assert_eq!(
                    r.last_render_stats().unwrap().msaa_depth_resolves,
                    2,
                    "{fmt:?} hdr={hdr} {w}x{h} render_to_view_paced must resolve scene + highlight depth"
                );
                pacer.pace(&device, sub).expect("pace");
                pacer.drain(&device).expect("drain");

                let img = post_fx_tests::readback_texture(&device, &queue, &tex, w, h, fmt);
                assert_eq!((img.width(), img.height()), (w, h));
                if w == 137 {
                    let center = img.pixel(68, 39).unwrap();
                    assert!(
                        center[1] > 100 && center[3] == 255,
                        "{fmt:?} hdr={hdr} 137x79 center missing highlight: {center:?}"
                    );
                } else {
                    let px = img.pixel(0, 0).unwrap();
                    assert!(
                        px[3] == 255 && (px[0] > 0 || px[1] > 0 || px[2] > 0),
                        "{fmt:?} hdr={hdr} 1x1 pixel must be opaque and non-zero: {px:?}"
                    );
                }
            }
        }

        let err = pollster::block_on(scope.pop());
        assert!(
            err.is_none(),
            "{fmt:?} produced wgpu validation error under 4x MSAA: {err:?}"
        );
    }
    assert_eq!(
        ran_4x_formats,
        formats.len(),
        "expected all {} standard host target formats to run 4x MSAA (ran {ran_4x_formats})",
        formats.len()
    );
}

#[test]
fn msaa_4x_warm_passes_and_warm_surface_shaders_eliminate_first_frame_setup() {
    let mut f = Frame {
        camera: Camera {
            eye: Vec3::new(0.0, 0.5, 4.2),
            target: Vec3::ZERO,
            up: Vec3::Y,
            fov_y_deg: 50.0,
            near: 0.1,
            far: 40.0,
        },
        post_fx: PostFxConfig {
            hdr_pipeline: true,
            tonemap: TonemapMode::AgX,
            msaa_samples: 4,
            ..PostFxConfig::default()
        },
        occluded_highlight: Some(OccludedHighlightConfig {
            ids: vec![2],
            color: [0.1, 0.95, 0.3],
            opacity: 0.75,
            depth_threshold: 0.02,
        }),
        ..Frame::default()
    };
    attach_rigid_skin_cube(&mut f, "skin_cube", Vec3::splat(0.35), 1);
    f.surface_shaders.insert(
        7,
        SurfaceShaderData::new(
            r#"
fn eval_surface(in: SurfaceInput) -> SurfaceOutput {
    var o = surface_output_from_input(in);
    o.albedo = vec3<f32>(0.25, 0.6, 0.95);
    return o;
}
"#,
        )
        .expect("surface shader"),
    );
    f.instances.push(Instance::new(
        1,
        "front_blocker",
        Primitive::cube(0.9, 0.9, 0.12),
        Vec3::new(0.0, 0.0, 0.7),
        Material::matte(0.2, 0.25, 0.3, 0.6).with_surface_shader(7, [[0.0; 4]; 4]),
    ));
    f.instances.push(
        Instance::new(
            2,
            "skinned_custom_target",
            Primitive::Custom("skin_cube".into()),
            Vec3::new(0.0, 0.0, -0.4),
            Material::matte(0.7, 0.3, 0.2, 0.5).with_surface_shader(7, [[0.0; 4]; 4]),
        )
        .with_skin_palette(1),
    );

    let mut r_cold = test_renderer(128, 96);
    let cold_img = r_cold.render(&f).expect("cold unwarmed 4x render");

    let mut r_warm = test_renderer(128, 96);
    r_warm.set_timing_enabled(true);
    let pw = r_warm.warm_passes(&f).expect("warm_passes");
    let sw = r_warm
        .warm_surface_shaders(&f)
        .expect("warm_surface_shaders");
    assert!(pw.counts.msaa_pipelines_built > 0, "{pw:?}");
    assert!(pw.counts.msaa_targets_resized > 0, "{pw:?}");
    assert!(pw.cpu_ms.msaa_ms >= 0.0 && pw.cpu_ms.msaa_ms.is_finite());
    assert!(sw.compiled_pipelines > 0, "{sw:?}");
    assert!(r_warm.last_render_stats().is_none());
    assert!(r_warm.last_frame_timing().is_none());

    let pw2 = r_warm.warm_passes(&f).expect("repeat warm_passes");
    assert!(pw2.is_noop(), "{pw2:?}");
    assert_eq!(pw2.cpu_ms, BuiltInPassSetupTimings::default());
    let sw2 = r_warm
        .warm_surface_shaders(&f)
        .expect("repeat warm_surface_shaders");
    assert_eq!((sw2.compiled_modules, sw2.compiled_pipelines), (0, 0));

    let warm_img = r_warm.render(&f).expect("first live warmed 4x render");
    let stats = r_warm.last_render_stats().unwrap();
    assert!(stats.pass_setup.is_empty(), "{:?}", stats.pass_setup);
    assert_eq!(stats.surface_shader_module_misses, 0);
    assert_eq!(stats.surface_shader_pipeline_misses, 0);
    assert_eq!(stats.msaa_depth_resolves, 2);
    assert_eq!(
        warm_img.rgba(),
        cold_img.rgba(),
        "warmed 4x MSAA frame must match cold unwarmed render bit-for-bit"
    );
}

#[test]
fn msaa_telemetry_matches_renderer_capability_probes_including_hdr_unavailable() {
    let hdr_on = post_fx::HdrCaps {
        supported: true,
        filterable_hdr: true,
        copy_src_hdr: true,
        copy_src_depth: true,
        reason: "",
    };
    let hdr_off = post_fx::HdrCaps {
        supported: false,
        filterable_hdr: false,
        copy_src_hdr: false,
        copy_src_depth: false,
        reason: "synthetic HDR unavailable",
    };
    let msaa_both_on = msaa::MsaaCaps {
        hdr_supported: true,
        hdr_reason: "",
        sdr_supported: true,
        sdr_reason: "",
    };
    let msaa_hdr_off = msaa::MsaaCaps {
        hdr_supported: false,
        hdr_reason: "synthetic 4x HDR MSAA unavailable",
        sdr_supported: true,
        sdr_reason: "",
    };
    let msaa_sdr_off = msaa::MsaaCaps {
        hdr_supported: true,
        hdr_reason: "",
        sdr_supported: false,
        sdr_reason: "synthetic 4x SDR MSAA unavailable",
    };

    let mut frame_hdr4 = Frame::default();
    frame_hdr4.post_fx.hdr_pipeline = true;
    frame_hdr4.post_fx.msaa_samples = 4;

    let mut frame_sdr4 = Frame::default();
    frame_sdr4.post_fx.hdr_pipeline = false;
    frame_sdr4.post_fx.msaa_samples = 4;

    let mut frame_hdr1 = frame_hdr4.clone();
    frame_hdr1.post_fx.msaa_samples = 1;

    // 1. HDR unavailable while MSAA caps report supported: telemetry must fall back to 1x with
    //    hdr_caps.reason, matching Renderer::msaa_4x_fallback_reason(true).
    let t_hdr_unavail = config::compute_frame_rendering_telemetry(
        "Vulkan",
        hdr_off,
        msaa_both_on,
        2048,
        320,
        180,
        &frame_hdr4,
    );
    assert!(!t_hdr_unavail.hdr_active);
    assert_eq!(t_hdr_unavail.msaa_samples, 1);
    assert_eq!(
        t_hdr_unavail.msaa_fallback_reason.as_deref(),
        Some(hdr_off.reason)
    );

    // 2. HDR available but 4x HDR MSAA unavailable.
    let t_hdr_msaa_unavail = config::compute_frame_rendering_telemetry(
        "Vulkan",
        hdr_on,
        msaa_hdr_off,
        2048,
        320,
        180,
        &frame_hdr4,
    );
    assert!(t_hdr_msaa_unavail.hdr_active);
    assert_eq!(t_hdr_msaa_unavail.msaa_samples, 1);
    assert_eq!(
        t_hdr_msaa_unavail.msaa_fallback_reason.as_deref(),
        Some(msaa_hdr_off.hdr_reason)
    );

    // 3. SDR path with 4x SDR MSAA unavailable.
    let t_sdr_unavail = config::compute_frame_rendering_telemetry(
        "Vulkan",
        hdr_on,
        msaa_sdr_off,
        2048,
        320,
        180,
        &frame_sdr4,
    );
    assert_eq!(t_sdr_unavail.msaa_samples, 1);
    assert_eq!(
        t_sdr_unavail.msaa_fallback_reason.as_deref(),
        Some(msaa_sdr_off.sdr_reason)
    );

    // 4. Both supported on HDR and SDR.
    let t_hdr_ok = config::compute_frame_rendering_telemetry(
        "Vulkan",
        hdr_on,
        msaa_both_on,
        2048,
        320,
        180,
        &frame_hdr4,
    );
    assert_eq!(t_hdr_ok.msaa_samples, 4);
    assert_eq!(t_hdr_ok.msaa_fallback_reason, None);

    let t_sdr_ok = config::compute_frame_rendering_telemetry(
        "Vulkan",
        hdr_off,
        msaa_both_on,
        2048,
        320,
        180,
        &frame_sdr4,
    );
    assert_eq!(t_sdr_ok.msaa_samples, 4);
    assert_eq!(t_sdr_ok.msaa_fallback_reason, None);

    // 5. msaa_samples == 1 reports no fallback reason even when caps are unavailable.
    let t_opt_out = config::compute_frame_rendering_telemetry(
        "Vulkan",
        hdr_off,
        msaa_hdr_off,
        2048,
        320,
        180,
        &frame_hdr1,
    );
    assert_eq!(t_opt_out.msaa_samples, 1);
    assert_eq!(t_opt_out.msaa_fallback_reason, None);

    // 6. Live Renderer probes agree 1:1 with frame_rendering_telemetry across forced HDR-off.
    let mut r = test_renderer(96, 64);
    r.hdr_caps = hdr_off;
    r.msaa_caps = msaa_both_on;
    assert!(!r.msaa_4x_supported(true));
    assert_eq!(r.msaa_4x_fallback_reason(true), Some(hdr_off.reason));
    let live_tel = r.frame_rendering_telemetry(&frame_hdr4);
    assert_eq!(live_tel.msaa_samples, 1);
    assert_eq!(
        live_tel.msaa_fallback_reason.as_deref(),
        r.msaa_4x_fallback_reason(true)
    );
    assert!(r.msaa_4x_supported(false));
    assert_eq!(r.msaa_4x_fallback_reason(false), None);
    let live_sdr_tel = r.frame_rendering_telemetry(&frame_sdr4);
    assert_eq!(live_sdr_tel.msaa_samples, 4);
    assert_eq!(live_sdr_tel.msaa_fallback_reason, None);
}

#[test]
fn msaa_4x_hdr_refraction_and_occluded_highlight_coexist() {
    let mut r = test_renderer(320, 180);
    let make_frame = |factor: f32, with_highlight: bool| -> Frame {
        let mut f = Frame {
            camera: Camera {
                eye: Vec3::new(0.0, 0.0, 0.55),
                target: Vec3::ZERO,
                up: Vec3::Y,
                fov_y_deg: 40.0,
                near: 0.01,
                far: 10.0,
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
                tonemap: TonemapMode::AgX,
                msaa_samples: 4,
                ..PostFxConfig::default()
            },
            occluded_highlight: with_highlight.then(|| OccludedHighlightConfig {
                ids: vec![4],
                color: [0.0, 1.0, 0.0],
                opacity: 0.85,
                depth_threshold: 0.02,
            }),
            ..Frame::default()
        };
        f.surface_shaders.insert(
            1,
            SurfaceShaderData::new(
                r#"
fn eval_surface(in: SurfaceInput) -> SurfaceOutput {
    var o = surface_output_from_input(in);
    o.normal_offset = vec3f(0.8, 0.0, 0.0);
    return o;
}
"#,
            )
            .expect("refraction shader"),
        );
        f.instances.push(Instance::new(
            1,
            "bg_card",
            Primitive::Cube {
                half_extents: Vec3::new(1.0, 1.0, 0.001),
            },
            Vec3::new(0.0, 0.0, -0.001),
            Material::emissive(0.005, 0.005, 0.005, 1.0),
        ));
        f.instances.push(Instance::new(
            2,
            "left_red_card",
            Primitive::Cube {
                half_extents: Vec3::new(0.5, 1.0, 0.001),
            },
            Vec3::new(-0.5, 0.0, 0.08),
            Material::emissive(1.0, 0.0, 0.0, 1.0),
        ));
        let mut glass = Material::matte(0.0, 0.0, 0.0, 0.1);
        glass.albedo[3] = 0.34;
        glass.surface_shader = Some(1);
        glass.transmission = TransmissionConfig::new(factor, 1.5, 0.15);
        f.instances.push(Instance::new(
            3,
            "water_sheet",
            Primitive::Cube {
                half_extents: Vec3::new(0.175, 0.104, 0.001),
            },
            Vec3::new(0.0, 0.0, 0.176),
            glass,
        ));
        // Occluded strictly behind opaque Pass 1a `bg_card`, clear of `water_sheet` and row y=90.
        f.instances.push(Instance::new(
            4,
            "occluded_behind_bg",
            Primitive::cube(0.035, 0.035, 0.01),
            Vec3::new(0.32, 0.16, -0.05),
            Material::matte(0.9, 0.2, 0.2, 0.5),
        ));
        f
    };

    let f_ctrl = make_frame(0.0, true);
    let img_ctrl = r.render(&f_ctrl).expect("4x HDR refraction control + hl");
    let s_ctrl = r.last_render_stats().unwrap();
    assert_eq!(s_ctrl.refraction_passes, 0);
    assert_eq!(s_ctrl.msaa_depth_resolves, 2);

    let img_no_hl = r
        .render(&make_frame(1.0, false))
        .expect("4x HDR refraction without hl");
    let s_no_hl = r.last_render_stats().unwrap();
    assert_eq!(s_no_hl.refraction_passes, 1);
    assert_eq!(s_no_hl.msaa_depth_resolves, 1);

    let f_both = make_frame(1.0, true);
    let img_both = r.render(&f_both).expect("4x HDR refraction + hl");
    let s_both = r.last_render_stats().unwrap();
    assert_eq!(s_both.refraction_passes, 1);
    assert_eq!(
        s_both.msaa_depth_resolves, 2,
        "HDR refraction + occluded_highlight under 4x MSAA must resolve Pass 1a scene depth once + highlight depth once"
    );

    let (rl_ctrl, rr_ctrl, edge_ctrl) = measure_refraction_edge(&img_ctrl);
    let (rl_both, rr_both, edge_both) = measure_refraction_edge(&img_both);
    assert!(
        rl_ctrl > 120 && rr_ctrl < 30 && rl_both > 120 && rr_both < 30,
        "contrast lost across 4x refraction + hl: ctrl=({rl_ctrl},{rr_ctrl}) both=({rl_both},{rr_both})"
    );
    assert!(
        edge_both >= edge_ctrl + 4,
        "4x HDR refraction + hl must shift red edge right vs factor=0 baseline: ctrl={edge_ctrl}, both={edge_both}"
    );

    let vp = f_both
        .camera
        .view_projection(img_both.width(), img_both.height());
    let ndc = vp.project_point3(Vec3::new(0.32, 0.16, -0.05));
    let hx = ((ndc.x * 0.5 + 0.5) * img_both.width() as f32).round() as u32;
    let hy = ((1.0 - (ndc.y * 0.5 + 0.5)) * img_both.height() as f32).round() as u32;
    let px_both = img_both.pixel(hx, hy).unwrap();
    let px_no_hl = img_no_hl.pixel(hx, hy).unwrap();
    assert!(
        px_both[1] > 150 && px_both[1] > px_no_hl[1].saturating_add(100) && px_both[3] == 255,
        "occluded highlight must render visibly against Pass 1a resolved depth at ({hx},{hy}): both={px_both:?} no_hl={px_no_hl:?}"
    );
}

#[test]
fn msaa_4x_sdr_warm_passes_transparent_bg_and_highlight() {
    let mut f = Frame {
        camera: Camera {
            eye: Vec3::new(0.0, 0.0, 4.2),
            target: Vec3::ZERO,
            up: Vec3::Y,
            fov_y_deg: 50.0,
            near: 0.1,
            far: 40.0,
        },
        environment: Environment {
            transparent_background: true,
            ..Environment::default()
        },
        post_fx: PostFxConfig {
            hdr_pipeline: false,
            msaa_samples: 4,
            ..PostFxConfig::default()
        },
        occluded_highlight: Some(OccludedHighlightConfig {
            ids: vec![2, 4],
            color: [0.0, 1.0, 0.0],
            opacity: 0.85,
            depth_threshold: 0.02,
        }),
        ..Frame::default()
    };
    attach_rigid_skin_cube(&mut f, "skin_cube", Vec3::splat(0.3), 1);
    f.instances.push(Instance::new(
        1,
        "front_blocker",
        Primitive::cube(1.1, 0.9, 0.12),
        Vec3::new(0.0, 0.0, 0.7),
        Material::matte(0.2, 0.25, 0.3, 0.6),
    ));
    f.instances.push(Instance::new(
        2,
        "static_occluded",
        Primitive::cube(0.3, 0.3, 0.15),
        Vec3::new(-0.45, 0.0, -0.4),
        Material::matte(0.8, 0.2, 0.2, 0.5),
    ));
    f.instances.push(Instance::new(
        3,
        "static_translucent",
        Primitive::cube(0.25, 0.25, 0.1),
        Vec3::new(0.8, 0.45, 0.2),
        Material {
            albedo: [0.2, 0.5, 0.95, 0.5],
            ..Material::matte(0.2, 0.5, 0.95, 0.4)
        },
    ));
    f.instances.push(
        Instance::new(
            4,
            "skinned_occluded",
            Primitive::Custom("skin_cube".into()),
            Vec3::new(0.45, 0.0, -0.4),
            Material::matte(0.8, 0.3, 0.2, 0.5),
        )
        .with_skin_palette(1),
    );
    f.instances.push(
        Instance::new(
            5,
            "skinned_translucent",
            Primitive::Custom("skin_cube".into()),
            Vec3::new(-0.8, 0.45, 0.2),
            Material {
                albedo: [0.95, 0.4, 0.2, 0.5],
                ..Material::matte(0.95, 0.4, 0.2, 0.4)
            },
        )
        .with_skin_palette(1),
    );

    let mut r_cold = test_renderer(128, 96);
    let cold_img = r_cold.render(&f).expect("cold SDR 4x transparent + hl");

    let mut r_warm = test_renderer(128, 96);
    assert!(
        !r_warm
            .depth_view
            .texture()
            .usage()
            .contains(wgpu::TextureUsages::TEXTURE_BINDING)
    );
    let pw = r_warm.warm_passes(&f).expect("warm_passes SDR 4x");
    assert!(
        r_warm
            .depth_view
            .texture()
            .usage()
            .contains(wgpu::TextureUsages::TEXTURE_BINDING),
        "warm_passes on SDR 4x with occluded_highlight must upgrade depth_view to TEXTURE_BINDING"
    );
    assert_eq!(pw.counts.sdr_depth_resized, 1, "{pw:?}");
    assert!(pw.counts.msaa_pipelines_built > 0, "{pw:?}");
    assert!(pw.counts.msaa_targets_resized > 0, "{pw:?}");
    assert!(pw.counts.skin_pipelines_built > 0, "{pw:?}");
    assert!(pw.counts.highlight_pipelines_built > 0, "{pw:?}");
    assert!(pw.counts.highlight_targets_resized > 0, "{pw:?}");

    let pw2 = r_warm.warm_passes(&f).expect("repeat warm_passes SDR 4x");
    assert!(pw2.is_noop(), "{pw2:?}");

    let warm_img = r_warm.render(&f).expect("first live warmed SDR 4x frame");
    let stats = r_warm.last_render_stats().unwrap();
    assert!(stats.pass_setup.is_empty(), "{:?}", stats.pass_setup);
    assert_eq!(stats.msaa_depth_resolves, 2);
    assert_eq!(warm_img.rgba(), cold_img.rgba());
}

#[test]
fn msaa_4x_to_1x_toggle_keeping_occluded_highlight_releases_only_msaa_target() {
    let mut r = test_renderer(128, 96);
    let hl_cfg = OccludedHighlightConfig {
        ids: vec![2],
        color: [0.0, 1.0, 0.0],
        opacity: 1.0,
        depth_threshold: 0.02,
    };
    let mut frame = Frame {
        camera: Camera {
            eye: Vec3::new(0.0, 0.0, 3.6),
            target: Vec3::ZERO,
            up: Vec3::Y,
            fov_y_deg: 50.0,
            near: 0.1,
            far: 20.0,
        },
        sun: DirectionalLight {
            casts_shadow: false,
            ..DirectionalLight::default()
        },
        occluded_highlight: Some(hl_cfg.clone()),
        instances: vec![
            Instance::new(
                1,
                "blocker",
                Primitive::cube(0.9, 0.9, 0.15),
                Vec3::new(0.0, 0.0, 0.6),
                Material::matte(0.15, 0.15, 0.2, 0.7),
            ),
            Instance::new(
                2,
                "occluded_target",
                Primitive::cube(0.45, 0.45, 0.2),
                Vec3::new(0.0, 0.0, -0.5),
                Material::matte(0.8, 0.2, 0.2, 0.5),
            ),
        ],
        ..Frame::default()
    };

    for hdr in [false, true] {
        frame.post_fx.hdr_pipeline = hdr;
        frame.post_fx.msaa_samples = 4;
        frame.occluded_highlight = Some(hl_cfg.clone());
        let _img_4x = r
            .render(&frame)
            .unwrap_or_else(|e| panic!("hdr={hdr} 4x render: {e}"));
        assert!(r.msaa.as_ref().unwrap().has_targets());
        assert!(r.highlight.as_ref().unwrap().has_msaa_targets());
        assert_eq!(r.last_render_stats().unwrap().msaa_depth_resolves, 2);

        // Toggle 4x -> 1x while occluded_highlight stays Some(...): selected_msaa must be
        // released while `selected` stays allocated and keeps producing visible highlight.
        frame.post_fx.msaa_samples = 1;
        let img_1x_hl = r
            .render(&frame)
            .unwrap_or_else(|e| panic!("hdr={hdr} 1x highlight render: {e}"));
        assert!(!r.msaa.as_ref().unwrap().has_targets());
        assert!(!r.highlight.as_ref().unwrap().has_msaa_targets());
        assert_eq!(r.last_render_stats().unwrap().msaa_depth_resolves, 0);
        let center = img_1x_hl.pixel(64, 48).unwrap();
        assert!(
            center[1] > 150 && center[3] == 255,
            "hdr={hdr} 1x highlight must stay visible after 4x -> 1x toggle: {center:?}"
        );

        let mut f_no_hl = frame.clone();
        f_no_hl.occluded_highlight = None;
        let img_1x_no_hl = r
            .render(&f_no_hl)
            .unwrap_or_else(|e| panic!("hdr={hdr} 1x no-hl render: {e}"));
        assert!(
            img_1x_hl.diff(&img_1x_no_hl).unwrap().diff_pixels > 20,
            "hdr={hdr} 1x highlight must visibly differ from unhighlighted 1x frame"
        );
    }
}

#[test]
fn msaa_4x_coexists_with_headroom_z_depth_priming() {
    let mut frame = Frame {
        camera: Camera {
            eye: Vec3::new(0.0, 2.2, 6.2),
            target: Vec3::new(0.0, 0.7, 0.0),
            up: Vec3::Y,
            fov_y_deg: 50.0,
            near: 0.1,
            far: 60.0,
        },
        environment: Environment {
            sky_top: [0.08, 0.12, 0.2],
            sky_horizon: [0.18, 0.22, 0.28],
            ground_color: [0.05, 0.05, 0.06],
            ambient_intensity: 0.35,
            fog_density: 0.0,
            transparent_background: false,
            ..Environment::default()
        },
        sun: DirectionalLight {
            direction: Vec3::new(-0.35, -0.7, -0.6).normalize(),
            color: [1.0, 0.95, 0.88],
            intensity: 2.2,
            casts_shadow: true,
            ..DirectionalLight::default()
        },
        planar_reflection: Some(PlanarReflectionConfig::new(0.0)),
        post_fx: PostFxConfig {
            hdr_pipeline: true,
            msaa_samples: 4,
            ..PostFxConfig::default()
        },
        instances: vec![
            // Horizontal planar reflection floor at y = 0.
            Instance::new(
                1,
                "mirror_floor",
                Primitive::plane(8.0, 8.0),
                Vec3::ZERO,
                Material {
                    reflection_strength: 0.85,
                    ..Material::matte(0.25, 0.28, 0.32, 0.18)
                },
            )
            .with_cast_shadow(false),
            // Steeply sloped opaque HDR slab strictly above y = 0 (exercises both
            // per-subsample slope depth safety and Pass 0r mirror retention).
            Instance::new(
                2,
                "sloped_slab",
                Primitive::cube(1.1, 1.0, 0.08),
                Vec3::new(-0.9, 1.35, 0.2),
                Material::matte(0.85, 0.25, 0.18, 0.45),
            )
            .with_rotation(spatial::quat_mul(
                spatial::quat_from_rotation_y(0.65),
                spatial::quat_from_rotation_x(1.05),
            )),
            // Distinct opaque object strictly above the reflection plane.
            Instance::new(
                3,
                "floating_pillar",
                Primitive::cube(0.45, 0.65, 0.45),
                Vec3::new(1.1, 1.25, -0.4),
                Material::matte(0.18, 0.62, 0.88, 0.35),
            ),
        ],
        ..Frame::default()
    };

    let mut r_unprimed = test_renderer(160, 120);
    r_unprimed.set_depth_priming_enabled(false);
    let img_4x_unprimed = r_unprimed.render(&frame).expect("4x MSAA unprimed");
    let unprimed_stats = r_unprimed.last_render_stats().unwrap();
    assert_eq!(unprimed_stats.per_view[0].depth_prime_draws, 0);
    assert_eq!(unprimed_stats.per_view[0].reflection_prime_draws, 0);
    assert_eq!(unprimed_stats.reflection_passes, 1);

    let mut r = test_renderer(160, 120);
    r.set_depth_priming_enabled(true);
    let warm = r
        .warm_passes(&frame)
        .expect("warm_passes 4x MSAA with depth priming");
    assert_eq!(warm.counts.depth_prime_pipelines_built, 1, "{warm:?}");
    assert!(
        r.priming.main.is_none() && r.priming.mirror.is_some(),
        "4x MSAA warm must build only the 1x mirror priming pipeline"
    );

    let img_4x_primed = r.render(&frame).expect("4x MSAA with depth priming");
    let stats_4x = r.last_render_stats().unwrap();
    assert!(stats_4x.pass_setup.is_empty(), "{:?}", stats_4x.pass_setup);
    assert_eq!(stats_4x.per_view[0].depth_prime_draws, 0);
    assert!(
        stats_4x.per_view[0].reflection_prime_draws > 0,
        "1x Pass 0r planar reflection must still prime under 4x MSAA: {stats_4x:?}"
    );
    assert_eq!(stats_4x.msaa_depth_resolves, 1);
    assert_eq!(stats_4x.reflection_passes, 1);
    assert_eq!(
        img_4x_primed.rgba(),
        img_4x_unprimed.rgba(),
        "4x MSAA with Headroom Z enabled must match unprimed 4x MSAA bit-for-bit with zero sloped-edge dropout"
    );

    // Non-vacuous check: both the sloped slab and its mirror reflection appear.
    let mut r_no_refl = test_renderer(160, 120);
    let mut f_no_refl = frame.clone();
    f_no_refl.planar_reflection = None;
    let img_no_refl = r_no_refl.render(&f_no_refl).expect("4x without reflection");
    assert!(
        img_4x_primed.diff(&img_no_refl).unwrap().diff_pixels > 50,
        "planar reflection must visibly contribute to rendered image"
    );

    // Exercise Pass 1a/1b refraction branch under 4x MSAA + Headroom Z enabled.
    let mut f_refr = frame.clone();
    f_refr.instances.push(Instance::new(
        4,
        "glass_pane",
        Primitive::cube(0.7, 0.55, 0.06),
        Vec3::new(0.0, 1.0, 2.2),
        Material::with_transmission(
            Material::matte(0.9, 0.96, 1.0, 0.08),
            TransmissionConfig::new(0.85, 1.45, 0.25),
        ),
    ));
    let img_refr_primed = r.render(&f_refr).expect("4x refraction primed");
    let stats_refr = r.last_render_stats().unwrap();
    assert_eq!(stats_refr.refraction_passes, 1);
    assert_eq!(stats_refr.per_view[0].depth_prime_draws, 0);
    assert!(stats_refr.per_view[0].reflection_prime_draws > 0);
    assert_eq!(stats_refr.msaa_depth_resolves, 1);
    assert!(r.priming.main.is_none());
    let img_refr_unprimed = r_unprimed.render(&f_refr).expect("4x refraction unprimed");
    assert_eq!(img_refr_primed.rgba(), img_refr_unprimed.rgba());

    // Switching back to 1x MSAA with depth priming enabled builds main primer and runs Pass 1 priming.
    frame.post_fx.msaa_samples = 1;
    let _img_1x_primed = r.render(&frame).expect("1x MSAA with depth priming");
    let stats_1x = r.last_render_stats().unwrap();
    assert!(r.priming.main.is_some());
    assert!(
        stats_1x.per_view[0].depth_prime_draws > 0,
        "1x MSAA must run Pass 1 depth priming: {stats_1x:?}"
    );
    assert!(stats_1x.per_view[0].reflection_prime_draws > 0);
    assert_eq!(stats_1x.msaa_depth_resolves, 0);
}
