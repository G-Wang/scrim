//! A moving off-camera caster must not change the projection on the visible floor.
use super::*;
use crate::{InstanceSelection, Material, MultiviewCapture, MultiviewConfig, ViewCamera, ViewSpec};

fn courtyard() -> Frame {
    let mut frame = Frame::default();
    frame.camera.eye = Vec3::new(0.0, 2.0, 2.0);
    frame.camera.target = Vec3::ZERO;
    frame.environment.fog_density = 0.0;
    frame.instances = vec![
        Instance::new(
            1,
            "floor",
            Primitive::plane(5.0, 5.0),
            Vec3::ZERO,
            Material::default(),
        ),
        Instance::new(
            2,
            "block",
            Primitive::cube(0.64, 0.72, 0.35),
            Vec3::Y * 0.72,
            Material::default(),
        ),
        Instance::new(
            3,
            "distant",
            Primitive::cube(0.4, 1.0, 0.4),
            Vec3::new(10.0, 1.0, 0.0),
            Material::default(),
        ),
    ];
    frame
}

fn check_views(r: &mut Renderer, f: &Frame, expected: &RenderedImage) {
    let RenderConfig { width, height, .. } = r.config();
    let (tex, target) = post_fx_tests::make_target(&r.device, r.target_format, width, height);
    r.render_to_view(f, &target, width, height).unwrap();
    let image = r
        .readback(r.device.create_command_encoder(&Default::default()), &tex)
        .unwrap();
    assert!(image.diff(expected).unwrap().exact_match, "host target");

    // The isolated selection omits the distant caster, so a refit here would
    // silently shift the shadow even when both paths use the same camera.
    let side = Camera {
        eye: Vec3::new(-2.0, 2.0, 0.0),
        ..f.camera.clone()
    };
    let mut mv = MultiviewCapture::new(MultiviewConfig {
        selection: InstanceSelection::Ids(vec![1, 2]),
        isolate: true,
        views: vec![
            ViewSpec {
                name: "front".into(),
                camera: ViewCamera::Absolute(f.camera.clone()),
            },
            ViewSpec {
                name: "side".into(),
                camera: ViewCamera::Absolute(side.clone()),
            },
        ],
        width,
        height,
        max_ticks: 1,
        cols: 2,
        pad: 0,
    })
    .unwrap();
    mv.capture_frame(r, f).unwrap();
    let output = mv.finish().unwrap();
    assert!(
        output.images[0].diff(expected).unwrap().exact_match,
        "isolated front"
    );
    let mut reference = f.clone();
    reference.camera = side;
    reference.instances.truncate(2);
    let other = r.render(&reference).unwrap();
    assert!(
        output.images[1].diff(&other).unwrap().exact_match,
        "isolated side"
    );
    assert!(!other.diff(expected).unwrap().exact_match);
}

#[test]
fn fixed_sun_bounds_stabilize_visible_shadows_across_views() {
    let cfg = RenderConfig {
        width: 321,
        height: 201,
        shadow_size: 512,
        backend: BackendPref::Auto,
    };
    let mut r = Renderer::new(cfg).unwrap();
    let bounds = Aabb {
        min: Vec3::new(-5.0, -1.0, -5.0),
        max: Vec3::new(11.0, 4.0, 5.0),
    };
    for hdr in [false, true] {
        if hdr && !r.hdr_supported() {
            continue;
        }
        let mut f = courtyard();
        f.post_fx.hdr_pipeline = hdr;
        let auto = r.render(&f).unwrap();
        f.instances[2].position.x += 0.05;
        let auto_delta = auto.diff(&r.render(&f).unwrap()).unwrap().diff_pixels;
        assert!(auto_delta > 0, "automatic fit follows the distant caster");
        f.sun = f.sun.with_shadow_bounds(bounds);
        let fixed = r.render(&f).unwrap();
        f.instances[2].position.x = 10.0;
        let fixed_delta = fixed.diff(&r.render(&f).unwrap()).unwrap().diff_pixels;
        assert_eq!(fixed_delta, 0);
        check_views(&mut r, &f, &fixed);
        f.instances[1].cast_shadow = false;
        let visible_delta = fixed.diff(&r.render(&f).unwrap()).unwrap().diff_pixels;
        assert!(visible_delta > 0, "the block still casts a visible shadow");
        eprintln!(
            "{:?} hdr={hdr} automatic={auto_delta} fixed={fixed_delta} visible={visible_delta}",
            r.adapter_summary()
        );

        // Changing the actual coverage, not just enabling a flag, matters.
        let offset = Vec3::X * 1000.0;
        f.sun.shadow_bounds = Some(Aabb {
            min: bounds.min + offset,
            max: bounds.max + offset,
        });
        let outside = r.render(&f).unwrap();
        f.instances[1].cast_shadow = true;
        assert!(outside.diff(&r.render(&f).unwrap()).unwrap().exact_match);
        f.sun.shadow_bounds = Some(bounds);
        assert!(fixed.diff(&r.render(&f).unwrap()).unwrap().exact_match);

        // Seeking directly to the original automatic frame also works.
        f.sun.shadow_bounds = None;
        assert!(auto.diff(&r.render(&f).unwrap()).unwrap().exact_match);
    }

    let mut f = courtyard();
    let custom = crate::mesh::build_cube(Vec3::new(2.0, 1.0, 1.0));
    f.custom_meshes.insert("custom".into(), custom);
    f.instances[1].scale.x = f32::MAX;
    for mesh in [
        Primitive::cube(2.0, 1.0, 1.0),
        Primitive::Custom("custom".into()),
    ] {
        f.instances[1].mesh = mesh;
        for fit in [None, Some(bounds)] {
            f.sun.shadow_bounds = fit;
            // A finite model matrix can still overflow when applied to a vertex.
            f.validate().unwrap();
            let err = r.render(&f).unwrap_err();
            assert_eq!(err.code, "E-RENDER");
            assert!(err.message.contains("non-finite"), "{err}");
        }
    }
}

#[test]
fn small_scale_tool_casts_consistent_directional_shadow_across_uniform_scales() {
    let mut r = Renderer::new(RenderConfig {
        width: 512,
        height: 512,
        shadow_size: 1024,
        backend: if cfg!(target_os = "macos") {
            BackendPref::Auto
        } else {
            BackendPref::Software
        },
    })
    .expect("renderer");
    let mat = Material::matte(0.58, 0.58, 0.58, 0.9);

    let make_scene = |size: f32, bounds: bool, bias: Option<crate::DirectionalShadowBias>| {
        let mut f = Frame {
            camera: Camera {
                eye: Vec3::Y * 0.128 * size,
                target: Vec3::ZERO,
                up: -Vec3::Z,
                near: 0.003 * size,
                far: 0.8 * size,
                fov_y_deg: 53.13,
            },
            ..Default::default()
        };
        f.sun.casts_shadow = true;
        f.sun.direction = Vec3::new(1.0, -1.0, 0.0).normalize();
        f.sun.color = [1.0; 3];
        f.sun.intensity = 2.0;
        f.sun.shadow_bounds = bounds.then_some(Aabb {
            min: Vec3::splat(-0.1 * size),
            max: Vec3::splat(0.1 * size),
        });
        f.sun.shadow_bias = bias;
        f.environment.ambient_intensity = 0.0;
        f.environment.fog_density = 0.0;
        let mut plane = Instance::new(
            1,
            "surface",
            Primitive::plane(0.088 * size, 0.088 * size),
            Vec3::ZERO,
            mat,
        );
        plane.cast_shadow = false;
        f.instances.push(plane);
        f
    };

    // 1. Scale-invariant TexelScaled bias reproduces identical crisp shadows across 1x, 2x, 4x, 10x.
    let mut band_widths = Vec::new();
    for size in [1.0f32, 2.0, 4.0, 10.0] {
        let mut f = make_scene(
            size,
            true,
            Some(crate::DirectionalShadowBias::texel_default()),
        );
        let free = r.render(&f).expect("open control");
        f.instances.push(Instance::new(
            2,
            "instrument",
            Primitive::cube(0.004 * size, 0.004 * size, 0.044 * size),
            Vec3::Y * 0.012 * size,
            mat,
        ));
        let blocked = r.render(&f).expect("blocked tool");
        let px = |im: &RenderedImage, x: u32| im.pixel(x, 256).unwrap()[0];
        let a = px(&free, 304);
        let b = px(&blocked, 304);
        let band: Vec<u32> = (278..360).filter(|&x| px(&blocked, x) < a / 2).collect();
        assert!(a > 100, "scale={size}: open worktop pixel too dark ({a})");
        assert!(
            b < a / 4 && band.len() > 40,
            "scale={size}: expected crisp shadow at 12 mm under TexelScaled bias (open={a}, blocked={b}, dark_px={})",
            band.len()
        );
        band_widths.push(band.len());
    }
    let min_w = *band_widths.iter().min().unwrap();
    let max_w = *band_widths.iter().max().unwrap();
    assert!(
        max_w - min_w <= 2,
        "uniform world scaling must preserve shadow footprint within <=2 px: widths={band_widths:?}"
    );

    // 2. Explicit Fixed bias override at 1:1 scale also casts a clean shadow.
    let mut fixed_f = make_scene(
        1.0,
        true,
        Some(crate::DirectionalShadowBias::fixed(0.0006, 0.0008)),
    );
    let fixed_free = r.render(&fixed_f).expect("fixed open");
    fixed_f.instances.push(Instance::new(
        2,
        "instrument",
        Primitive::cube(0.004, 0.004, 0.044),
        Vec3::Y * 0.012,
        mat,
    ));
    let fixed_blocked = r.render(&fixed_f).expect("fixed blocked");
    let a = fixed_free.pixel(304, 256).unwrap()[0];
    let b = fixed_blocked.pixel(304, 256).unwrap()[0];
    assert!(
        b < a / 4,
        "Fixed bias at 1:1 scale must cast a dark shadow: open={a}, blocked={b}"
    );

    // 3. Automatic shadow bounds (shadow_bounds == None) with TexelScaled also lifts the 4 m floor.
    let mut auto_f = make_scene(
        1.0,
        false,
        Some(crate::DirectionalShadowBias::texel_default()),
    );
    let auto_free = r.render(&auto_f).expect("auto open");
    auto_f.instances.push(Instance::new(
        2,
        "instrument",
        Primitive::cube(0.004, 0.004, 0.044),
        Vec3::Y * 0.012,
        mat,
    ));
    let auto_blocked = r.render(&auto_f).expect("auto blocked");
    let auto_a = auto_free.pixel(304, 256).unwrap()[0];
    let auto_b = auto_blocked.pixel(304, 256).unwrap()[0];
    assert!(
        auto_b < auto_a / 4,
        "auto-fit small-scale scene with TexelScaled must cast a dark shadow: open={auto_a}, blocked={auto_b}"
    );
}

#[test]
fn texel_scaled_bias_avoids_acne_on_grazing_slopes_and_large_outdoor_scenes() {
    let mut r = Renderer::new(RenderConfig {
        width: 256,
        height: 256,
        shadow_size: 512,
        backend: if cfg!(target_os = "macos") {
            BackendPref::Auto
        } else {
            BackendPref::Software
        },
    })
    .expect("renderer");

    // 1. Sloped matte receiver under grazing sun (self-casting enabled): zero shadow acne striping.
    let mut slope_frame = Frame {
        camera: Camera {
            eye: Vec3::new(0.0, 4.0, 5.0),
            target: Vec3::ZERO,
            up: Vec3::Y,
            fov_y_deg: 45.0,
            near: 0.1,
            far: 40.0,
        },
        ..Default::default()
    };
    slope_frame.sun.direction = Vec3::new(0.75, -0.55, 0.35).normalize();
    slope_frame.sun.casts_shadow = true;
    slope_frame.sun.shadow_bias = Some(crate::DirectionalShadowBias::texel_default());
    slope_frame.environment.ambient_intensity = 0.0;
    slope_frame.environment.fog_density = 0.0;
    let mut ramp = Instance::new(
        1,
        "ramp",
        Primitive::cube(3.0, 0.2, 3.0),
        Vec3::ZERO,
        Material::matte(0.7, 0.7, 0.7, 0.85),
    );
    ramp.rotation = scrim_math::spatial::quat_from_rotation_x(0.45);
    slope_frame.instances.push(ramp);

    let with_shadow = r.render(&slope_frame).expect("slope with shadow");
    slope_frame.sun.casts_shadow = false;
    let without_shadow = r.render(&slope_frame).expect("slope without shadow");
    // Center patch on the lit ramp must have zero shadow acne compared to unshadowed control.
    let mut max_diff = 0u8;
    for y in 96..160 {
        for x in 96..160 {
            let p_on = with_shadow.pixel(x, y).unwrap()[0];
            let p_off = without_shadow.pixel(x, y).unwrap()[0];
            max_diff = max_diff.max(p_on.abs_diff(p_off));
        }
    }
    assert!(
        max_diff <= 2,
        "grazing sloped receiver must have zero shadow acne under TexelScaled default (max_diff={max_diff})"
    );

    // 2. Large outdoor scene (shadow_bounds = ±60 m, radius = 120 m): clean open ground + crisp pillar shadow.
    let mut outdoor = Frame {
        camera: Camera {
            eye: Vec3::new(0.0, 12.0, 16.0),
            target: Vec3::new(0.0, 0.0, 0.0),
            up: Vec3::Y,
            fov_y_deg: 45.0,
            near: 0.2,
            far: 200.0,
        },
        ..Default::default()
    };
    outdoor.sun.direction = Vec3::new(1.0, -1.0, 0.0).normalize();
    outdoor.sun.casts_shadow = true;
    outdoor.sun.shadow_bounds = Some(Aabb {
        min: Vec3::new(-60.0, -2.0, -60.0),
        max: Vec3::new(60.0, 30.0, 60.0),
    });
    outdoor.sun.shadow_bias = Some(crate::DirectionalShadowBias::texel_default());
    outdoor.environment.ambient_intensity = 0.0;
    outdoor.environment.fog_density = 0.0;
    outdoor.instances.push(Instance::new(
        1,
        "ground",
        Primitive::plane(60.0, 60.0),
        Vec3::ZERO,
        Material::matte(0.65, 0.65, 0.65, 0.9),
    ));
    outdoor.instances.push(Instance::new(
        2,
        "pillar",
        Primitive::cube(1.2, 4.0, 1.2),
        Vec3::new(-2.0, 4.0, 0.0),
        Material::matte(0.6, 0.6, 0.6, 0.9),
    ));

    let out_on = r.render(&outdoor).expect("outdoor shadowed");
    outdoor.sun.casts_shadow = false;
    let out_off = r.render(&outdoor).expect("outdoor unshadowed");
    // Open ground on the sunward (-X) side must be completely free of shadow acne.
    let mut open_acne = 0u8;
    for y in 150..210 {
        for x in 20..70 {
            open_acne = open_acne
                .max(out_on.pixel(x, y).unwrap()[0].abs_diff(out_off.pixel(x, y).unwrap()[0]));
        }
    }
    assert!(
        open_acne <= 2,
        "large outdoor ground must remain acne-free under TexelScaled default (open_acne={open_acne})"
    );
    // Shadow cast along +X from the pillar at (-2, 4, 0) must darken pixels to the right of center.
    let mut darkest_shadow_drop = 0u8;
    for y in 115..165 {
        for x in 125..195 {
            let drop =
                out_off.pixel(x, y).unwrap()[0].saturating_sub(out_on.pixel(x, y).unwrap()[0]);
            darkest_shadow_drop = darkest_shadow_drop.max(drop);
        }
    }
    assert!(
        darkest_shadow_drop > 80,
        "large outdoor pillar must still cast a strong directional shadow (drop={darkest_shadow_drop})"
    );
}

/// Measures Issue #161 diagonal shadow-edge stair-stepping metrics on a workbench render:
/// `(peak_px, rms_px, median_10_90_width_px, sample_rows, lit_ref, min_dark)`.
fn measure_diagonal_shadow_edge(
    img: &RenderedImage,
    y_range: std::ops::Range<u32>,
    lit_ref_x: u32,
) -> (f64, f64, f64, usize, u8, u8) {
    let w = img.width();
    let mut crossings: Vec<(f64, f64)> = Vec::new();
    let mut widths: Vec<f64> = Vec::new();
    let mut lit_min = u8::MAX;
    let mut dark_min = u8::MAX;

    let find_crossing = |row: &[u8], thr: f64| -> Option<f64> {
        for x in 1..row.len() {
            let a = f64::from(row[x - 1]);
            let b = f64::from(row[x]);
            if (a <= thr && b >= thr) || (a >= thr && b <= thr) {
                let d = b - a;
                let frac = if d.abs() < 1e-9 { 0.0 } else { (thr - a) / d };
                return Some((x - 1) as f64 + frac);
            }
        }
        None
    };

    for y in y_range {
        let mut row = Vec::with_capacity(w as usize);
        for x in 0..w {
            let r = img.pixel(x, y).unwrap()[0];
            row.push(r);
            if r < dark_min {
                dark_min = r;
            }
        }
        let lit = row[lit_ref_x as usize];
        if lit < lit_min {
            lit_min = lit;
        }
        let lit_f = f64::from(lit);
        if let Some(x50) = find_crossing(&row, 0.5 * lit_f) {
            crossings.push((f64::from(y), x50));
            if let (Some(x10), Some(x90)) = (
                find_crossing(&row, 0.1 * lit_f),
                find_crossing(&row, 0.9 * lit_f),
            ) {
                widths.push((x90 - x10).abs());
            }
        }
    }
    assert!(
        crossings.len() >= 100,
        "expected >= 100 edge crossing rows, got {}",
        crossings.len()
    );
    assert!(
        widths.len() >= 100,
        "expected >= 100 10-90% width rows, got {}",
        widths.len()
    );

    let n = crossings.len() as f64;
    let mean_y = crossings.iter().map(|(y, _)| *y).sum::<f64>() / n;
    let mean_x = crossings.iter().map(|(_, x)| *x).sum::<f64>() / n;
    let mut num = 0.0;
    let mut den = 0.0;
    for &(y, x) in &crossings {
        num += (y - mean_y) * (x - mean_x);
        den += (y - mean_y) * (y - mean_y);
    }
    let a = num / den;
    let b = mean_x - a * mean_y;

    let mut peak = 0.0_f64;
    let mut sum_sq = 0.0_f64;
    for &(y, x) in &crossings {
        let err = (x - (a * y + b)).abs();
        if err > peak {
            peak = err;
        }
        sum_sq += err * err;
    }
    let rms = (sum_sq / n).sqrt();
    widths.sort_by(f64::total_cmp);
    let median_w = widths[widths.len() / 2];
    (peak, rms, median_w, crossings.len(), lit_min, dark_min)
}

fn workbench_probe_frame(cascade: Option<crate::DirectionalShadowCascadeConfig>) -> Frame {
    let mat = Material::matte(0.58, 0.58, 0.58, 0.9);
    let mut f = Frame {
        camera: Camera {
            eye: Vec3::new(0.0, 0.31, 0.0),
            target: Vec3::ZERO,
            up: -Vec3::Z,
            fov_y_deg: 39.0,
            near: 0.015,
            far: 12.0,
        },
        ..Default::default()
    };
    f.sun.direction = Vec3::new(1.0, -1.0, 0.0).normalize();
    f.sun.color = [1.0, 1.0, 1.0];
    f.sun.intensity = 2.0;
    f.sun.casts_shadow = true;
    f.sun.shadow_bounds = Some(Aabb {
        min: Vec3::splat(-6.0),
        max: Vec3::splat(6.0),
    });
    f.sun.shadow_cascade = cascade;
    f.environment.ambient_intensity = 0.0;
    f.environment.fog_density = 0.0;

    let mut worktop = Instance::new(1, "worktop", Primitive::plane(0.4, 0.4), Vec3::ZERO, mat);
    worktop.cast_shadow = false;
    f.instances.push(worktop);

    let mut frame_bar = Instance::new(
        2,
        "window_frame",
        Primitive::cube(0.18, 0.018, 0.36),
        Vec3::new(-0.798, 0.6, 0.0),
        mat,
    );
    frame_bar.rotation = scrim_math::spatial::quat_from_rotation_y(0.256);
    frame_bar.cast_shadow = true;
    f.instances.push(frame_bar);
    f
}

#[test]
fn csm_2split_workbench_probe_sharpens_closeup_preserves_offcamera_caster_and_room_multiview() {
    let cfg = RenderConfig {
        width: 960,
        height: 540,
        shadow_size: 1024,
        backend: if cfg!(target_os = "macos") {
            BackendPref::Auto
        } else {
            BackendPref::Software
        },
    };
    let mut r = Renderer::new(cfg).expect("renderer");
    assert!(r.last_shadow_diagnostics().is_empty());

    // 1. Single-map 12 m room baseline (`h = 6 m`, `shadow_size = 1024`) reproduces #161 stair-stepping.
    let single_frame = workbench_probe_frame(None);
    let single_img = r.render(&single_frame).expect("single-map render");
    let (single_peak, single_rms, single_width, single_rows, single_lit, single_dark) =
        measure_diagonal_shadow_edge(&single_img, 10..530, 950);
    assert!(
        single_lit > 100 && single_dark < single_lit / 4,
        "single-map baseline must have clear lit/shadow contrast (lit={single_lit}, dark={single_dark})"
    );
    assert!(
        single_peak > 10.0 && single_width > 60.0,
        "single-map 12 m room baseline must exhibit coarse stair-stepping (peak={single_peak:.2}, rms={single_rms:.2}, width={single_width:.2}, rows={single_rows})"
    );
    let single_diag = r.last_shadow_diagnostics();
    assert_eq!(single_diag.len(), 1);
    assert_eq!(single_diag[0].active_cascades, 1);
    assert_eq!(single_diag[0].atlas_size, [1024, 1024]);
    assert_eq!(single_diag[0].near_split, None);
    let single_far = single_diag[0].far_split.expect("far split diagnostics");
    assert!(single_far.world_texel_m > 0.02);

    // 2. Opt-in 2-split CSM (`near_split_distance_m = 0.8 m`) on the exact same `shadow_size = 1024`
    //    packs `[2048, 1024]` into the existing `shadow_map` binding (+0 texture slots) and cuts
    //    edge stair-stepping & penumbra width by > 6x while preserving the off-camera window frame.
    let csm_frame = workbench_probe_frame(Some(crate::DirectionalShadowCascadeConfig::new(0.8)));
    let csm_img = r.render(&csm_frame).expect("2-split CSM render");
    let (csm_peak, csm_rms, csm_width, csm_rows, csm_lit, csm_dark) =
        measure_diagonal_shadow_edge(&csm_img, 10..530, 950);
    eprintln!(
        "Issue #161 probe (960x540, shadow_size=1024): single(peak={single_peak:.2}px, rms={single_rms:.2}px, w10_90={single_width:.2}px) vs 2-split CSM(peak={csm_peak:.2}px, rms={csm_rms:.2}px, w10_90={csm_width:.2}px)"
    );
    assert!(
        csm_lit > 100 && csm_dark < csm_lit / 4,
        "off-camera window frame must still cast a full dark shadow in Split 0 (lit={csm_lit}, dark={csm_dark}, rows={csm_rows})"
    );
    assert!(
        csm_peak < single_peak / 6.0 && csm_peak < 3.0,
        "2-split CSM must cut diagonal peak residual by >6x (single={single_peak:.2}, csm={csm_peak:.2})"
    );
    assert!(
        csm_rms < single_rms / 6.0 && csm_rms < 1.5,
        "2-split CSM must cut diagonal RMS residual by >6x (single={single_rms:.2}, csm={csm_rms:.2})"
    );
    assert!(
        csm_width < single_width / 6.0 && csm_width < 20.0,
        "2-split CSM must cut 10-90% transition width by >6x (single={single_width:.2}, csm={csm_width:.2})"
    );
    let csm_diag = r.last_shadow_diagnostics();
    assert_eq!(csm_diag.len(), 1);
    assert_eq!(csm_diag[0].active_cascades, 2);
    assert_eq!(csm_diag[0].atlas_size, [2048, 1024]);
    let near = csm_diag[0].near_split.expect("near split diagnostics");
    let far = csm_diag[0].far_split.expect("far split diagnostics");
    assert!(
        near.world_texel_m < far.world_texel_m / 10.0,
        "Split 0 texel pitch ({}) must be >10x finer than Split 1 ({})",
        near.world_texel_m,
        far.world_texel_m
    );
    assert_eq!(r.last_render_stats().unwrap().shadow_passes, 2);

    // 3. Shared-`Frame` MultiviewCapture: close-up workbench + distant room overview simultaneously
    //    keep crisp workbench shadows (Split 0) AND full distant room shadows (Split 1).
    let mut shared = csm_frame.clone();
    let mat = Material::matte(0.58, 0.58, 0.58, 0.9);
    let mut room_floor = Instance::new(
        3,
        "room_floor",
        Primitive::plane(6.0, 6.0),
        Vec3::new(0.0, -0.05, 0.0),
        mat,
    );
    room_floor.cast_shadow = false;
    shared.instances.push(room_floor);
    shared.instances.push(Instance::new(
        4,
        "room_pillar",
        Primitive::cube(0.35, 0.9, 0.35),
        Vec3::new(2.2, 0.85, 0.0),
        mat,
    ));

    let room_cam = Camera {
        eye: Vec3::new(3.2, 4.2, 5.2),
        target: Vec3::new(2.9, 0.0, 0.0),
        up: Vec3::Y,
        fov_y_deg: 45.0,
        near: 0.1,
        far: 30.0,
    };
    let mut mv = MultiviewCapture::new(MultiviewConfig {
        selection: InstanceSelection::IdRange(1..=4),
        isolate: false,
        views: vec![
            ViewSpec {
                name: "workbench".into(),
                camera: ViewCamera::Absolute(shared.camera.clone()),
            },
            ViewSpec {
                name: "room".into(),
                camera: ViewCamera::Absolute(room_cam.clone()),
            },
        ],
        width: 480,
        height: 270,
        max_ticks: 1,
        cols: 2,
        pad: 0,
    })
    .unwrap();
    let mut r_mv = Renderer::new(RenderConfig {
        width: 480,
        height: 270,
        shadow_size: 1024,
        backend: cfg.backend,
    })
    .expect("multiview renderer");
    mv.capture_frame(&mut r_mv, &shared).expect("multiview CSM");
    let mv_out = mv.finish().unwrap();
    assert_eq!(r_mv.last_shadow_diagnostics().len(), 2);
    assert_eq!(r_mv.last_shadow_diagnostics()[0].active_cascades, 2);
    assert_eq!(r_mv.last_shadow_diagnostics()[1].active_cascades, 2);

    // Room view must show a strong dark shadow from `room_pillar` (at x > 2.2, distance > 5 m -> Split 1).
    let mut shared_no_pillar = shared.clone();
    shared_no_pillar.camera = room_cam.clone();
    shared_no_pillar.instances.pop();
    let room_unshadowed = r_mv.render(&shared_no_pillar).unwrap();
    let mut room_shadow_pixels = 0usize;
    for y in 40..230 {
        for x in 180..420 {
            let unlit = room_unshadowed.pixel(x, y).unwrap()[0];
            let lit = mv_out.images[1].pixel(x, y).unwrap()[0];
            if unlit > 90 && unlit.saturating_sub(lit) > 50 {
                room_shadow_pixels += 1;
            }
        }
    }
    assert!(
        room_shadow_pixels > 250,
        "room camera sharing the same Frame must keep distant Split 1 pillar shadows (shadow_px={room_shadow_pixels})"
    );

    // Close-up tile in the same multiview capture stays sharp.
    let (mv_peak, mv_rms, mv_w, _, mv_lit, mv_dark) =
        measure_diagonal_shadow_edge(&mv_out.images[0], 10..260, 470);
    assert!(mv_lit > 100 && mv_dark < mv_lit / 4);
    assert!(
        mv_peak < 2.0 && mv_rms < 1.0 && mv_w < 12.0,
        "multiview close-up tile must remain crisp (peak={mv_peak:.2}, rms={mv_rms:.2}, width={mv_w:.2})"
    );
}

#[test]
fn csm_2split_smooth_camera_motion_texel_snapping_and_blend_continuity() {
    // 1. CPU exact texel-snapping invariance & rotation-invariant radius check.
    let base = workbench_probe_frame(Some(crate::DirectionalShadowCascadeConfig::new(0.8)));
    let bounds = base.sun.shadow_bounds.unwrap();
    let far_proj = build_sun_shadow_projection(&base.sun, bounds, 1024).unwrap();
    let cascade = base.sun.shadow_cascade.unwrap();
    let p0 = shadow::build_near_cascade_projection(
        &base.sun,
        cascade,
        &base.camera,
        480,
        270,
        bounds,
        far_proj,
        1024,
    )
    .unwrap()
    .expect("near split active");

    // Tiny sub-texel camera shift inside the same snapped texel bin keeps light_vp bit-identical
    // along X/Y light axes, and a pure camera yaw rotation keeps radius/world_texel bit-identical.
    let mut cam_rot = base.camera.clone();
    cam_rot.up = Vec3::new(0.3, 0.0, -0.95).normalize();
    let p_rot = shadow::build_near_cascade_projection(
        &base.sun, cascade, &cam_rot, 480, 270, bounds, far_proj, 1024,
    )
    .unwrap()
    .expect("near split rotated");
    assert_eq!(
        p0.projection.radius.to_bits(),
        p_rot.projection.radius.to_bits(),
        "near cascade radius must be strictly invariant to camera orientation"
    );
    assert_eq!(
        p0.projection.world_texel.to_bits(),
        p_rot.projection.world_texel.to_bits()
    );

    // Shifting by < 0.25 texels around the centered bin keeps shadow UV bit-identical (zero crawl),
    // and shifting by exact integer shadow texels shifts shadow UV by exact integer texels.
    let to_sun = -base.sun.direction.normalize();
    let s_axis = (-to_sun).cross(Vec3::Y).normalize();
    let mut cam_subtexel = base.camera.clone();
    cam_subtexel.eye += s_axis * (0.2 * p0.projection.world_texel);
    cam_subtexel.target += s_axis * (0.2 * p0.projection.world_texel);
    let p_sub = shadow::build_near_cascade_projection(
        &base.sun,
        cascade,
        &cam_subtexel,
        480,
        270,
        bounds,
        far_proj,
        1024,
    )
    .unwrap()
    .expect("near split sub-texel");
    let origin_uv0 = p0.projection.light_vp.project_point3(Vec3::ZERO);
    let origin_uv_sub = p_sub.projection.light_vp.project_point3(Vec3::ZERO);
    assert_eq!(
        origin_uv0.x.to_bits(),
        origin_uv_sub.x.to_bits(),
        "sub-texel camera shift inside the same snap bin must keep light_vp X bit-identical"
    );

    let mut cam_shift = base.camera.clone();
    cam_shift.eye += s_axis * (3.0 * p0.projection.world_texel);
    cam_shift.target += s_axis * (3.0 * p0.projection.world_texel);
    let p_shift = shadow::build_near_cascade_projection(
        &base.sun, cascade, &cam_shift, 480, 270, bounds, far_proj, 1024,
    )
    .unwrap()
    .expect("near split shifted");
    let origin_uv1 = p_shift.projection.light_vp.project_point3(Vec3::ZERO);
    let delta_texels = ((origin_uv0.x - origin_uv1.x) * 0.5) * 1024.0;
    assert!(
        (delta_texels - 3.0).abs() < 1e-3,
        "shifting camera by 3 light-space texels must shift shadow UV by exact 3.0 texels (got {delta_texels})"
    );

    // 2. Smooth close-up camera translation across fractional texel steps keeps edge residuals
    //    consistently sharp with zero popping.
    let cfg = RenderConfig {
        width: 480,
        height: 270,
        shadow_size: 1024,
        backend: if cfg!(target_os = "macos") {
            BackendPref::Auto
        } else {
            BackendPref::Software
        },
    };
    let mut r = Renderer::new(cfg).expect("renderer");
    let mut max_peak = 0.0_f64;
    let mut first_texel = None::<u32>;
    for step in 0..6u32 {
        let mut f = workbench_probe_frame(Some(crate::DirectionalShadowCascadeConfig::new(0.8)));
        let dx = (step as f32) * 0.0023;
        let dz = (step as f32) * 0.0017;
        f.camera.eye += Vec3::new(dx, 0.0, dz);
        f.camera.target += Vec3::new(dx, 0.0, dz);
        let img = r.render(&f).unwrap();
        let (peak, rms, width, _, lit, dark) = measure_diagonal_shadow_edge(&img, 10..260, 470);
        assert!(
            lit > 100 && dark < lit / 4,
            "step {step} lost shadow contrast"
        );
        assert!(
            peak < 2.0 && rms < 1.0 && width < 12.0,
            "step {step} edge degraded during smooth camera pan (peak={peak:.2}, rms={rms:.2}, w={width:.2})"
        );
        max_peak = dmath::max_f64(max_peak, peak);
        let texel_bits = r.last_shadow_diagnostics()[0]
            .near_split
            .unwrap()
            .world_texel_m
            .to_bits();
        if let Some(prev) = first_texel {
            assert_eq!(
                texel_bits, prev,
                "Split 0 world_texel must stay constant during pan"
            );
        } else {
            first_texel = Some(texel_bits);
        }
    }
    assert!(max_peak < 2.0);

    // 3. Split 0 -> Split 1 transition continuity: a long wall shadow crossing the split boundary
    //    at ~1.5 m view depth must stay continuously shadowed with zero bright gap or black seam.
    let mut blend_f = Frame {
        camera: Camera {
            eye: Vec3::new(0.0, 0.8, 0.0),
            target: Vec3::new(0.0, 0.3, -3.0),
            up: Vec3::Y,
            fov_y_deg: 50.0,
            near: 0.05,
            far: 20.0,
        },
        ..Default::default()
    };
    blend_f.sun.direction = Vec3::new(1.0, -1.0, 0.0).normalize();
    blend_f.sun.color = [1.0, 1.0, 1.0];
    blend_f.sun.intensity = 2.0;
    blend_f.sun.casts_shadow = true;
    blend_f.sun.shadow_bounds = Some(Aabb {
        min: Vec3::new(-6.0, -1.0, -6.0),
        max: Vec3::new(6.0, 4.0, 6.0),
    });
    blend_f.sun.shadow_bias = Some(crate::DirectionalShadowBias::texel_default());
    blend_f.sun.shadow_cascade =
        Some(crate::DirectionalShadowCascadeConfig::new(1.8).with_blend_fraction(0.25));
    blend_f.environment.ambient_intensity = 0.0;
    blend_f.environment.fog_density = 0.0;
    let mat = Material::matte(0.65, 0.65, 0.65, 0.9);
    let mut ground = Instance::new(1, "ground", Primitive::plane(6.0, 6.0), Vec3::ZERO, mat);
    ground.cast_shadow = false;
    blend_f.instances.push(ground);
    // Long bar along -Z at x=-0.8, y=0.8 casts a continuous shadow ribbon centered at x=0 (px=240)
    // straight through the 1.35..1.8 m blend band, leaving the +X side (px=440) open sunlit ground.
    blend_f.instances.push(Instance::new(
        2,
        "beam",
        Primitive::cube(0.35, 0.2, 3.0),
        Vec3::new(-0.8, 0.8, -2.5),
        mat,
    ));
    let blend_img = r.render(&blend_f).unwrap();
    let mut shadow_span_rows = 0usize;
    let mut bright_gaps = 0usize;
    for y in 140..255 {
        let shadow_px = blend_img.pixel(240, y).unwrap()[0];
        let lit_px = blend_img.pixel(440, y).unwrap()[0];
        assert!(
            lit_px > 100,
            "open ground at y={y} must remain cleanly lit across split boundary (lit={lit_px})"
        );
        shadow_span_rows += 1;
        if shadow_px > lit_px / 3 {
            bright_gaps += 1;
        }
    }
    assert!(shadow_span_rows >= 100);
    assert_eq!(
        bright_gaps, 0,
        "continuous shadow crossing Split 0 -> Split 1 blend band must have zero bright gaps"
    );
}

#[test]
fn csm_2split_coexists_with_hdr_sun_shafts_planar_reflection_fallback_and_legacy_parity() {
    let cfg = RenderConfig {
        width: 240,
        height: 160,
        shadow_size: 256,
        backend: if cfg!(target_os = "macos") {
            BackendPref::Auto
        } else {
            BackendPref::Software
        },
    };
    let mut r = Renderer::new(cfg).expect("renderer");

    // 1. Toggle None -> Some -> None on the SAME Renderer (tests atlas resize 256x256 <-> 512x256
    //    and HdrState::rebuild_sun_shadow_bg) and prove bit-exact legacy restoration!
    for hdr in [false, true] {
        if hdr && !r.hdr_supported() {
            continue;
        }
        let mut f = workbench_probe_frame(None);
        f.post_fx.hdr_pipeline = hdr;
        let before = r.render(&f).expect("legacy before");
        assert_eq!(r.last_shadow_diagnostics()[0].atlas_size, [256, 256]);

        f.sun.shadow_cascade = Some(crate::DirectionalShadowCascadeConfig::new(0.8));
        let during = r.render(&f).expect("csm during");
        assert_eq!(r.last_shadow_diagnostics()[0].atlas_size, [512, 256]);
        assert!(!before.diff(&during).unwrap().exact_match);

        f.sun.shadow_cascade = None;
        let after = r.render(&f).expect("legacy after");
        assert_eq!(r.last_shadow_diagnostics()[0].atlas_size, [256, 256]);
        assert!(
            before.diff(&after).unwrap().exact_match,
            "hdr={hdr}: toggling CSM off must restore bit-exact single-map render"
        );
    }

    // 2. HDR sun shafts + planar reflection coexistence under 2-split CSM.
    if r.hdr_supported() {
        let mut fx = Frame {
            camera: Camera {
                eye: Vec3::new(0.0, 1.4, 3.2),
                target: Vec3::new(0.0, 0.3, -1.0),
                up: Vec3::Y,
                fov_y_deg: 50.0,
                near: 0.05,
                far: 30.0,
            },
            ..Default::default()
        };
        fx.sun.direction = Vec3::new(0.6, -0.5, -0.6).normalize();
        fx.sun.color = [1.0, 0.95, 0.85];
        fx.sun.intensity = 3.0;
        fx.sun.casts_shadow = true;
        fx.sun.shadow_bounds = Some(Aabb {
            min: Vec3::new(-6.0, -1.0, -6.0),
            max: Vec3::new(6.0, 5.0, 6.0),
        });
        fx.sun.shadow_cascade = Some(crate::DirectionalShadowCascadeConfig::new(2.0));
        fx.post_fx.hdr_pipeline = true;
        fx.post_fx.sun_shafts.enabled = true;
        fx.post_fx.sun_shafts.intensity = 1.6;
        fx.post_fx.sun_shafts.density = 0.25;
        fx.post_fx.sun_shafts.steps = 16;
        fx.planar_reflection = Some(crate::PlanarReflectionConfig::new(0.0));
        fx.environment.ambient_intensity = 0.15;
        fx.environment.fog_density = 0.0;

        let mut mirror_floor = Material::matte(0.25, 0.28, 0.32, 0.15);
        mirror_floor.reflection_strength = 0.85;
        let mut floor_inst = Instance::new(
            1,
            "mirror_floor",
            Primitive::plane(5.0, 5.0),
            Vec3::ZERO,
            mirror_floor,
        );
        floor_inst.cast_shadow = false;
        fx.instances.push(floor_inst);
        fx.instances.push(Instance::new(
            2,
            "tall_pillar",
            Primitive::cube(0.45, 1.2, 0.45),
            Vec3::new(-0.8, 1.2, -1.2),
            Material::matte(0.85, 0.25, 0.2, 0.5),
        ));

        let img_csm = r
            .render(&fx)
            .expect("HDR sun shafts + planar reflection + CSM");
        assert_eq!(r.last_shadow_diagnostics()[0].active_cascades, 2);
        assert_eq!(r.last_render_stats().unwrap().reflection_passes, 1);

        // Verify sun shafts actively sample Split 1 under 2-split CSM AND survive shrinking back
        // from 2-split (512x256) to single-map (256x256) via HdrState::rebuild_sun_shadow_bg.
        let mut fx_no_shafts = fx.clone();
        fx_no_shafts.post_fx.sun_shafts.enabled = false;
        let img_no_shafts = r.render(&fx_no_shafts).unwrap();
        assert!(
            img_csm.diff(&img_no_shafts).unwrap().diff_pixels > 200,
            "HDR sun shafts must actively sample Split 1 under 2-split CSM"
        );

        let mut fx_single_shafts = fx.clone();
        fx_single_shafts.sun.shadow_cascade = None;
        let img_single_after_shrink = r
            .render(&fx_single_shafts)
            .expect("HDR sun shafts after shrinking 512x256 -> 256x256");
        assert_eq!(r.last_shadow_diagnostics()[0].atlas_size, [256, 256]);
        let mut fx_single_no_shafts = fx_single_shafts.clone();
        fx_single_no_shafts.post_fx.sun_shafts.enabled = false;
        let img_single_no_shafts = r.render(&fx_single_no_shafts).unwrap();
        assert!(
            img_single_after_shrink
                .diff(&img_single_no_shafts)
                .unwrap()
                .diff_pixels
                > 200,
            "HDR sun shafts must remain active after shrinking shadow atlas back to single-map"
        );

        // Verify Pass 0r planar reflection samples Split 1 cleanly on a reflected wall outside the
        // main camera's near frustum (removing `uniforms.cascade_params = [0.0; 4]` fails this!).
        let mut refl_probe = Frame {
            camera: Camera {
                eye: Vec3::new(0.0, 0.85, 2.2),
                target: Vec3::new(0.0, -0.35, -1.8),
                up: Vec3::Y,
                fov_y_deg: 48.0,
                near: 0.05,
                far: 30.0,
            },
            ..Default::default()
        };
        refl_probe.sun.direction = Vec3::new(0.0, -0.55, -0.835).normalize();
        refl_probe.sun.color = [1.0, 1.0, 1.0];
        refl_probe.sun.intensity = 2.6;
        refl_probe.sun.casts_shadow = true;
        refl_probe.sun.shadow_bounds = Some(Aabb {
            min: Vec3::new(-6.0, -1.0, -6.0),
            max: Vec3::new(6.0, 5.0, 6.0),
        });
        refl_probe.sun.shadow_cascade = Some(crate::DirectionalShadowCascadeConfig::new(1.2));
        refl_probe.post_fx.hdr_pipeline = true;
        refl_probe.planar_reflection = Some(crate::PlanarReflectionConfig::new(0.0));
        refl_probe.environment.ambient_intensity = 0.0;
        refl_probe.environment.fog_density = 0.0;

        let mut pure_mirror = Material::matte(0.0, 0.0, 0.0, 0.04);
        pure_mirror.reflection_strength = 1.0;
        let mut refl_floor = Instance::new(
            1,
            "mirror",
            Primitive::plane(4.0, 4.0),
            Vec3::ZERO,
            pure_mirror,
        );
        refl_floor.cast_shadow = false;
        refl_probe.instances.push(refl_floor);
        // Bright upright wall at z = -2.8 (beyond near split 1.2 m) reflected in the floor.
        let mut wall = Instance::new(
            2,
            "bright_wall",
            Primitive::cube(2.2, 1.4, 0.08),
            Vec3::new(0.0, 1.4, -2.8),
            Material::matte(0.85, 0.85, 0.85, 0.9),
        );
        wall.cast_shadow = false;
        refl_probe.instances.push(wall);
        // Blocker at z = -1.6 casts a wide dark shadow onto the reflected wall.
        refl_probe.instances.push(Instance::new(
            3,
            "blocker",
            Primitive::cube(0.55, 0.55, 0.12),
            Vec3::new(0.0, 1.6, -1.6),
            Material::matte(0.3, 0.3, 0.3, 0.9),
        ));

        let refl_csm_shadowed = r.render(&refl_probe).expect("refl CSM shadowed");
        let mut refl_no_blocker = refl_probe.clone();
        refl_no_blocker.instances.pop();
        let refl_csm_unshadowed = r.render(&refl_no_blocker).expect("refl CSM unshadowed");
        let mut refl_single_shadowed_f = refl_probe.clone();
        refl_single_shadowed_f.sun.shadow_cascade = None;
        let refl_single_shadowed = r
            .render(&refl_single_shadowed_f)
            .expect("refl single shadowed");

        let mut max_refl_shadow_drop = 0u8;
        let mut max_refl_vs_single_diff = 0u8;
        for y in 95..145 {
            for x in 85..155 {
                let u = refl_csm_unshadowed.pixel(x, y).unwrap()[0];
                let s = refl_csm_shadowed.pixel(x, y).unwrap()[0];
                let r_single = refl_single_shadowed.pixel(x, y).unwrap()[0];
                max_refl_shadow_drop = max_refl_shadow_drop.max(u.saturating_sub(s));
                max_refl_vs_single_diff = max_refl_vs_single_diff.max(s.abs_diff(r_single));
            }
        }
        assert!(
            max_refl_shadow_drop > 50,
            "planar reflection of wall beyond Split 0 must stay shadowed via Split 1 (drop={max_refl_shadow_drop})"
        );
        assert!(
            max_refl_vs_single_diff <= 2,
            "planar reflection under 2-split CSM must match single-map Split 1 reflection (max_diff={max_refl_vs_single_diff})"
        );
    }

    // 3. Graceful fallback when camera.near >= near_split_distance_m downgrades cleanly to
    //    full-resolution single-map atlas (no wasted 2x atlas or resolution halving).
    let mut near_ge_split =
        workbench_probe_frame(Some(crate::DirectionalShadowCascadeConfig::new(0.1)));
    near_ge_split.camera.near = 0.12;
    let fallback_img = r.render(&near_ge_split).expect("near >= split fallback");
    let fb_diag = r.last_shadow_diagnostics();
    assert_eq!(fb_diag[0].active_cascades, 1);
    assert_eq!(fb_diag[0].atlas_size, [256, 256]);
    assert_eq!(fb_diag[0].near_split, None);
    assert!(fb_diag[0].far_split.is_some());
    assert_eq!(r.last_render_stats().unwrap().shadow_passes, 1);

    // 4. casts_shadow == false with shadow_cascade == Some does NOT allocate 2x atlas.
    let mut no_cast = near_ge_split.clone();
    no_cast.sun.casts_shadow = false;
    let no_cast_img = r.render(&no_cast).expect("casts_shadow=false");
    let nc_diag = r.last_shadow_diagnostics().to_vec();
    assert_eq!(nc_diag[0].active_cascades, 0);
    assert_eq!(nc_diag[0].atlas_size, [256, 256]);
    assert_eq!(nc_diag[0].near_split, None);
    assert_eq!(nc_diag[0].far_split, None);

    // Split 1 fallback must still actively darken shadowed pixels compared to unshadowed control.
    assert!(fallback_img.pixel(235, 80).unwrap()[0] > 100);
    let mut max_fb_drop = 0u8;
    for x in 0..80 {
        let drop = no_cast_img.pixel(x, 80).unwrap()[0]
            .saturating_sub(fallback_img.pixel(x, 80).unwrap()[0]);
        max_fb_drop = max_fb_drop.max(drop);
    }
    assert!(
        max_fb_drop > 60,
        "Split 1 fallback must still cast a strong shadow (max_drop={max_fb_drop})"
    );

    // 5. Rejected frame preserves previous `last_shadow_diagnostics()` unchanged.
    let mut invalid = no_cast.clone();
    invalid.camera.fov_y_deg = 0.0;
    assert!(r.render(&invalid).is_err());
    assert_eq!(r.last_shadow_diagnostics(), nc_diag.as_slice());
}

#[test]
fn csm_2split_edge_cases_pullback_cap_fixed_bias_blend_bounds_and_mixed_multiview() {
    let cfg = RenderConfig {
        width: 240,
        height: 160,
        shadow_size: 256,
        backend: if cfg!(target_os = "macos") {
            BackendPref::Auto
        } else {
            BackendPref::Software
        },
    };
    let mut r = Renderer::new(cfg).expect("renderer");

    // 1. Extreme shadow_bounds = ±1e6 m: Split 0 sunward pull-back must stay capped by Split 1's
    //    bounded depth range so Depth32Float precision & depth_bias never collapse to zero ULP.
    let mut huge_bounds =
        workbench_probe_frame(Some(crate::DirectionalShadowCascadeConfig::new(0.8)));
    huge_bounds.sun.shadow_bounds = Some(Aabb {
        min: Vec3::splat(-1.0e6),
        max: Vec3::splat(1.0e6),
    });
    huge_bounds.sun.shadow_bias = Some(crate::DirectionalShadowBias::texel_default());
    let huge_img = r.render(&huge_bounds).expect("huge shadow_bounds CSM");
    let huge_diag = r.last_shadow_diagnostics()[0];
    assert_eq!(huge_diag.active_cascades, 2);
    let near = huge_diag.near_split.expect("near split");
    let far = huge_diag.far_split.expect("far split");
    assert!(
        near.depth_range_m <= far.depth_range_m * 1.15,
        "Split 0 depth_range ({}) must stay bounded by Split 1 ({})",
        near.depth_range_m,
        far.depth_range_m
    );
    assert!(
        near.depth_bias > 1.0e-6,
        "Split 0 depth_bias ({}) must stay well above f32 ULP",
        near.depth_bias
    );
    assert!(huge_img.pixel(230, 80).unwrap()[0] > 100);
    assert!(huge_img.pixel(15, 80).unwrap()[0] < 40);

    // 2. radius >= far_proj.radius fallback (small 1 m scene + large near_split_distance_m = 5 m)
    //    cleanly downgrades to single-map [256, 256] without wasting a 2x atlas.
    let mut small_scene =
        workbench_probe_frame(Some(crate::DirectionalShadowCascadeConfig::new(5.0)));
    small_scene.sun.shadow_bounds = Some(Aabb {
        min: Vec3::splat(-0.5),
        max: Vec3::splat(0.5),
    });
    small_scene.sun.shadow_bias = Some(crate::DirectionalShadowBias::texel_default());
    r.render(&small_scene).expect("radius>=far fallback");
    let sm_diag = r.last_shadow_diagnostics()[0];
    assert_eq!(sm_diag.active_cascades, 1);
    assert_eq!(sm_diag.atlas_size, [256, 256]);
    assert_eq!(sm_diag.near_split, None);

    // 3. camera.far < near_split_distance_m clamps effective near_split_end_m to camera.far,
    //    and blend_fraction = 0.0 / 0.5 + Fixed bias propagate exact expected diagnostics.
    let mut clamped_far = workbench_probe_frame(Some(
        crate::DirectionalShadowCascadeConfig::new(5.0).with_blend_fraction(0.0),
    ));
    clamped_far.camera.far = 0.9;
    clamped_far.sun.shadow_bias = Some(crate::DirectionalShadowBias::fixed(0.002, 0.0007));
    r.render(&clamped_far).expect("camera.far < near_split");
    let cf_diag = r.last_shadow_diagnostics()[0];
    assert_eq!(cf_diag.active_cascades, 2);
    assert!((cf_diag.near_split_end_m.unwrap() - 0.9).abs() < 1e-6);
    assert!((cf_diag.blend_start_m.unwrap() - 0.9).abs() < 1e-6);
    let cf_near = cf_diag.near_split.unwrap();
    assert!((cf_near.normal_bias_m - 0.002).abs() < 1e-6);
    assert!((cf_near.depth_bias - 0.0007).abs() < 1e-6);

    let mut half_blend = clamped_far.clone();
    half_blend.sun.shadow_cascade =
        Some(crate::DirectionalShadowCascadeConfig::new(5.0).with_blend_fraction(0.5));
    r.render(&half_blend).expect("blend_fraction=0.5");
    let hb_diag = r.last_shadow_diagnostics()[0];
    let expected_blend_start = 0.9 - (0.9 - half_blend.camera.near) * 0.5;
    assert!((hb_diag.blend_start_m.unwrap() - expected_blend_start).abs() < 1e-5);

    // 4. Mixed MultiviewCapture: View 0 active Split 0 (near=0.015 < 0.8), View 1 fallback
    //    (near=1.0 >= 0.8) reuses Split 1 populated on View 0 with 0 redundant shadow passes!
    let mixed_frame = workbench_probe_frame(Some(crate::DirectionalShadowCascadeConfig::new(0.8)));
    let mut fallback_cam = mixed_frame.camera.clone();
    fallback_cam.eye = Vec3::new(0.0, 1.5, 0.0);
    fallback_cam.near = 1.0;
    let mut mv = MultiviewCapture::new(MultiviewConfig {
        selection: InstanceSelection::IdRange(1..=2),
        isolate: false,
        views: vec![
            ViewSpec {
                name: "closeup".into(),
                camera: ViewCamera::Absolute(mixed_frame.camera.clone()),
            },
            ViewSpec {
                name: "fallback".into(),
                camera: ViewCamera::Absolute(fallback_cam),
            },
        ],
        width: cfg.width,
        height: cfg.height,
        max_ticks: 1,
        cols: 2,
        pad: 0,
    })
    .unwrap();
    mv.capture_frame(&mut r, &mixed_frame)
        .expect("mixed multiview CSM");
    let _out = mv.finish().unwrap();
    let mv_diag = r.last_shadow_diagnostics();
    assert_eq!(mv_diag.len(), 2);
    assert_eq!(mv_diag[0].active_cascades, 2);
    assert_eq!(mv_diag[0].atlas_size, [512, 256]);
    assert_eq!(mv_diag[1].active_cascades, 1);
    assert_eq!(mv_diag[1].near_split, None);
    let mv_stats = r.last_render_stats().unwrap();
    assert_eq!(
        mv_stats.shadow_passes, 2,
        "secondary fallback view must reuse View 0's Split 1 with zero redundant shadow passes"
    );
    assert_eq!(mv_stats.per_view[1].shadow_draws, 0);
}
