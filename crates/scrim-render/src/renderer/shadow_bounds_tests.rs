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
