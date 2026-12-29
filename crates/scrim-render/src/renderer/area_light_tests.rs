use super::*;
use crate::ir::{
    AreaLight, Camera, DirectionalLight, Environment, Frame, Instance, MAX_AREA_LIGHTS, Material,
    PlanarReflectionConfig, PostFxConfig, Primitive, SkinInfluenceData, SkinPaletteData,
    TextureData,
};
use crate::multiview::{
    InstanceSelection, MultiviewCapture, MultiviewConfig, ViewCamera, ViewSpec,
};
use scrim_core::glam::{Mat4, Quat, Vec3};
use scrim_math::spatial::{quat_from_rotation_x, quat_from_rotation_y};
use std::f32::consts::{FRAC_PI_2, PI};

fn dark_area_scene(instances: Vec<Instance>, area_lights: Vec<AreaLight>) -> Frame {
    Frame {
        camera: Camera {
            eye: Vec3::new(0.0, 2.2, 4.5),
            target: Vec3::new(0.0, 0.0, -0.5),
            up: Vec3::Y,
            fov_y_deg: 45.0,
            near: 0.1,
            far: 60.0,
        },
        environment: Environment {
            sky_top: [0.0, 0.0, 0.0],
            sky_horizon: [0.0, 0.0, 0.0],
            ground_color: [0.0, 0.0, 0.0],
            ambient_intensity: 0.0,
            fog_color: [0.0; 3],
            fog_density: 0.0,
            transparent_background: false,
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
        instances,
        area_lights,
        ..Frame::default()
    }
}

fn pixel(img: &RenderedImage, x: u32, y: u32) -> [u8; 4] {
    let i = ((y * img.width() + x) * 4) as usize;
    [
        img.rgba()[i],
        img.rgba()[i + 1],
        img.rgba()[i + 2],
        img.rgba()[i + 3],
    ]
}

fn max_channel_diff(a: &RenderedImage, b: &RenderedImage) -> u8 {
    a.rgba()
        .iter()
        .zip(b.rgba().iter())
        .map(|(&x, &y)| x.abs_diff(y))
        .max()
        .unwrap_or(0)
}

fn mean_luma_rect(img: &RenderedImage, x0: u32, y0: u32, x1: u32, y1: u32) -> f64 {
    let mut sum = 0.0;
    let mut n = 0usize;
    for y in y0..y1 {
        for x in x0..x1 {
            let p = pixel(img, x, y);
            sum += 0.2126 * f64::from(p[0]) + 0.7152 * f64::from(p[1]) + 0.0722 * f64::from(p[2]);
            n += 1;
        }
    }
    sum / (n.max(1) as f64)
}

#[test]
fn area_light_ir_validation_serde_bounded_deser_and_gated_hash() {
    let base = Frame::default();
    let base_hash = base.ir_hash().unwrap();

    // Empty area_lights must be omitted on serialization for wire backward compatibility.
    let base_json = serde_json::to_value(&base).unwrap();
    assert!(
        !base_json.as_object().unwrap().contains_key("area_lights"),
        "empty area_lights must be omitted from Frame JSON"
    );

    let light = AreaLight::new(Vec3::new(0.0, 2.0, -1.0), [1.5, 0.5], [1.0, 0.9, 0.8], 4.0)
        .with_rotation(quat_from_rotation_x(FRAC_PI_2));
    let mut with_light = base.clone();
    with_light.area_lights.push(light);
    let h1 = with_light.ir_hash().unwrap();
    assert_ne!(h1, base_hash, "non-empty area_lights must perturb ir_hash");

    // JSON round-trip and inspect JSON coverage.
    let json = serde_json::to_value(&with_light).unwrap();
    assert!(
        !json["area_lights"][0]
            .as_object()
            .unwrap()
            .contains_key("two_sided"),
        "default two_sided=false must be omitted"
    );
    let decoded: Frame = serde_json::from_value(json).unwrap();
    assert_eq!(decoded, with_light);
    assert_eq!(decoded.ir_hash().unwrap(), h1);

    let inspect = with_light.to_inspect_json(64, 48).unwrap();
    assert_eq!(inspect["area_light_count"], 1);
    assert_eq!(inspect["area_lights"].as_array().unwrap().len(), 1);

    // Every AreaLight field must perturb ir_hash distinctly.
    let mut seen = std::collections::BTreeSet::new();
    seen.insert(base_hash);
    seen.insert(h1);
    type AreaLightMutator = fn(&mut AreaLight);
    let mutations: [(&str, AreaLightMutator); 6] = [
        ("position", |a| a.position.x = 0.5),
        ("rotation", |a| a.rotation = Quat::IDENTITY),
        ("half_extents", |a| a.half_extents = [2.0, 0.5]),
        ("color", |a| a.color = [0.2, 0.8, 1.0]),
        ("intensity", |a| a.intensity = 6.0),
        ("two_sided", |a| a.two_sided = true),
    ];
    for (name, f) in mutations {
        let mut mutated = with_light.clone();
        f(&mut mutated.area_lights[0]);
        let hm = mutated.ir_hash().unwrap();
        assert!(seen.insert(hm), "area_light.{name} hash collided");
    }

    // Signed negative zero canonicalizes identically to +0.0.
    let mut pos_z = base.clone();
    pos_z.area_lights.push(AreaLight {
        position: Vec3::ZERO,
        rotation: Quat::IDENTITY,
        half_extents: [1.0, 1.0],
        color: [0.0, 0.0, 0.0],
        intensity: 0.0,
        two_sided: false,
    });
    let mut neg_z = base.clone();
    neg_z.area_lights.push(AreaLight {
        position: Vec3::new(-0.0, -0.0, -0.0),
        rotation: Quat::from_xyzw(-0.0, -0.0, -0.0, 1.0),
        half_extents: [1.0, 1.0],
        color: [-0.0, -0.0, -0.0],
        intensity: -0.0,
        two_sided: false,
    });
    assert_eq!(pos_z.ir_hash().unwrap(), neg_z.ir_hash().unwrap());

    // Bounded serde deserializer must reject > MAX_AREA_LIGHTS directly during JSON parsing.
    let too_many = vec![AreaLight::default(); MAX_AREA_LIGHTS + 1];
    let mut bad_json = serde_json::to_value(&base).unwrap();
    bad_json["area_lights"] = serde_json::json!(too_many);
    let deser_err = serde_json::from_value::<Frame>(bad_json)
        .expect_err("bounded_area_lights must reject > MAX_AREA_LIGHTS during deserialization");
    assert!(
        deser_err.to_string().contains("MAX_AREA_LIGHTS"),
        "expected MAX_AREA_LIGHTS cap error, got: {deser_err}"
    );

    // Must abort at the 9th element without trying to parse an invalid trailing element.
    let mut raw_obj = serde_json::to_value(&base).unwrap();
    let mut nine_with_bad_tail: Vec<serde_json::Value> = (0..MAX_AREA_LIGHTS)
        .map(|_| serde_json::to_value(AreaLight::default()).unwrap())
        .collect();
    nine_with_bad_tail.push(serde_json::json!("not_an_area_light"));
    raw_obj["area_lights"] = serde_json::Value::Array(nine_with_bad_tail);
    let raw_str = serde_json::to_string(&raw_obj).unwrap();
    let tail_err = serde_json::from_str::<Frame>(&raw_str)
        .expect_err("bounded_area_lights must reject 9th element before parsing it");
    assert!(
        tail_err.to_string().contains("MAX_AREA_LIGHTS"),
        "expected early MAX_AREA_LIGHTS rejection, got: {tail_err}"
    );

    // deny_unknown_fields on AreaLight.
    assert!(serde_json::from_str::<AreaLight>(r#"{"width": 2.0}"#).is_err());

    // Validation rejection matrix.
    let invalid_lights: [(&str, AreaLight); 18] = [
        (
            "pos_nan",
            AreaLight {
                position: Vec3::new(f32::NAN, 0.0, 0.0),
                ..Default::default()
            },
        ),
        (
            "pos_bound_exceeded",
            AreaLight {
                position: Vec3::new(1.01e18, 0.0, 0.0),
                ..Default::default()
            },
        ),
        (
            "pos_max",
            AreaLight {
                position: Vec3::new(f32::MAX, 0.0, 0.0),
                half_extents: [100.0, 100.0],
                ..Default::default()
            },
        ),
        (
            "rot_zero",
            AreaLight {
                rotation: Quat::from_xyzw(0.0, 0.0, 0.0, 0.0),
                ..Default::default()
            },
        ),
        (
            "rot_underflow",
            AreaLight {
                rotation: Quat::from_xyzw(1e-7, 0.0, 0.0, 0.0),
                ..Default::default()
            },
        ),
        (
            "rot_overflow",
            AreaLight {
                rotation: Quat::from_xyzw(f32::MAX, 0.0, 0.0, 0.0),
                ..Default::default()
            },
        ),
        (
            "rot_nan",
            AreaLight {
                rotation: Quat::from_xyzw(0.0, 0.0, 0.0, f32::NAN),
                ..Default::default()
            },
        ),
        (
            "hx_zero",
            AreaLight {
                half_extents: [0.0, 1.0],
                ..Default::default()
            },
        ),
        (
            "hy_neg",
            AreaLight {
                half_extents: [1.0, -1.0],
                ..Default::default()
            },
        ),
        (
            "hy_tiny",
            AreaLight {
                half_extents: [1.0, 1e-5],
                ..Default::default()
            },
        ),
        (
            "hx_huge",
            AreaLight {
                half_extents: [10_001.0, 1.0],
                ..Default::default()
            },
        ),
        (
            "hy_nan",
            AreaLight {
                half_extents: [1.0, f32::NAN],
                ..Default::default()
            },
        ),
        (
            "color_neg",
            AreaLight {
                color: [-0.1, 1.0, 1.0],
                ..Default::default()
            },
        ),
        (
            "color_nan",
            AreaLight {
                color: [f32::NAN, 1.0, 1.0],
                ..Default::default()
            },
        ),
        (
            "color_inf",
            AreaLight {
                color: [1.0, f32::INFINITY, 1.0],
                ..Default::default()
            },
        ),
        (
            "intensity_neg",
            AreaLight {
                intensity: -1.0,
                ..Default::default()
            },
        ),
        (
            "intensity_nan",
            AreaLight {
                intensity: f32::NAN,
                ..Default::default()
            },
        ),
        (
            "intensity_inf",
            AreaLight {
                intensity: f32::INFINITY,
                ..Default::default()
            },
        ),
    ];
    for (name, bad) in invalid_lights {
        let mut f = base.clone();
        f.area_lights.push(bad);
        let err = f.validate().expect_err(&format!("{name} must be rejected"));
        assert_eq!(err.code, "E-RENDER", "{name}");
    }

    let mut over_cap = base.clone();
    over_cap.area_lights = vec![AreaLight::default(); MAX_AREA_LIGHTS + 1];
    assert_eq!(over_cap.validate().unwrap_err().code, "E-RENDER");
}

#[test]
fn ltc_softbox_highlight_shape_roughness_scaling_and_determinism() {
    let mut r = Renderer::new(RenderConfig {
        width: 96,
        height: 72,
        shadow_size: 256,
        ..Default::default()
    })
    .expect("headless Lavapipe renderer");

    // Wide horizontal softbox (8:1 aspect ratio) mounted above and behind origin, facing down (-Y).
    let softbox = AreaLight::new(
        Vec3::new(0.0, 1.8, -1.8),
        [2.2, 0.28],
        [1.0, 0.96, 0.90],
        8.0,
    )
    .with_rotation(quat_from_rotation_x(FRAC_PI_2));

    let make_floor_frame = |roughness: f32, metallic: f32, lights: Vec<AreaLight>| {
        let mut mat = Material::matte(0.85, 0.85, 0.85, roughness);
        mat.metallic = metallic;
        dark_area_scene(
            vec![Instance::new(
                1,
                "floor",
                Primitive::plane(14.0, 14.0),
                Vec3::ZERO,
                mat,
            )],
            lights,
        )
    };

    // Baseline without area lights: exact black floor.
    let empty_frame = make_floor_frame(0.14, 0.9, vec![]);
    let empty_a = r.render(&empty_frame).unwrap();
    assert_eq!(r.frame_rendering_telemetry(&empty_frame).area_lights, 0);

    // Glossy metal floor with wide horizontal softbox: bright horizontally elongated reflection!
    let glossy_frame = make_floor_frame(0.14, 0.9, vec![softbox]);
    assert_eq!(r.frame_rendering_telemetry(&glossy_frame).area_lights, 1);
    let glossy_a = r.render(&glossy_frame).unwrap();
    let glossy_b = r.render(&glossy_frame).unwrap();
    assert_eq!(
        max_channel_diff(&glossy_a, &glossy_b),
        0,
        "LTC area-light renders must be bit-exact deterministic"
    );

    // Measure bright specular highlight bounding box (pixels with luma > 100):
    // wide horizontal softbox (hx=2.2, hy=0.28) must produce a clearly horizontal highlight (dx > dy).
    let (mut min_x, mut max_x, mut min_y, mut max_y) = (96u32, 0u32, 72u32, 0u32);
    let mut peak_glossy = 0u8;
    for y in 0..72u32 {
        for x in 0..96u32 {
            let p = pixel(&glossy_a, x, y);
            assert_eq!(p[3], 255);
            peak_glossy = peak_glossy.max(p[0]);
            if p[0] > 100 {
                min_x = min_x.min(x);
                max_x = max_x.max(x);
                min_y = min_y.min(y);
                max_y = max_y.max(y);
            }
        }
    }
    assert!(
        peak_glossy >= 180 && max_x > min_x && max_y >= min_y,
        "glossy softbox must produce a bright specular highlight, peak={peak_glossy}"
    );
    let span_x = max_x - min_x;
    let span_y = max_y - min_y;
    assert!(
        span_x > span_y + 10,
        "8:1 horizontal softbox highlight must be wider than tall: span_x={span_x} span_y={span_y}"
    );

    // Roughness scaling: raising roughness from 0.14 to 0.75 lowers specular peak and spreads broader energy.
    let rough_frame = make_floor_frame(0.75, 0.9, vec![softbox]);
    let rough_img = r.render(&rough_frame).unwrap();
    let peak_rough = rough_img
        .rgba()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|p| p[0])
        .max()
        .unwrap_or(0);
    assert!(
        peak_glossy > peak_rough + 25 && peak_rough >= 20,
        "higher roughness must soften specular peak while keeping broad LTC lobe: glossy={peak_glossy} rough={peak_rough}"
    );

    // Returning to empty area_lights must cleanly zero the UBO and match baseline bit-identically.
    let empty_after = r.render(&empty_frame).unwrap();
    assert_eq!(
        max_channel_diff(&empty_a, &empty_after),
        0,
        "clearing area_lights must cleanly zero GPU state and match baseline"
    );
}

#[test]
fn ltc_horizon_clipping_single_vs_two_sided_and_below_floor_rejection() {
    let mut r = Renderer::new(RenderConfig {
        width: 64,
        height: 48,
        shadow_size: 256,
        ..Default::default()
    })
    .expect("headless Lavapipe renderer");

    let floor = vec![Instance::new(
        1,
        "floor",
        Primitive::plane(14.0, 14.0),
        Vec3::ZERO,
        Material::matte(0.8, 0.8, 0.8, 0.35),
    )];

    // 1. Vertical window light intersecting the floor plane (bottom at y = -1.3, top at y = +1.7),
    //    facing +Z toward the camera/floor.
    let window = AreaLight::new(
        Vec3::new(0.0, 0.2, -2.2),
        [1.6, 1.5],
        [1.0, 0.95, 0.85],
        5.0,
    );
    let clip_frame = dark_area_scene(floor.clone(), vec![window]);
    let clip_img = r.render(&clip_frame).unwrap();
    assert!(
        clip_img
            .rgba()
            .as_chunks::<4>()
            .0
            .iter()
            .all(|p| p[3] == 255)
    );
    let floor_luma = mean_luma_rect(&clip_img, 16, 26, 48, 44);
    assert!(
        floor_luma > 35.0,
        "horizon-clipped window intersecting floor must smoothly illuminate floor: luma={floor_luma:.2}"
    );

    // 2. Area light completely beneath the floor (top edge at y = -1.0 < 0.0) must emit exact 0.
    let buried = AreaLight::new(
        Vec3::new(0.0, -2.0, -1.0),
        [2.0, 1.0],
        [1.0, 1.0, 1.0],
        20.0,
    )
    .with_two_sided(true);
    let buried_img = r
        .render(&dark_area_scene(floor.clone(), vec![buried]))
        .unwrap();
    let buried_max = buried_img
        .rgba()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|p| p[0].max(p[1]).max(p[2]))
        .max()
        .unwrap_or(0);
    assert_eq!(
        buried_max, 0,
        "area light fully below floor plane must never leak light through surface"
    );

    // 3. Single-sided vs two-sided: light above floor facing UP (+Y, away from floor).
    let upward_one = AreaLight::new(Vec3::new(0.0, 1.6, -1.0), [1.5, 1.0], [0.9, 0.95, 1.0], 6.0)
        .with_rotation(quat_from_rotation_x(-FRAC_PI_2))
        .with_two_sided(false);
    let upward_two = upward_one.with_two_sided(true);
    let one_img = r
        .render(&dark_area_scene(floor.clone(), vec![upward_one]))
        .unwrap();
    let two_img = r.render(&dark_area_scene(floor, vec![upward_two])).unwrap();
    let one_max = one_img
        .rgba()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|p| p[0].max(p[1]).max(p[2]))
        .max()
        .unwrap_or(0);
    let two_luma = mean_luma_rect(&two_img, 16, 26, 48, 44);
    assert_eq!(
        one_max, 0,
        "back-facing single-sided area light must emit exact 0"
    );
    assert!(
        two_luma > 35.0,
        "two-sided area light must illuminate from its rear face: luma={two_luma:.2}"
    );
}

#[test]
fn ltc_works_across_normal_incidence_hdr_and_multiview() {
    let mut r = Renderer::new(RenderConfig {
        width: 64,
        height: 48,
        shadow_size: 256,
        ..Default::default()
    })
    .expect("headless Lavapipe renderer");

    // Camera looking straight down at horizontal floor (V == N -> exercises Duff orthonormal basis).
    let light = AreaLight::new(Vec3::new(0.0, 2.5, 0.0), [1.2, 1.2], [0.4, 0.8, 1.0], 6.0)
        .with_rotation(quat_from_rotation_x(FRAC_PI_2));
    let mut frame = dark_area_scene(
        vec![Instance::new(
            1,
            "floor",
            Primitive::plane(10.0, 10.0),
            Vec3::ZERO,
            Material::matte(0.7, 0.7, 0.7, 0.25),
        )],
        vec![light],
    );
    frame.camera = Camera {
        eye: Vec3::new(0.0, 5.0, 0.0),
        target: Vec3::ZERO,
        up: Vec3::NEG_Z,
        fov_y_deg: 45.0,
        near: 0.1,
        far: 40.0,
    };
    frame.post_fx = PostFxConfig {
        hdr_pipeline: true,
        ..PostFxConfig::default()
    };

    let standalone = r.render(&frame).unwrap();
    let center = pixel(&standalone, 32, 24);
    assert!(
        center[2] > 100 && center[2] > center[0] + 20 && center[3] == 255,
        "normal-incidence Duff tangent basis + HDR LTC must stay bright and finite: center={center:?}"
    );

    // Multiview parity check.
    let mut mv = MultiviewCapture::new(MultiviewConfig {
        selection: InstanceSelection::Ids(vec![1]),
        isolate: false,
        views: vec![ViewSpec {
            name: "top".into(),
            camera: ViewCamera::Absolute(frame.camera.clone()),
        }],
        max_ticks: 1,
        width: 64,
        height: 48,
        cols: 1,
        pad: 0,
    })
    .unwrap();
    mv.capture_frame(&mut r, &frame).unwrap();
    let out = mv.finish().unwrap();
    assert_eq!(
        max_channel_diff(&standalone, &out.images[0]),
        0,
        "MultiviewCapture must match standalone LTC render bit-identically"
    );
}

#[test]
fn ltc_glossy_horizon_crossing_blocks_underground_leak_and_stays_continuous() {
    let mut r = Renderer::new(RenderConfig {
        width: 64,
        height: 48,
        shadow_size: 256,
        ..Default::default()
    })
    .expect("headless Lavapipe renderer");

    // Exact P0-1 counterexample: glossy metallic floor (roughness = 0.5, n.v ~ 0.45 -> m20 < 0).
    // A vertical window at z = -4.0 mostly underground (y = -1.0 .. +0.01) must clip against
    // l.z >= 0 BEFORE applying M^-1, preventing bright underground specular leaks and pops.
    let mut metal = Material::matte(0.9, 0.9, 0.9, 0.5);
    metal.metallic = 1.0;
    let floor = vec![Instance::new(
        1,
        "metal_floor",
        Primitive::plane(14.0, 14.0),
        Vec3::ZERO,
        metal,
    )];

    let make_window_frame = |y_min: f32, y_max: f32| {
        let mut f = dark_area_scene(
            floor.clone(),
            vec![AreaLight::new(
                Vec3::new(0.0, 0.5 * (y_min + y_max), -4.0),
                [3.0, 0.5 * (y_max - y_min)],
                [1.0, 0.95, 0.88],
                20.0,
            )],
        );
        f.camera = Camera {
            eye: Vec3::new(0.0, 1.6, 3.2),
            target: Vec3::ZERO,
            up: Vec3::Y,
            fov_y_deg: 45.0,
            near: 0.1,
            far: 60.0,
        };
        f
    };

    let below_img = r.render(&make_window_frame(-1.0, -0.01)).unwrap();
    let barely_above_img = r.render(&make_window_frame(-1.0, 0.01)).unwrap();
    let sliver_only_img = r.render(&make_window_frame(0.0, 0.01)).unwrap();
    let tall_above_img = r.render(&make_window_frame(0.0, 2.0)).unwrap();

    let max_rgb = |img: &RenderedImage| -> u8 {
        img.rgba()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|p| p[0].max(p[1]).max(p[2]))
            .max()
            .unwrap_or(0)
    };
    let below_peak = max_rgb(&below_img);
    let tall_peak = max_rgb(&tall_above_img);
    let underground_diff = max_channel_diff(&barely_above_img, &sliver_only_img);
    let center_barely = pixel(&barely_above_img, 32, 24);
    let center_peak = center_barely[0].max(center_barely[1]).max(center_barely[2]);

    assert_eq!(
        below_peak, 0,
        "window strictly below floor must emit exact 0 on glossy metal"
    );
    assert!(
        underground_diff <= 1,
        "extending window 1 m underground must not change glossy specular anywhere on the floor: max_diff={underground_diff}"
    );
    assert!(
        center_peak <= 12,
        "at 4 m distance (origin), 1 cm sliver must remain near-zero (continuous across horizon): center={center_barely:?}"
    );
    assert!(
        tall_peak >= 120,
        "above-floor window must reflect brightly on the same glossy floor: tall_peak={tall_peak}"
    );
}

#[test]
fn ltc_overflow_radiance_never_poisons_other_lights_with_nan() {
    let mut r = Renderer::new(RenderConfig {
        width: 64,
        height: 48,
        shadow_size: 256,
        ..Default::default()
    })
    .expect("headless Lavapipe renderer");

    // On a pure metallic floor (kd_albedo == 0), color * intensity overflowing to +Inf would
    // produce Inf * 0.0 = NaN and black out the entire pixel unless rad is sanitized first.
    let mut metal = Material::matte(0.85, 0.85, 0.85, 0.35);
    metal.metallic = 1.0;
    let floor = vec![Instance::new(
        1,
        "metal_floor",
        Primitive::plane(14.0, 14.0),
        Vec3::ZERO,
        metal,
    )];

    let overflow_light = AreaLight::new(
        Vec3::new(0.0, 2.0, -2.0),
        [1.0, 1.0],
        [2.0, 2.0, 2.0],
        f32::MAX,
    )
    .with_rotation(quat_from_rotation_x(FRAC_PI_2));
    let normal_light = AreaLight::new(Vec3::new(0.0, 1.8, -1.8), [1.6, 0.6], [0.2, 0.9, 0.3], 6.0)
        .with_rotation(quat_from_rotation_x(FRAC_PI_2));

    let mut frame = dark_area_scene(floor, vec![overflow_light, normal_light]);
    frame.sun = DirectionalLight {
        direction: Vec3::new(-0.3, -0.9, -0.3),
        color: [1.0, 0.95, 0.9],
        intensity: 1.5,
        casts_shadow: false,
        shadow_bounds: None,
        shadow_bias: None,
        shadow_cascade: None,
        light_filter: None,
    };
    let img = r.render(&frame).unwrap();

    // Every floor pixel in the central patch must remain finite and non-black (no NaN poisoning).
    let mut min_luma = 255u8;
    for y in 26..44u32 {
        for x in 14..50u32 {
            let p = pixel(&img, x, y);
            min_luma = min_luma.min(p[0].max(p[1]).max(p[2]));
        }
    }
    assert!(
        min_luma >= 40,
        "overflowing area-light radiance must never NaN-poison other lights or sun: min_luma={min_luma}"
    );
}

#[test]
fn ltc_hemisphere_normalization_and_off_axis_orientation() {
    let mut r = Renderer::new(RenderConfig {
        width: 64,
        height: 48,
        shadow_size: 256,
        ..Default::default()
    })
    .expect("headless Lavapipe renderer");

    // 1. Hemisphere normalization: giant overhead quad of unit radiance (color=[1,1,1], intensity=1)
    //    over a diffuse dielectric floor (albedo=0.25, roughness=1.0) must match ~0.25 linear
    //    (ACES -> sRGB byte ~164), pinning the 1/(2*pi) factor against pi or 1/pi errors.
    let giant_sky = AreaLight::new(Vec3::new(0.0, 1.0, 0.0), [80.0, 80.0], [1.0, 1.0, 1.0], 1.0)
        .with_rotation(quat_from_rotation_x(FRAC_PI_2));
    let mut hemi_frame = dark_area_scene(
        vec![Instance::new(
            1,
            "diffuse_floor",
            Primitive::plane(12.0, 12.0),
            Vec3::ZERO,
            Material::matte(0.25, 0.25, 0.25, 1.0),
        )],
        vec![giant_sky],
    );
    hemi_frame.camera = Camera {
        eye: Vec3::new(0.0, 3.0, 0.0),
        target: Vec3::ZERO,
        up: Vec3::NEG_Z,
        fov_y_deg: 45.0,
        near: 0.1,
        far: 40.0,
    };
    let hemi_img = r.render(&hemi_frame).unwrap();
    let center = pixel(&hemi_img, 32, 24);
    assert!(
        (145..=182).contains(&center[0]) && center[0].abs_diff(center[1]) <= 1,
        "unit-radiance hemisphere over albedo=0.25 floor must land near ACES(0.25)~164, got {center:?}"
    );

    // 2. Off-axis X orientation + forward (-T1) vs backward (+T1) specular reflection pinning m02 > 0.
    let mut glossy = Material::matte(0.85, 0.85, 0.85, 0.18);
    glossy.metallic = 1.0;
    let glossy_floor = vec![Instance::new(
        1,
        "glossy_floor",
        Primitive::plane(14.0, 14.0),
        Vec3::ZERO,
        glossy,
    )];

    let left_light = AreaLight::new(
        Vec3::new(-2.0, 1.4, -2.0),
        [0.5, 0.6],
        [1.0, 1.0, 1.0],
        10.0,
    );
    let right_light = AreaLight::new(Vec3::new(2.0, 1.4, -2.0), [0.5, 0.6], [1.0, 1.0, 1.0], 10.0);
    let left_img = r
        .render(&dark_area_scene(glossy_floor.clone(), vec![left_light]))
        .unwrap();
    let right_img = r
        .render(&dark_area_scene(glossy_floor.clone(), vec![right_light]))
        .unwrap();
    let left_on_left = mean_luma_rect(&left_img, 8, 22, 30, 44);
    let left_on_right = mean_luma_rect(&left_img, 34, 22, 56, 44);
    let right_on_right = mean_luma_rect(&right_img, 34, 22, 56, 44);
    let right_on_left = mean_luma_rect(&right_img, 8, 22, 30, 44);
    assert!(
        left_on_left > left_on_right + 12.0 && right_on_right > right_on_left + 12.0,
        "off-axis area lights must place glossy highlights on their own side: L=({left_on_left:.1},{left_on_right:.1}) R=({right_on_left:.1},{right_on_right:.1})"
    );

    // Grazing mirror direction (-T1, ahead at z=-3.0) vs opposite side (+T1, behind camera at z=+3.0)
    // directly verifies m02 >= 0 / m20 <= 0 alignment with T1 = +V_tan.
    let mirror_side = AreaLight::new(Vec3::new(0.0, 1.4, -3.0), [0.8, 0.6], [1.0, 1.0, 1.0], 10.0);
    let behind_side = AreaLight::new(Vec3::new(0.0, 1.4, 3.0), [0.8, 0.6], [1.0, 1.0, 1.0], 10.0)
        .with_rotation(quat_from_rotation_y(PI));
    let make_grazing = |al: AreaLight| {
        let mut f = dark_area_scene(glossy_floor.clone(), vec![al]);
        f.camera = Camera {
            eye: Vec3::new(0.0, 1.4, 3.6),
            target: Vec3::ZERO,
            up: Vec3::Y,
            fov_y_deg: 40.0,
            near: 0.1,
            far: 60.0,
        };
        f
    };
    let ahead_img = r.render(&make_grazing(mirror_side)).unwrap();
    let behind_img = r.render(&make_grazing(behind_side)).unwrap();
    let ahead_luma = mean_luma_rect(&ahead_img, 20, 22, 44, 36);
    let behind_luma = mean_luma_rect(&behind_img, 20, 22, 44, 36);
    assert!(
        ahead_luma > behind_luma + 35.0,
        "mirror-side (-T1) glossy specular must strongly dominate opposite (+T1) side (pins m02 > 0): ahead={ahead_luma:.1} behind={behind_luma:.1}"
    );
}

#[test]
fn ltc_multi_light_compaction_planar_reflection_skinning_and_normal_map() {
    let mut r = Renderer::new(RenderConfig {
        width: 64,
        height: 48,
        shadow_size: 256,
        ..Default::default()
    })
    .expect("headless Lavapipe renderer");

    let floor = Instance::new(
        1,
        "floor",
        Primitive::plane(12.0, 12.0),
        Vec3::ZERO,
        Material::matte(0.65, 0.65, 0.7, 0.25).with_reflection_strength(0.65),
    );

    // 1. Inactive/black compaction: [zero_intensity, black_color, active] must render
    //    bit-identically to [active] alone and report area_lights == 1 in telemetry.
    let active_one = AreaLight::new(Vec3::new(0.0, 2.0, -1.5), [1.2, 0.6], [0.9, 0.7, 0.4], 5.0)
        .with_rotation(quat_from_rotation_x(FRAC_PI_2));
    let zero_intensity = AreaLight::new(Vec3::new(0.0, 2.0, 0.0), [1.0, 1.0], [1.0, 1.0, 1.0], 0.0);
    let black_color = AreaLight::new(Vec3::new(0.0, 2.0, 0.0), [1.0, 1.0], [0.0, 0.0, 0.0], 10.0);

    let f_single = dark_area_scene(vec![floor.clone()], vec![active_one]);
    let f_compacted = dark_area_scene(
        vec![floor.clone()],
        vec![zero_intensity, black_color, active_one],
    );
    assert_eq!(r.frame_rendering_telemetry(&f_single).area_lights, 1);
    assert_eq!(r.frame_rendering_telemetry(&f_compacted).area_lights, 1);
    let img_single = r.render(&f_single).unwrap();
    let img_compacted = r.render(&f_compacted).unwrap();
    assert_eq!(
        max_channel_diff(&img_single, &img_compacted),
        0,
        "inactive/black area lights must compact out bit-identically"
    );

    // 2. Full MAX_AREA_LIGHTS (8 active) + planar reflection (Pass 0r) + skinned custom mesh +
    //    normal-mapped mesh must share @group(1) shadow_bgl cleanly and render deterministically.
    let mut lights = Vec::with_capacity(MAX_AREA_LIGHTS);
    for i in 0..MAX_AREA_LIGHTS {
        let x = (i as f32 - 3.5) * 0.9;
        lights.push(
            AreaLight::new(
                Vec3::new(x, 2.2, -1.6),
                [0.35, 0.35],
                [0.4 + 0.07 * i as f32, 0.6, 1.0 - 0.08 * i as f32],
                2.5,
            )
            .with_rotation(quat_from_rotation_x(FRAC_PI_2)),
        );
    }

    let rig_mesh = crate::build_cube(Vec3::splat(0.45));
    let vert_count = rig_mesh.vertices.len();
    let mut skinned_inst = Instance::new(
        2,
        "skinned_prop",
        Primitive::Custom("ltc_rig_box".into()),
        Vec3::new(-0.9, 0.6, -0.5),
        Material::matte(0.8, 0.75, 0.7, 0.35),
    );
    skinned_inst.skin_palette = Some(1);

    let normal_tex = TextureData::from_rgba_linear(2, 2, [156u8, 128, 240, 255].repeat(4)).unwrap();
    let mut normal_mat = Material::matte(0.75, 0.78, 0.82, 0.3);
    normal_mat.normal_texture = Some(10);
    normal_mat.normal_scale = 0.8;
    let normal_inst = Instance::new(
        3,
        "normal_cube",
        Primitive::Cube {
            half_extents: Vec3::splat(0.45),
        },
        Vec3::new(0.9, 0.6, -0.5),
        normal_mat,
    );

    let mut full = dark_area_scene(vec![floor, skinned_inst, normal_inst], lights);
    full.planar_reflection = Some(PlanarReflectionConfig::new(0.0));
    full.custom_meshes.insert("ltc_rig_box".into(), rig_mesh);
    full.skin_influences.insert(
        "ltc_rig_box".into(),
        SkinInfluenceData::new(vec![
            SkinInfluence {
                joints: [0, 0, 0, 0],
                weights: [1.0, 0.0, 0.0, 0.0],
            };
            vert_count
        ])
        .unwrap(),
    );
    full.skin_palettes.insert(
        1,
        SkinPaletteData::new(vec![Mat4::IDENTITY.to_cols_array()]).unwrap(),
    );
    full.textures.insert(10, normal_tex);

    let tele = r.frame_rendering_telemetry(&full);
    assert_eq!(tele.area_lights, MAX_AREA_LIGHTS);
    assert!(tele.planar_reflection_active);

    let full_a = r.render(&full).unwrap();
    let full_b = r.render(&full).unwrap();
    assert_eq!(
        max_channel_diff(&full_a, &full_b),
        0,
        "8 area lights + planar reflection + skinning + normal map must be bit-exact deterministic"
    );
    assert!(
        mean_luma_rect(&full_a, 10, 12, 54, 42) > 40.0,
        "combined 8-light LTC scene must be visibly illuminated"
    );
}

fn grazing_ltc_frame(material: Material, area_lights: Vec<AreaLight>) -> Frame {
    Frame {
        camera: Camera {
            eye: Vec3::new(0.0, 0.18, 4.0),
            target: Vec3::ZERO,
            fov_y_deg: 28.0,
            ..Camera::default()
        },
        sun: DirectionalLight {
            intensity: 0.0,
            casts_shadow: false,
            ..DirectionalLight::default()
        },
        environment: Environment {
            sky_top: [0.0; 3],
            sky_horizon: [0.0; 3],
            ground_color: [0.0; 3],
            ambient_intensity: 0.0,
            fog_density: 0.0,
            ..Environment::default()
        },
        post_fx: PostFxConfig {
            hdr_pipeline: true,
            tonemap: crate::ir::TonemapMode::AgX,
            ..PostFxConfig::default()
        },
        instances: vec![Instance::new(
            1,
            "receiver",
            Primitive::plane(24.0, 24.0),
            Vec3::ZERO,
            material,
        )],
        area_lights,
        ..Frame::default()
    }
}

fn split_area_light_quad(panel: AreaLight) -> Vec<AreaLight> {
    let hx = panel.half_extents[0] * 0.5;
    let hy = panel.half_extents[1] * 0.5;
    [(hx, hy), (hx, -hy), (-hx, hy), (-hx, -hy)]
        .into_iter()
        .map(|(dx, dy)| AreaLight {
            position: panel.position + Vec3::new(dx, dy, 0.0),
            half_extents: [hx, hy],
            ..panel
        })
        .collect()
}

fn max_interior_row_speckle_dip(img: &RenderedImage) -> u8 {
    let w = img.width();
    let h = img.height();
    let mut worst_dip = 0u8;
    for y in 0..h {
        for x in 1..w.saturating_sub(1) {
            let l = pixel(img, x - 1, y)[0];
            let c = pixel(img, x, y)[0];
            let r = pixel(img, x + 1, y)[0];
            // A true single-pixel dark speckle sits strictly below BOTH horizontal neighbors.
            let min_neighbor = l.min(r);
            if min_neighbor > c {
                worst_dip = worst_dip.max(min_neighbor - c);
            }
        }
    }
    worst_dip
}

#[test]
fn ltc_grazing_polished_metal_subdivision_invariance_and_row_smoothness() {
    let mut r = Renderer::new(RenderConfig {
        width: 161,
        height: 97,
        shadow_size: MIN_SHADOW_SIZE,
        backend: if cfg!(target_os = "macos") {
            BackendPref::Auto
        } else {
            BackendPref::Software
        },
    })
    .unwrap();

    let polished_metal = Material {
        metallic: 1.0,
        ..Material::matte(0.65, 0.65, 0.65, 0.04)
    };
    let brushed_metal = Material {
        metallic: 1.0,
        ..Material::matte(0.65, 0.65, 0.65, 0.29)
    };
    let wet_dielectric = Material {
        metallic: 0.0,
        ..Material::matte(0.65, 0.65, 0.65, 0.049)
    };

    // 1. Exact Issue #163 repro (161x97 CI resolution) + shifted position-independent check.
    for (label, pos) in [
        ("issue_163_center", Vec3::new(0.0, 0.625, -1.75)),
        ("shifted_grazing", Vec3::new(0.27, 0.58, -1.95)),
    ] {
        let panel = AreaLight::new(pos, [0.84, 0.5625], [1.0; 3], 10.0);
        let whole = r
            .render(&grazing_ltc_frame(polished_metal, vec![panel]))
            .unwrap();
        let split = r
            .render(&grazing_ltc_frame(
                polished_metal,
                split_area_light_quad(panel),
            ))
            .unwrap();

        let max_red = whole
            .rgba()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|p| p[0])
            .max()
            .unwrap_or(0);
        assert!(
            max_red >= 120,
            "{label}: expected bright specular highlight on polished metal, got max_red={max_red}"
        );

        let diff = max_channel_diff(&whole, &split);
        assert!(
            diff <= 2,
            "{label}: whole vs 4-subpanel grazing metal highlight diverged by {diff} levels (expected <= 2)"
        );

        let whole_dip = max_interior_row_speckle_dip(&whole);
        let split_dip = max_interior_row_speckle_dip(&split);
        assert!(
            whole_dip <= 3 && whole_dip <= split_dip.saturating_add(2),
            "{label}: single-panel highlight row has dark speckle dip={whole_dip} (split dip={split_dip})"
        );
    }

    // 2. Brushed metal and wet dielectric controls remain within <= 2 levels under subdivision.
    let base_panel = AreaLight::new(Vec3::new(0.0, 0.625, -1.75), [0.84, 0.5625], [1.0; 3], 10.0);
    for (label, mat) in [
        ("brushed_control", brushed_metal),
        ("wet_control", wet_dielectric),
    ] {
        let whole = r.render(&grazing_ltc_frame(mat, vec![base_panel])).unwrap();
        let split = r
            .render(&grazing_ltc_frame(mat, split_area_light_quad(base_panel)))
            .unwrap();
        let diff = max_channel_diff(&whole, &split);
        assert!(
            diff <= 2,
            "{label}: whole vs 4-subpanel diverged by {diff} levels"
        );
    }

    // 3. Horizon sweep (y = -1.0 ..= 1.0): zero below-ground leakage and smooth subdivision above.
    for y in [-1.0f32, -0.6, 0.0, 0.25, 0.5, 0.625, 1.0] {
        let panel = AreaLight::new(Vec3::new(0.0, y, -1.75), [0.84, 0.5625], [1.0; 3], 10.0);
        let whole = r
            .render(&grazing_ltc_frame(polished_metal, vec![panel]))
            .unwrap();
        let max_rgb = whole
            .rgba()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|p| p[0].max(p[1]).max(p[2]))
            .max()
            .unwrap_or(0);
        if y + panel.half_extents[1] <= 0.0 {
            assert_eq!(
                max_rgb, 0,
                "panel strictly below ground at y={y} must produce zero leakage, got max_rgb={max_rgb}"
            );
        } else {
            let split = r
                .render(&grazing_ltc_frame(
                    polished_metal,
                    split_area_light_quad(panel),
                ))
                .unwrap();
            let diff = max_channel_diff(&whole, &split);
            let dip = max_interior_row_speckle_dip(&whole);
            assert!(
                diff <= 2 && dip <= 3,
                "horizon sweep y={y}: expected smooth highlight (diff={diff}, dip={dip})"
            );
        }
    }
}

#[test]
fn ltc_branchless_half_angle_edge_matches_exact_f64_across_full_angle_range() {
    use scrim_math::dmath;
    use scrim_math::glam::DVec3;

    // Exact f32 mirror of `ltc_integrate_edge_z` in `shader.wgsl`.
    let approx_edge_z = |v1: Vec3, v2: Vec3| -> f32 {
        let u = (v1 - v2).cross(v1 + v2);
        let x = dmath::clamp(v1.dot(v2), -1.0, 1.0);
        let y = x.abs();
        let a = 0.854_398_5_f32 + (0.496_515_5_f32 + 0.014_520_6_f32 * y) * y;
        let b = 3.417_594_f32 + (4.161_672_4_f32 + y) * y;
        let v = a / b;
        let u2 = u.dot(u);
        let neg_term = if u2 > 4e-14 {
            1.0_f32 / dmath::max(u2, 4e-14).sqrt() - v
        } else {
            0.0
        };
        let theta_sintheta = if x > 0.0 { v } else { neg_term };
        (0.5 * u.z) * theta_sintheta
    };

    let exact_edge_z = |v1: Vec3, v2: Vec3| -> f64 {
        let a = DVec3::new(f64::from(v1.x), f64::from(v1.y), f64::from(v1.z));
        let b = DVec3::new(f64::from(v2.x), f64::from(v2.y), f64::from(v2.z));
        let c = a.cross(b);
        let s = c.length();
        if !s.is_finite() || s <= 1e-7 {
            return 0.0;
        }
        let theta = f64::from(dmath::atan2(s as f32, a.dot(b) as f32));
        (c.z / s) * (theta / core::f64::consts::TAU)
    };

    // Sweep parallel (0), mid, near-antiparallel (pi - 1e-6 .. pi - 1e-2), and exact antiparallel (pi)
    // across both positive and negative `sin_t` (`u.z >= 0` and `u.z < 0`) so even `eps = 1e-6`
    // stays exact in f32 without f32 PI cancellation.
    let mut cos_sin_pairs: Vec<(f64, f64)> = vec![(0.0, 1.0), (0.0, -1.0)];
    for i in 0..=360 {
        let theta = core::f32::consts::PI * (i as f32) / 360.0;
        let (s, c) = dmath::sin_cos(theta);
        cos_sin_pairs.push((f64::from(c), f64::from(s)));
        cos_sin_pairs.push((f64::from(c), -f64::from(s)));
    }
    for eps in [1e-6_f64, 5e-6, 1e-5, 5e-5, 1e-4, 1e-3, 1e-2] {
        let inv = 1.0 / (1.0 + eps * eps).sqrt();
        cos_sin_pairs.push((inv, eps * inv));
        cos_sin_pairs.push((inv, -eps * inv));
        cos_sin_pairs.push((-inv, eps * inv));
        cos_sin_pairs.push((-inv, -eps * inv));
    }

    let mut worst_err = 0.0_f64;
    for &(cos_t, sin_t) in &cos_sin_pairs {
        // Test tilted plane (non-trivial z normal) and XY-plane (maximal |n_z| = 1).
        for tilt in [0.0_f32, 0.35, 1.1] {
            let (st_f32, ct_f32) = dmath::sin_cos(tilt);
            let ct = f64::from(ct_f32);
            let st = f64::from(st_f32);
            let v1 = Vec3::new(ct as f32, 0.0, st as f32).normalize();
            let v2 = Vec3::new((cos_t * ct) as f32, sin_t as f32, (cos_t * st) as f32).normalize();
            let got = approx_edge_z(v1, v2);
            assert!(
                got.is_finite(),
                "non-finite edge integral at cos={cos_t}, sin={sin_t}"
            );
            let expected = exact_edge_z(v1, v2);
            let err = (f64::from(got) - expected).abs();
            if err > worst_err {
                worst_err = err;
            }
        }
    }
    assert!(
        worst_err < 2e-4,
        "half-angle rational LTC edge max error too large: {worst_err:.6}"
    );

    // Explicit x == 0.0 continuity and exact parallel/antiparallel degenerate inputs.
    let v = Vec3::new(0.6, 0.0, 0.8);
    assert_eq!(approx_edge_z(v, v), 0.0);
    assert_eq!(approx_edge_z(v, -v), 0.0);
    let ortho_pos = approx_edge_z(Vec3::X, Vec3::Y);
    let ortho_neg = approx_edge_z(Vec3::X, -Vec3::Y);
    assert!(
        (ortho_pos - 0.25).abs() < 1e-6 && (ortho_neg + 0.25).abs() < 1e-6,
        "orthogonal x == 0.0 edge integral must be ±0.25: pos={ortho_pos}, neg={ortho_neg}"
    );
}

#[test]
fn ltc_zero_one_six_panel_timing_fixture_stays_deterministic_and_bounded() {
    // Astro's Issue #170 0/1/6-panel timing fixture (scaled to fast CI resolution 160x90).
    let make_panels = |count: usize| -> Frame {
        let mut f = Frame {
            camera: Camera {
                eye: Vec3::new(0.0, 2.0, 4.0),
                target: Vec3::ZERO,
                fov_y_deg: 28.0,
                ..Camera::default()
            },
            instances: vec![Instance::new(
                1,
                "receiver",
                Primitive::plane(24.0, 24.0),
                Vec3::ZERO,
                Material::matte(0.65, 0.65, 0.65, 0.29),
            )],
            ..Frame::default()
        };
        f.sun.intensity = 0.0;
        f.sun.casts_shadow = false;
        f.environment.ambient_intensity = 0.0;
        f.environment.fog_density = 0.0;
        f.post_fx.hdr_pipeline = true;
        f.post_fx.tonemap = crate::ir::TonemapMode::AgX;
        for i in 0..count {
            let x = (i as f32 - 0.5 * (count as f32 - 1.0)) * 0.35;
            f.area_lights.push(AreaLight::new(
                Vec3::new(x, 0.625, -1.75),
                [0.84, 0.5625],
                [1.0; 3],
                1.0,
            ));
        }
        f
    };

    let f0 = make_panels(0);
    let f1 = make_panels(1);
    let f6 = make_panels(6);
    assert_eq!(f6.ir_hash().unwrap(), f6.ir_hash().unwrap());
    assert_ne!(f0.ir_hash().unwrap(), f1.ir_hash().unwrap());
    assert_ne!(f1.ir_hash().unwrap(), f6.ir_hash().unwrap());

    let mut r = Renderer::new(RenderConfig {
        width: 160,
        height: 90,
        shadow_size: MIN_SHADOW_SIZE,
        backend: if cfg!(target_os = "macos") {
            BackendPref::Auto
        } else {
            BackendPref::Software
        },
    })
    .unwrap();
    r.set_timing_enabled(true);

    let img0 = r.render(&f0).unwrap();
    let t0 = r.last_frame_timing().cloned().unwrap();
    let img1 = r.render(&f1).unwrap();
    let t1 = r.last_frame_timing().cloned().unwrap();
    let img6 = r.render(&f6).unwrap();
    let t6 = r.last_frame_timing().cloned().unwrap();
    let img6_repeat = r.render(&f6).unwrap();

    for (label, t) in [("0", &t0), ("1", &t1), ("6", &t6)] {
        assert!(
            t.cpu.total_wall_ms.is_finite() && t.cpu.total_wall_ms >= 0.0,
            "panels({label}) CPU wall timing must be finite and non-negative"
        );
    }
    assert_eq!(
        max_channel_diff(&img6, &img6_repeat),
        0,
        "6-panel LTC render must be bit-exact repeatable"
    );

    let l0 = mean_luma_rect(&img0, 40, 30, 120, 70);
    let l1 = mean_luma_rect(&img1, 40, 30, 120, 70);
    let l6 = mean_luma_rect(&img6, 40, 30, 120, 70);
    assert!(
        l1 > l0 + 10.0 && l6 > l1 + 10.0,
        "0/1/6 panels must increase receiver illumination monotonically: l0={l0:.1}, l1={l1:.1}, l6={l6:.1}"
    );
}
