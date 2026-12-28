use super::*;
use crate::ir::{
    AreaLight, Camera, DirectionalLight, Environment, Frame, Instance, MAX_AREA_LIGHTS, Material,
    PostFxConfig, Primitive,
};
use crate::multiview::{
    InstanceSelection, MultiviewCapture, MultiviewConfig, ViewCamera, ViewSpec,
};
use scrim_core::glam::{Quat, Vec3};
use scrim_math::spatial::quat_from_rotation_x;
use std::f32::consts::FRAC_PI_2;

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
    let bad_json = serde_json::json!({ "area_lights": too_many });
    assert!(
        serde_json::from_value::<Frame>(bad_json).is_err(),
        "bounded_area_lights must reject > MAX_AREA_LIGHTS during deserialization"
    );

    // deny_unknown_fields on AreaLight.
    assert!(serde_json::from_str::<AreaLight>(r#"{"width": 2.0}"#).is_err());

    // Validation rejection matrix.
    let invalid_lights: [(&str, AreaLight); 11] = [
        (
            "pos_nan",
            AreaLight {
                position: Vec3::new(f32::NAN, 0.0, 0.0),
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
            "intensity_neg",
            AreaLight {
                intensity: -1.0,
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
        (
            "corner_overflow",
            AreaLight {
                position: Vec3::new(f32::MAX, 0.0, 0.0),
                half_extents: [100.0, 100.0],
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
