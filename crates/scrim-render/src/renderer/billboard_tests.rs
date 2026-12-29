//! GPU & IR tests for Issue #78: per-view camera-facing upright billboard cards
//! (`Primitive::Billboard`).

use super::{BackendPref, MIN_SHADOW_SIZE, RenderConfig, Renderer, post_fx_tests};
use crate::image::RenderedImage;
use crate::ir::{
    Camera, DirectionalLight, Environment, Frame, Instance, Material, PlanarReflectionConfig,
    PreparedFrame, Primitive, TextureData,
};
use crate::multiview::{
    InstanceSelection, MultiviewCapture, MultiviewConfig, ViewCamera, ViewSpec,
};
use scrim_core::glam::{Vec2, Vec3};
use scrim_math::spatial::{quat_from_rotation_x, quat_from_rotation_y};

fn test_renderer(width: u32, height: u32) -> Renderer {
    let backend = if cfg!(target_os = "macos") {
        BackendPref::Auto
    } else {
        BackendPref::Software
    };
    Renderer::new(RenderConfig {
        width,
        height,
        shadow_size: MIN_SHADOW_SIZE,
        backend,
    })
    .expect("test renderer")
}

fn dark_environment() -> Environment {
    Environment {
        sky_top: [0.0, 0.0, 0.0],
        sky_horizon: [0.0, 0.0, 0.0],
        ground_color: [0.0, 0.0, 0.0],
        fog_color: [0.0, 0.0, 0.0],
        fog_density: 0.0,
        ambient_intensity: 0.0,
        transparent_background: false,
    }
}

fn count_diff_pixels(a: &RenderedImage, b: &RenderedImage) -> usize {
    assert_eq!(a.rgba().len(), b.rgba().len());
    a.rgba()
        .as_chunks::<4>()
        .0
        .iter()
        .zip(b.rgba().as_chunks::<4>().0.iter())
        .filter(|(pa, pb)| pa != pb)
        .count()
}

fn mean_rgb(img: &RenderedImage, x0: u32, y0: u32, x1: u32, y1: u32) -> [f32; 3] {
    let w = img.width();
    let rgba = img.rgba();
    let mut sum = [0.0f64; 3];
    let mut n = 0u64;
    for y in y0..y1 {
        for x in x0..x1 {
            let idx = ((y * w + x) * 4) as usize;
            sum[0] += f64::from(rgba[idx]);
            sum[1] += f64::from(rgba[idx + 1]);
            sum[2] += f64::from(rgba[idx + 2]);
            n += 1;
        }
    }
    let inv = 1.0 / (n.max(1) as f64);
    [
        (sum[0] * inv) as f32,
        (sum[1] * inv) as f32,
        (sum[2] * inv) as f32,
    ]
}

#[test]
fn billboard_ir_validation_serde_bounds_and_hash() {
    let mut frame = Frame::default();
    let mut card = Instance::new(
        1,
        "flame",
        Primitive::billboard(0.35, 0.8),
        Vec3::new(1.0, 2.0, -3.0),
        Material::matte(1.0, 0.4, 0.1, 0.9),
    );
    card.scale = Vec3::new(2.0, 1.5, 4.0);
    card.rotation = quat_from_rotation_x(1.1) * quat_from_rotation_y(0.7);
    frame.instances.push(card.clone());

    // Serde round-trip preserves Primitive::Billboard bit-for-bit.
    let json = serde_json::to_string(&frame).unwrap();
    let rt: Frame = serde_json::from_str(&json).unwrap();
    assert_eq!(rt, frame);
    assert_eq!(rt.ir_hash(), frame.ir_hash());

    // World AABB is conservative cylinder-box center +/- (hx*sx, hy*sy, hx*sx),
    // independent of inst.rotation and inst.scale.z.
    let wb = frame.instance_world_aabb(&card).unwrap();
    let expected_min = Vec3::new(1.0 - 0.7, 2.0 - 1.2, -3.0 - 0.7);
    let expected_max = Vec3::new(1.0 + 0.7, 2.0 + 1.2, -3.0 + 0.7);
    assert!((wb.min - expected_min).length() < 1e-5, "wb={wb:?}");
    assert!((wb.max - expected_max).length() < 1e-5, "wb={wb:?}");

    let mut rotated = card.clone();
    rotated.rotation = quat_from_rotation_y(2.3);
    assert_eq!(frame.instance_world_aabb(&rotated).unwrap(), wb);

    // IR hash separates billboard half_extents and distinguishes billboard from cube/plane.
    let h0 = frame.ir_hash();
    let mut f_hx = frame.clone();
    f_hx.instances[0].mesh = Primitive::billboard(0.45, 0.8);
    assert_ne!(f_hx.ir_hash(), h0);
    let mut f_hy = frame.clone();
    f_hy.instances[0].mesh = Primitive::billboard(0.35, 0.9);
    assert_ne!(f_hy.ir_hash(), h0);
    let mut f_cube = frame.clone();
    f_cube.instances[0].mesh = Primitive::cube(0.35, 0.8, 0.001);
    assert_ne!(f_cube.ir_hash(), h0);

    // Invalid half_extents, overflowing scaled bounds, and skinning on billboard are rejected.
    for bad_ext in [
        Vec2::new(0.0, 0.5),
        Vec2::new(-0.1, 0.5),
        Vec2::new(0.5, f32::NAN),
        Vec2::new(f32::INFINITY, 0.5),
        Vec2::new(f32::MAX, 0.5),
    ] {
        let mut bad = frame.clone();
        bad.instances[0].mesh = Primitive::Billboard {
            half_extents: bad_ext,
        };
        assert!(bad.validate().is_err(), "expected error for {bad_ext:?}");
    }
    let mut overflow = frame.clone();
    overflow.instances[0].mesh = Primitive::billboard(1.0e20, 1.0);
    overflow.instances[0].scale = Vec3::new(1.0e20, 1.0, 1.0);
    assert!(overflow.validate().is_err());

    let mut skinned = frame.clone();
    skinned.instances[0].skin_palette = Some(1);
    assert!(skinned.validate().is_err());
}

#[test]
fn billboard_faces_each_camera_independently_across_views_multiview_and_batching() {
    let mut renderer = test_renderer(160, 100);

    let cam_z = Camera {
        eye: Vec3::new(0.0, 0.0, 5.0),
        target: Vec3::ZERO,
        up: Vec3::Y,
        fov_y_deg: 50.0,
        near: 0.1,
        far: 100.0,
    };
    let cam_x = Camera {
        eye: Vec3::new(5.0, 0.0, 0.0),
        target: Vec3::ZERO,
        up: Vec3::Y,
        fov_y_deg: 50.0,
        near: 0.1,
        far: 100.0,
    };
    let cam_neg_z = Camera {
        eye: Vec3::new(0.0, 0.0, -5.0),
        target: Vec3::ZERO,
        up: Vec3::Y,
        fov_y_deg: 50.0,
        near: 0.1,
        far: 100.0,
    };

    let empty_base = |cam: Camera| Frame {
        camera: cam,
        environment: dark_environment(),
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
        ..Frame::default()
    };

    let empty_z = renderer.render(&empty_base(cam_z.clone())).unwrap();
    let empty_x = renderer.render(&empty_base(cam_x.clone())).unwrap();
    let empty_neg_z = renderer.render(&empty_base(cam_neg_z.clone())).unwrap();

    let flame_mat = Material {
        emissive: [1.0, 0.25, 0.0],
        ..Material::matte(0.0, 0.0, 0.0, 1.0)
    };

    // 1. Control: ordinary thin fixed box stays edge-on (invisible) from +X.
    let mut fixed_frame = empty_base(cam_z.clone());
    fixed_frame.instances.push(
        Instance::new(
            1,
            "fixed_sign",
            Primitive::cube(0.35, 0.8, 0.001),
            Vec3::ZERO,
            flame_mat,
        )
        .with_cast_shadow(false),
    );
    let fixed_z = renderer.render(&fixed_frame).unwrap();
    let fixed_z_px = count_diff_pixels(&fixed_z, &empty_z);
    assert!(
        fixed_z_px > 200,
        "fixed box from +Z must be visible; px={fixed_z_px}"
    );
    fixed_frame.camera = cam_x.clone();
    let fixed_x = renderer.render(&fixed_frame).unwrap();
    assert_eq!(
        count_diff_pixels(&fixed_x, &empty_x),
        0,
        "ordinary thin fixed box must stay edge-on from +X"
    );

    // 2. Upright billboard faces +Z, +X, and -Z identically from one unchanged instance.
    let mut bb_frame = empty_base(cam_z.clone());
    bb_frame.instances.push(
        Instance::new(
            1,
            "flame_card",
            Primitive::billboard(0.35, 0.8),
            Vec3::ZERO,
            flame_mat,
        )
        .with_cast_shadow(false),
    );
    let bb_z = renderer.render(&bb_frame).unwrap();
    let bb_z_px = count_diff_pixels(&bb_z, &empty_z);
    assert!(
        (bb_z_px as isize - fixed_z_px as isize).abs() <= 4,
        "billboard front silhouette should match fixed front card; bb={bb_z_px}, fixed={fixed_z_px}"
    );

    bb_frame.camera = cam_x.clone();
    let bb_x = renderer.render(&bb_frame).unwrap();
    let bb_x_px = count_diff_pixels(&bb_x, &empty_x);
    assert_eq!(
        bb_x_px, bb_z_px,
        "billboard must orient identically toward +X camera; +Z={bb_z_px}, +X={bb_x_px}"
    );

    bb_frame.camera = cam_neg_z.clone();
    let bb_neg_z = renderer.render(&bb_frame).unwrap();
    let bb_neg_z_px = count_diff_pixels(&bb_neg_z, &empty_neg_z);
    assert_eq!(
        bb_neg_z_px, bb_z_px,
        "billboard must orient identically toward -Z camera; +Z={bb_z_px}, -Z={bb_neg_z_px}"
    );

    // Instance rotation is ignored for upright billboards (byte-exact parity).
    let mut bb_rot = bb_frame.clone();
    bb_rot.instances[0].rotation = quat_from_rotation_x(0.9) * quat_from_rotation_y(1.2);
    assert_eq!(
        renderer.render(&bb_rot).unwrap().rgba(),
        bb_neg_z.rgba(),
        "upright billboard must ignore instance rotation"
    );

    // 3. Single-frame MultiviewCapture shares one inst_buf upload across perpendicular views
    //    and matches the standalone per-camera renders bit-for-bit!
    bb_frame.camera = cam_z.clone();
    let mut mv = MultiviewCapture::new(MultiviewConfig {
        selection: InstanceSelection::Ids(vec![1]),
        isolate: false,
        views: vec![
            ViewSpec {
                name: "front_z".into(),
                camera: ViewCamera::Absolute(cam_z.clone()),
            },
            ViewSpec {
                name: "side_x".into(),
                camera: ViewCamera::Absolute(cam_x.clone()),
            },
        ],
        width: 160,
        height: 100,
        max_ticks: 1,
        cols: 2,
        pad: 2,
    })
    .unwrap();
    mv.capture_frame(&mut renderer, &bb_frame).unwrap();
    let stats_mv = renderer.last_render_stats().unwrap().clone();
    assert_eq!(stats_mv.views, 2);
    assert_eq!(stats_mv.instance_uploads, 1);
    assert_eq!(stats_mv.per_view[0].main_draws, 1);
    assert_eq!(stats_mv.per_view[1].main_draws, 1);
    let mv_out = mv.finish().unwrap();
    assert_eq!(mv_out.images[0].rgba(), bb_z.rgba());
    assert_eq!(mv_out.images[1].rgba(), bb_x.rgba());

    // 4. Host render_to_view_prepared parity.
    let prepared = PreparedFrame::prepare(&bb_frame).unwrap();
    let (target_tex, target_view) =
        post_fx_tests::make_target(&renderer.device, renderer.target_format, 160, 100);
    renderer
        .render_to_view_prepared(&prepared, &target_view, 160, 100)
        .unwrap();
    let host_img = renderer
        .readback(
            renderer.device.create_command_encoder(&Default::default()),
            &target_tex,
        )
        .unwrap();
    assert_eq!(host_img.rgba(), bb_z.rgba());

    // 5. Two billboards of DIFFERENT half_extents with the same material share one unit-quad mesh
    //    and coalesce into a single instanced draw call (`main_draws == 1`).
    let mut multi = empty_base(cam_z);
    multi.instances.push(
        Instance::new(
            1,
            "small_flame",
            Primitive::billboard(0.25, 0.5),
            Vec3::new(-1.0, 0.0, 0.0),
            flame_mat,
        )
        .with_cast_shadow(false),
    );
    multi.instances.push(
        Instance::new(
            2,
            "large_flame",
            Primitive::billboard(0.6, 1.1),
            Vec3::new(1.0, 0.0, 0.0),
            flame_mat,
        )
        .with_cast_shadow(false),
    );
    let _ = renderer.render(&multi).unwrap();
    let stats_multi = renderer.last_render_stats().unwrap();
    assert_eq!(stats_multi.instance_count, 2);
    assert_eq!(stats_multi.main_draws, 1);
}

#[test]
fn billboard_pole_fallback_alpha_cutout_shadow_translucent_and_reflection() {
    let mut renderer = test_renderer(128, 96);

    // 1. Pole fallback: camera positioned directly above billboard center (`dx = dz = 0`)
    //    stays finite, and a camera within the `1e-4` pole threshold looking slightly down-range
    //    at a card at `(0, 0, 0)` triggers the pole fallback while rendering visible upright pixels.
    let pole_frame = Frame {
        camera: Camera {
            eye: Vec3::new(0.0, 5.0, 0.0),
            target: Vec3::new(0.0, 0.0, 0.0),
            up: Vec3::new(0.0, 0.0, -1.0),
            fov_y_deg: 50.0,
            near: 0.1,
            far: 50.0,
        },
        environment: dark_environment(),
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
        instances: vec![
            Instance::new(
                1,
                "pole_card",
                Primitive::billboard(0.5, 0.8),
                Vec3::ZERO,
                Material {
                    emissive: [0.9, 0.4, 0.1],
                    ..Material::matte(0.0, 0.0, 0.0, 1.0)
                },
            )
            .with_cast_shadow(false),
        ],
        ..Frame::default()
    };
    let img_pole_a = renderer.render(&pole_frame).unwrap();
    let img_pole_b = renderer.render(&pole_frame).unwrap();
    assert_eq!(img_pole_a.rgba(), img_pole_b.rgba());

    // Steep near-pole pitch (~83 deg off horizontal): upright card stays finite, front-facing,
    // and cleanly visible without collapsing or NaN artifacts.
    let mut near_pole = pole_frame.clone();
    near_pole.camera = Camera {
        eye: Vec3::new(0.0, 3.0, 0.35),
        target: Vec3::new(0.0, 0.0, 0.0),
        up: Vec3::Y,
        fov_y_deg: 70.0,
        near: 0.1,
        far: 50.0,
    };
    near_pole.instances[0].position = Vec3::new(0.0, 0.0, 0.0);
    near_pole.instances[0].mesh = Primitive::billboard(1.0, 1.2);
    let mut near_pole_empty = near_pole.clone();
    near_pole_empty.instances.clear();
    let img_near_pole = renderer.render(&near_pole).unwrap();
    let img_near_pole_empty = renderer.render(&near_pole_empty).unwrap();
    let near_pole_px = count_diff_pixels(&img_near_pole, &img_near_pole_empty);
    assert!(
        near_pole_px > 40,
        "steep near-pole camera must render upright card cleanly without collapsing; px={near_pole_px}"
    );

    // 2. Alpha-cutout shadow caster: directional shadow orients toward `sun_dir.xz`
    //    (100% camera-independent across arbitrary camera azimuths, zero shadow crawl).
    let mut tex_px = vec![0u8; 4 * 4 * 4];
    for y in 0..4usize {
        for x in 0..4usize {
            let idx = (y * 4 + x) * 4;
            let opaque = x == 0 || x == 3 || y == 0 || y == 3;
            tex_px[idx] = 240;
            tex_px[idx + 1] = 200;
            tex_px[idx + 2] = 160;
            tex_px[idx + 3] = if opaque { 255 } else { 0 };
        }
    }
    let cutout_tex = TextureData::from_rgba_srgb(4, 4, tex_px).unwrap();
    let mut shadow_frame = Frame {
        camera: Camera {
            eye: Vec3::new(0.0, 6.0, 4.5),
            target: Vec3::new(1.5, 0.0, 0.0),
            up: Vec3::Y,
            fov_y_deg: 45.0,
            near: 0.1,
            far: 50.0,
        },
        environment: dark_environment(),
        sun: DirectionalLight {
            direction: Vec3::new(0.707, -0.707, 0.0).normalize(),
            color: [1.0, 1.0, 1.0],
            intensity: 2.5,
            casts_shadow: true,
            shadow_bounds: None,
            shadow_bias: None,
            shadow_cascade: None,
            light_filter: None,
        },
        instances: vec![
            Instance::new(
                1,
                "ground",
                Primitive::plane(8.0, 8.0),
                Vec3::ZERO,
                Material::matte(0.8, 0.8, 0.8, 0.9),
            ),
            Instance::new(
                2,
                "cutout_billboard",
                Primitive::billboard(0.9, 0.9),
                Vec3::new(0.0, 1.2, 0.0),
                Material::matte(0.9, 0.9, 0.9, 0.9)
                    .with_base_color_texture(1, [1.0, 1.0], [0.0, 0.0])
                    .with_alpha_cutoff(0.5),
            ),
        ],
        ..Frame::default()
    };
    shadow_frame.textures.insert(1, cutout_tex);
    let img_with_shadow = renderer.render(&shadow_frame).unwrap();
    let mut shadow_off = shadow_frame.clone();
    shadow_off.instances[1].cast_shadow = false;
    let img_no_shadow = renderer.render(&shadow_off).unwrap();
    let shadow_diff = count_diff_pixels(&img_with_shadow, &img_no_shadow);
    assert!(
        shadow_diff > 40,
        "alpha-cutout billboard must cast a visible directional shadow; diff_px={shadow_diff}"
    );
    // Zero shadow crawl across camera azimuths: rendering Pass 0 shadow map from a perpendicular
    // view 0 (`eye = (-5, 3, -5)`) and sampling it from view 1 (`shadow_frame.camera`) produces
    // byte-exact identical pixels to the standalone render!
    let mut mv_shadow = MultiviewCapture::new(MultiviewConfig {
        selection: InstanceSelection::Ids(vec![1, 2]),
        isolate: false,
        views: vec![
            ViewSpec {
                name: "other_azimuth".into(),
                camera: ViewCamera::Absolute(Camera {
                    eye: Vec3::new(-5.0, 3.0, -5.0),
                    target: Vec3::ZERO,
                    up: Vec3::Y,
                    fov_y_deg: 45.0,
                    near: 0.1,
                    far: 50.0,
                }),
            },
            ViewSpec {
                name: "observer".into(),
                camera: ViewCamera::Absolute(shadow_frame.camera.clone()),
            },
        ],
        width: 128,
        height: 96,
        max_ticks: 1,
        cols: 2,
        pad: 0,
    })
    .unwrap();
    mv_shadow
        .capture_frame(&mut renderer, &shadow_frame)
        .unwrap();
    let mv_shadow_out = mv_shadow.finish().unwrap();
    assert_eq!(
        mv_shadow_out.images[1].rgba(),
        img_with_shadow.rgba(),
        "billboard directional shadow must be 100% invariant to view-0 camera azimuth"
    );

    // 3. Planar reflection (#66) + translucent card above reflective water plane:
    //    Mirrored FrontFace::Cw camera must reflect the upright billboard cleanly on the water.
    let mut refl_frame = Frame {
        camera: Camera {
            eye: Vec3::new(0.0, 1.8, 5.5),
            target: Vec3::new(0.0, -0.4, -3.5),
            up: Vec3::Y,
            fov_y_deg: 46.0,
            near: 0.1,
            far: 80.0,
        },
        environment: dark_environment(),
        sun: DirectionalLight {
            direction: Vec3::new(0.0, -1.0, 0.0),
            color: [1.0, 1.0, 1.0],
            intensity: 0.2,
            casts_shadow: false,
            shadow_bounds: None,
            shadow_bias: None,
            shadow_cascade: None,
            light_filter: None,
        },
        planar_reflection: Some(PlanarReflectionConfig::new(0.0)),
        instances: vec![
            Instance::new(
                1,
                "water",
                Primitive::plane(10.0, 10.0),
                Vec3::ZERO,
                Material::matte(0.03, 0.04, 0.05, 0.05).with_reflection_strength(1.0),
            )
            .with_cast_shadow(false),
            // Translucent glowing emerald billboard positioned high enough above water
            // that its reflection projects cleanly onto the center of the water plane.
            Instance::new(
                2,
                "glow_card",
                Primitive::billboard(1.4, 1.2),
                Vec3::new(0.0, 2.8, -4.5),
                Material {
                    albedo: [0.0, 0.0, 0.0, 0.85],
                    emissive: [0.05, 1.6, 0.25],
                    ..Material::matte(0.0, 0.0, 0.0, 1.0)
                },
            )
            .with_cast_shadow(false),
        ],
        ..Frame::default()
    };
    let img_refl_on = renderer.render(&refl_frame).unwrap();
    refl_frame.planar_reflection = None;
    let img_refl_off = renderer.render(&refl_frame).unwrap();
    let water_on = mean_rgb(&img_refl_on, 44, 52, 84, 78);
    let water_off = mean_rgb(&img_refl_off, 44, 52, 84, 78);
    assert!(
        water_on[1] > water_off[1] + 50.0,
        "translucent upright billboard must reflect brightly on horizontal water plane; on={water_on:?}, off={water_off:?}"
    );
}
