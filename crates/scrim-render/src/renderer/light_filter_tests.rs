use super::*;
use crate::image::RenderedImage;
use crate::ir::{
    AreaLight, Camera, DirectionalLight, DirectionalLightFilter, DirectionalShadowBias,
    DirectionalShadowCascadeConfig, Environment, Frame, Instance, Material, PlanarReflectionConfig,
    PointLight, PostFxConfig, Primitive, ReflectionProbeBakeSpec, TextureData, TonemapMode,
};
use crate::mesh::Aabb;
use crate::multiview::{
    InstanceSelection, MultiviewCapture, MultiviewConfig, ViewCamera, ViewSpec,
};
use crate::surface_shader::SurfaceShaderData;
use scrim_core::glam::{Vec2, Vec3};

fn new_test_renderer(width: u32, height: u32) -> Renderer {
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

fn mean_rgb_patch(img: &RenderedImage, cx: u32, cy: u32, radius: u32) -> [f32; 3] {
    let mut sum = [0.0f64; 3];
    let mut count = 0u64;
    let x0 = cx.saturating_sub(radius);
    let x1 = (cx + radius).min(img.width().saturating_sub(1));
    let y0 = cy.saturating_sub(radius);
    let y1 = (cy + radius).min(img.height().saturating_sub(1));
    for y in y0..=y1 {
        for x in x0..=x1 {
            let p = img.pixel(x, y).expect("in-bounds pixel");
            sum[0] += f64::from(p[0]);
            sum[1] += f64::from(p[1]);
            sum[2] += f64::from(p[2]);
            count += 1;
        }
    }
    assert!(count > 0, "empty pixel patch at ({cx}, {cy})");
    [
        (sum[0] / count as f64) as f32,
        (sum[1] / count as f64) as f32,
        (sum[2] / count as f64) as f32,
    ]
}

fn project_to_pixel(cam: &Camera, width: u32, height: u32, world_pos: Vec3) -> (u32, u32) {
    let clip = cam.view_projection(width, height) * world_pos.extend(1.0);
    assert!(clip.w > 0.0, "world point {world_pos:?} behind camera");
    let ndc = clip.truncate() / clip.w;
    let u = ndc.x * 0.5 + 0.5;
    let v = 0.5 - ndc.y * 0.5;
    assert!(
        (0.0..=1.0).contains(&u) && (0.0..=1.0).contains(&v),
        "world point {world_pos:?} projected off-screen uv=({u}, {v})"
    );
    let px = ((u * (width as f32)) as u32).min(width - 1);
    let py = ((v * (height as f32)) as u32).min(height - 1);
    (px, py)
}

fn solid_srgb_tex(rgba: [u8; 4]) -> TextureData {
    TextureData::from_rgba_srgb(4, 4, rgba.repeat(16)).unwrap()
}

fn split_lr_red_blue_tex() -> TextureData {
    let w = 64u32;
    let h = 64u32;
    let mut pixels = Vec::with_capacity((w * h * 4) as usize);
    for _y in 0..h {
        for x in 0..w {
            if x < w / 2 {
                pixels.extend_from_slice(&[255, 24, 24, 255]);
            } else {
                pixels.extend_from_slice(&[24, 48, 255, 255]);
            }
        }
    }
    TextureData::from_rgba_srgb(w, h, pixels).unwrap()
}

fn split_tb_red_green_tex() -> TextureData {
    let w = 32u32;
    let h = 32u32;
    let mut pixels = Vec::with_capacity((w * h * 4) as usize);
    for y in 0..h {
        for _x in 0..w {
            if y < h / 2 {
                pixels.extend_from_slice(&[255, 20, 20, 255]);
            } else {
                pixels.extend_from_slice(&[20, 255, 20, 255]);
            }
        }
    }
    TextureData::from_rgba_srgb(w, h, pixels).unwrap()
}

fn dark_env() -> Environment {
    Environment {
        sky_top: [0.0, 0.0, 0.0],
        sky_horizon: [0.0, 0.0, 0.0],
        ground_color: [0.0, 0.0, 0.0],
        ambient_intensity: 0.0,
        fog_color: [0.0, 0.0, 0.0],
        fog_density: 0.0,
        transparent_background: false,
    }
}

/// Issue #222 core showcase & moving-receiver contract:
/// A bounded stained-glass aperture with red/blue bands and an opaque shadow-casting
/// central mullion filters direct sunlight across both a static white floor and a plain
/// moving receiver cube with zero per-receiver shaders or UVs.
#[test]
fn stained_glass_projects_bands_mullion_shadow_and_moving_receiver() {
    let mut r = new_test_renderer(256, 256);
    let cam = Camera {
        eye: Vec3::new(0.0, 7.5, -2.0),
        target: Vec3::new(0.0, 0.0, -2.0),
        up: Vec3::NEG_Z,
        fov_y_deg: 55.0,
        near: 0.1,
        far: 40.0,
    };
    let mut frame = Frame {
        camera: cam.clone(),
        environment: dark_env(),
        sun: DirectionalLight {
            direction: Vec3::new(0.0, -1.0, -1.0),
            color: [1.0, 1.0, 1.0],
            intensity: 3.0,
            casts_shadow: true,
            shadow_bounds: Some(Aabb {
                min: Vec3::new(-6.0, -1.0, -6.0),
                max: Vec3::new(6.0, 6.0, 4.0),
            }),
            shadow_bias: Some(DirectionalShadowBias::texel_default()),
            shadow_cascade: None,
            light_filter: Some(DirectionalLightFilter::new(
                10,
                Vec3::new(0.0, 2.0, 0.0),
                Vec3::new(4.0, 0.0, 0.0),
                Vec3::new(0.0, 2.0, 0.0),
            )),
        },
        ..Frame::default()
    };
    // Filter-only texture (not bound to any instance material).
    frame.textures.insert(10, split_lr_red_blue_tex());

    // Large matte white floor at y = 0.
    frame.instances.push(Instance::new(
        1,
        "floor",
        Primitive::Plane {
            half_extents: Vec2::new(8.0, 8.0),
            subdivisions: 1,
        },
        Vec3::ZERO,
        Material::matte(0.9, 0.9, 0.9, 0.9),
    ));
    // Opaque central mullion bar inside the window aperture casting a real depth shadow.
    frame.instances.push(Instance::new(
        2,
        "mullion",
        Primitive::Cube {
            half_extents: Vec3::new(0.22, 1.4, 0.15),
        },
        Vec3::new(0.0, 2.0, 0.0),
        Material::matte(0.15, 0.15, 0.15, 0.9),
    ));

    let telemetry = r.frame_rendering_telemetry(&frame);
    assert!(telemetry.sun_light_filter_active);
    assert_eq!(telemetry.sun_light_filter_fallback_reason, None);

    let floor_img = r.render(&frame).expect("render floor with stained glass");
    let (rx, ry) = project_to_pixel(&cam, 256, 256, Vec3::new(-1.0, 0.0, -2.0));
    let (mx, my) = project_to_pixel(&cam, 256, 256, Vec3::new(0.0, 0.0, -2.0));
    let (bx, by) = project_to_pixel(&cam, 256, 256, Vec3::new(1.0, 0.0, -2.0));
    let (ox, oy) = project_to_pixel(&cam, 256, 256, Vec3::new(2.8, 0.0, -2.0));

    let red_floor = mean_rgb_patch(&floor_img, rx, ry, 2);
    let mullion_shadow = mean_rgb_patch(&floor_img, mx, my, 1);
    let blue_floor = mean_rgb_patch(&floor_img, bx, by, 2);
    let outside_floor = mean_rgb_patch(&floor_img, ox, oy, 2);

    assert!(
        red_floor[0] > 160.0
            && red_floor[0] > red_floor[1] + 90.0
            && red_floor[0] > red_floor[2] + 90.0,
        "left aperture band should tint floor red, got {red_floor:?}"
    );
    assert!(
        mullion_shadow[0] < 35.0 && mullion_shadow[1] < 35.0 && mullion_shadow[2] < 35.0,
        "opaque mullion must cast a dark depth shadow across the filter pool, got {mullion_shadow:?}"
    );
    assert!(
        blue_floor[2] > 160.0
            && blue_floor[2] > blue_floor[0] + 90.0
            && blue_floor[2] > blue_floor[1] + 60.0,
        "right aperture band should tint floor blue, got {blue_floor:?}"
    );
    assert!(
        outside_floor[0] > 170.0
            && outside_floor[1] > 170.0
            && outside_floor[2] > 170.0
            && (outside_floor[0] - outside_floor[2]).abs() < 10.0,
        "floor outside bounded aperture must remain unfiltered white, got {outside_floor:?}"
    );

    // Now place a plain white moving receiver cube on the floor and step it across:
    // red zone -> opaque mullion shadow -> blue zone -> outside unfiltered sunlight.
    // Top face sits at y = 0.50; tracing ray (+Y, +Z) by 1.5 reaches z = 0, y = 2.0 from z = -1.5.
    let receiver_positions = [
        ("red_zone", Vec3::new(-1.0, 0.25, -1.5)),
        ("mullion_shadow", Vec3::new(0.0, 0.25, -1.5)),
        ("blue_zone", Vec3::new(1.0, 0.25, -1.5)),
        ("outside_white", Vec3::new(2.8, 0.25, -1.5)),
    ];
    for (label, pos) in receiver_positions {
        let mut f = frame.clone();
        f.instances.push(Instance::new(
            3,
            "moving_receiver",
            Primitive::Cube {
                half_extents: Vec3::splat(0.25),
            },
            pos,
            Material::matte(0.92, 0.92, 0.92, 0.85),
        ));
        let img = r.render(&f).expect("render moving receiver");
        let top_world = Vec3::new(pos.x, pos.y + 0.25, pos.z);
        let (px, py) = project_to_pixel(&cam, 256, 256, top_world);
        let rgb = mean_rgb_patch(&img, px, py, 1);
        match label {
            "red_zone" => assert!(
                rgb[0] > 160.0 && rgb[0] > rgb[1] + 90.0 && rgb[0] > rgb[2] + 90.0,
                "moving receiver in {label} must turn red, got {rgb:?}"
            ),
            "mullion_shadow" => assert!(
                rgb[0] < 35.0 && rgb[1] < 35.0 && rgb[2] < 35.0,
                "moving receiver in {label} must be darkened by opaque mullion shadow, got {rgb:?}"
            ),
            "blue_zone" => assert!(
                rgb[2] > 160.0 && rgb[2] > rgb[0] + 90.0 && rgb[2] > rgb[1] + 60.0,
                "moving receiver in {label} must turn blue, got {rgb:?}"
            ),
            "outside_white" => assert!(
                rgb[0] > 170.0
                    && rgb[1] > 170.0
                    && rgb[2] > 170.0
                    && (rgb[0] - rgb[2]).abs() < 10.0,
                "moving receiver in {label} must receive neutral unfiltered sunlight, got {rgb:?}"
            ),
            _ => unreachable!(),
        }
    }
}

/// Indirect hemisphere IBL, local point lights, rectangular LTC area lights, and emissive
/// must remain 100% untouched by `sun.light_filter`, while glossy direct sun specular + `sun_ibl`
/// glint inside the beam are modulated cleanly.
#[test]
fn filter_isolates_indirect_ibl_local_lights_emissive_and_modulates_sun_glint() {
    let mut r = new_test_renderer(160, 120);
    let cam = Camera {
        eye: Vec3::new(0.0, 2.5, 4.0),
        target: Vec3::new(0.0, 0.5, 0.0),
        up: Vec3::Y,
        fov_y_deg: 50.0,
        near: 0.1,
        far: 30.0,
    };
    let mut base = Frame {
        camera: cam.clone(),
        environment: Environment {
            sky_top: [0.3, 0.4, 0.6],
            sky_horizon: [0.35, 0.38, 0.45],
            ground_color: [0.15, 0.15, 0.18],
            ambient_intensity: 0.6,
            fog_density: 0.0,
            ..Environment::default()
        },
        sun: DirectionalLight {
            direction: Vec3::new(0.0, -1.0, 0.0),
            color: [1.0, 1.0, 1.0],
            intensity: 3.0,
            casts_shadow: true,
            shadow_bounds: Some(Aabb {
                min: Vec3::new(-5.0, -1.0, -5.0),
                max: Vec3::new(5.0, 6.0, 5.0),
            }),
            shadow_bias: Some(DirectionalShadowBias::texel_default()),
            shadow_cascade: None,
            light_filter: None,
        },
        point_lights: vec![PointLight {
            position: Vec3::new(-1.2, 1.0, 0.8),
            color: [0.2, 0.9, 0.3],
            intensity: 3.5,
            range: 6.0,
            casts_shadow: false,
        }],
        area_lights: vec![
            AreaLight::new(Vec3::new(-1.2, 1.4, 1.4), [0.5, 0.5], [0.2, 0.4, 1.0], 4.0)
                .with_rotation(scrim_math::spatial::quat_from_rotation_y(
                    std::f32::consts::PI,
                )),
        ],
        ..Frame::default()
    };
    // Opaque roof over left side (x = -1.2) so left receiver has shadow == 0 and receives ONLY
    // ambient IBL + point light + LTC area light.
    base.instances.push(Instance::new(
        1,
        "shadow_roof",
        Primitive::Cube {
            half_extents: Vec3::new(1.0, 0.1, 1.0),
        },
        Vec3::new(-1.2, 3.0, 0.0),
        Material::matte(0.2, 0.2, 0.2, 0.9),
    ));
    base.instances.push(Instance::new(
        2,
        "indirect_only_receiver",
        Primitive::Cube {
            half_extents: Vec3::new(0.55, 0.5, 0.55),
        },
        Vec3::new(-1.2, 0.5, 0.0),
        Material::matte(0.85, 0.85, 0.85, 0.85),
    ));
    // Pure emissive panel on the right (black albedo so direct sun contributes 0).
    let mut emissive_mat = Material::matte(0.0, 0.0, 0.0, 1.0);
    emissive_mat.emissive = [0.1, 0.9, 0.2];
    base.instances.push(Instance::new(
        3,
        "emissive_panel",
        Primitive::Cube {
            half_extents: Vec3::new(0.55, 0.5, 0.55),
        },
        Vec3::new(1.2, 0.5, 0.0),
        emissive_mat,
    ));

    let img_unfiltered = r.render(&base).expect("render unfiltered");

    let mut filtered = base.clone();
    // Pitch-black filter covering the entire scene horizontally at y = 4.0:
    // completely extinguishes direct sunlight while leaving indirect/local/emissive untouched!
    filtered.textures.insert(99, solid_srgb_tex([0, 0, 0, 255]));
    filtered.sun.light_filter = Some(DirectionalLightFilter::new(
        99,
        Vec3::new(0.0, 4.0, 0.0),
        Vec3::new(12.0, 0.0, 0.0),
        Vec3::new(0.0, 0.0, -12.0),
    ));
    let img_filtered = r.render(&filtered).expect("render black-filtered");

    // Sample the shadowed receiver (indirect IBL + point + area) and the emissive panel:
    // both MUST be bit-exact identical between unfiltered and pitch-black sun filter!
    let (ix, iy) = project_to_pixel(&cam, 160, 120, Vec3::new(-1.2, 0.5, 0.55));
    let (ex, ey) = project_to_pixel(&cam, 160, 120, Vec3::new(1.2, 0.5, 0.55));
    let indirect_u = mean_rgb_patch(&img_unfiltered, ix, iy, 2);
    let indirect_f = mean_rgb_patch(&img_filtered, ix, iy, 2);
    let emissive_u = mean_rgb_patch(&img_unfiltered, ex, ey, 2);
    let emissive_f = mean_rgb_patch(&img_filtered, ex, ey, 2);

    assert!(
        indirect_u[1] > 40.0 && indirect_u[2] > 40.0,
        "indirect/local receiver must be visibly lit, got {indirect_u:?}"
    );
    assert!(
        (indirect_u[0] - indirect_f[0]).abs() < 1.0
            && (indirect_u[1] - indirect_f[1]).abs() < 1.0
            && (indirect_u[2] - indirect_f[2]).abs() < 1.0,
        "sun filter must not perturb ambient IBL / point / LTC area lights: unfiltered={indirect_u:?} filtered={indirect_f:?}"
    );
    assert!(
        emissive_u[1] > 140.0
            && (emissive_u[0] - emissive_f[0]).abs() < 1.0
            && (emissive_u[1] - emissive_f[1]).abs() < 1.0
            && (emissive_u[2] - emissive_f[2]).abs() < 1.0,
        "sun filter must not perturb emissive surfaces: unfiltered={emissive_u:?} filtered={emissive_f:?}"
    );

    // Direct glossy specular + `sun_ibl` glint test: camera sees mirror-reflected sun on a glossy floor.
    let glint_cam = Camera {
        eye: Vec3::new(0.0, 2.0, 2.0),
        target: Vec3::new(0.0, 0.0, 0.0),
        up: Vec3::Y,
        fov_y_deg: 45.0,
        near: 0.1,
        far: 20.0,
    };
    let mut glint = Frame {
        camera: glint_cam.clone(),
        environment: Environment {
            sky_top: [0.05, 0.05, 0.05],
            sky_horizon: [0.05, 0.05, 0.05],
            ground_color: [0.02, 0.02, 0.02],
            ambient_intensity: 0.8,
            fog_density: 0.0,
            ..Environment::default()
        },
        sun: DirectionalLight {
            direction: Vec3::new(0.0, -1.0, 1.0), // shines toward +Z, reflecting straight into camera at (0,2,2)!
            color: [1.0, 1.0, 1.0],
            intensity: 3.0,
            casts_shadow: false,
            shadow_bounds: None,
            shadow_bias: None,
            shadow_cascade: None,
            light_filter: Some(DirectionalLightFilter::new(
                5,
                Vec3::new(0.0, 2.0, -2.0),
                Vec3::new(4.0, 0.0, 0.0),
                Vec3::new(0.0, 0.0, -4.0),
            )),
        },
        ..Frame::default()
    };
    glint.textures.insert(5, solid_srgb_tex([255, 0, 0, 255]));
    glint.instances.push(Instance::new(
        1,
        "glossy_plate",
        Primitive::Plane {
            half_extents: Vec2::new(3.0, 3.0),
            subdivisions: 1,
        },
        Vec3::ZERO,
        Material::metal(0.95, 0.95, 0.95, 0.12),
    ));
    let glint_img = r.render(&glint).expect("render glossy sun glint");
    let (gx, gy) = project_to_pixel(&glint_cam, 160, 120, Vec3::ZERO);
    let glint_rgb = mean_rgb_patch(&glint_img, gx, gy, 2);
    assert!(
        glint_rgb[0] > 170.0
            && glint_rgb[0] > glint_rgb[1] + 100.0
            && glint_rgb[0] > glint_rgb[2] + 100.0,
        "glossy specular + sun_ibl glint inside red filter must stay red without white leak, got {glint_rgb:?}"
    );
}

/// Verifies top-down PNG UV orientation (`v = 0` top -> `+v_axis`, `v = 1` bottom -> `-v_axis`)
/// and `one_sided = true` (sunward receiver stays white) vs `one_sided = false` (bi-directional).
#[test]
fn one_sided_vs_two_sided_and_top_down_uv_orientation() {
    let mut r = new_test_renderer(160, 120);
    // Sun shines horizontally along -Z through a vertical window at z = 0.
    let filter_one_sided = DirectionalLightFilter::new(
        1,
        Vec3::new(0.0, 2.0, 0.0),
        Vec3::new(2.0, 0.0, 0.0),
        Vec3::new(0.0, 2.0, 0.0),
    );
    let mut base = Frame {
        camera: Camera {
            eye: Vec3::new(0.0, 2.0, 0.8),
            target: Vec3::new(0.0, 2.0, -2.0),
            up: Vec3::Y,
            fov_y_deg: 65.0,
            near: 0.1,
            far: 20.0,
        },
        environment: dark_env(),
        sun: DirectionalLight {
            direction: Vec3::new(0.0, 0.0, -1.0),
            color: [1.0, 1.0, 1.0],
            intensity: 2.8,
            casts_shadow: false,
            shadow_bounds: None,
            shadow_bias: None,
            shadow_cascade: None,
            light_filter: Some(filter_one_sided),
        },
        ..Frame::default()
    };
    base.textures.insert(1, split_tb_red_green_tex());

    // Downstream upright white screen at z = -2.0 facing +Z (toward sun & camera).
    base.instances.push(Instance::new(
        1,
        "downstream_screen",
        Primitive::Cube {
            half_extents: Vec3::new(1.5, 1.5, 0.05),
        },
        Vec3::new(0.0, 2.0, -2.0),
        Material::matte(0.9, 0.9, 0.9, 0.9),
    ));

    let img_down = r.render(&base).expect("render downstream screen");
    let (tx, ty) = project_to_pixel(&base.camera, 160, 120, Vec3::new(0.0, 2.5, -1.95));
    let (bx, by) = project_to_pixel(&base.camera, 160, 120, Vec3::new(0.0, 1.5, -1.95));
    let top_rgb = mean_rgb_patch(&img_down, tx, ty, 2);
    let bot_rgb = mean_rgb_patch(&img_down, bx, by, 2);
    assert!(
        top_rgb[0] > 160.0 && top_rgb[0] > top_rgb[1] + 90.0,
        "top-half PNG row 0 must project onto upper +Y half of receiver, got {top_rgb:?}"
    );
    assert!(
        bot_rgb[1] > 160.0 && bot_rgb[1] > bot_rgb[0] + 90.0,
        "bottom-half PNG rows must project onto lower -Y half of receiver, got {bot_rgb:?}"
    );

    // Sunward upright white screen at z = +2.0 (behind aperture toward sun):
    // camera at z = +4.8 looks toward -Z at the sunward screen.
    let mut sunward = base.clone();
    sunward.camera = Camera {
        eye: Vec3::new(0.0, 2.0, 4.8),
        target: Vec3::new(0.0, 2.0, 2.0),
        up: Vec3::Y,
        fov_y_deg: 65.0,
        near: 0.1,
        far: 20.0,
    };
    sunward.instances.clear();
    sunward.instances.push(Instance::new(
        2,
        "sunward_screen",
        Primitive::Cube {
            half_extents: Vec3::new(1.5, 1.5, 0.05),
        },
        Vec3::new(0.0, 2.0, 2.0),
        Material::matte(0.9, 0.9, 0.9, 0.9),
    ));

    let img_one = r.render(&sunward).expect("render one-sided sunward");
    let (stx, sty) = project_to_pixel(&sunward.camera, 160, 120, Vec3::new(0.0, 2.5, 2.05));
    let one_top = mean_rgb_patch(&img_one, stx, sty, 2);
    assert!(
        one_top[0] > 170.0
            && one_top[1] > 170.0
            && one_top[2] > 170.0
            && (one_top[0] - one_top[1]).abs() < 10.0,
        "one_sided=true must leave sunward receiver unfiltered white, got {one_top:?}"
    );

    sunward.sun.light_filter = Some(filter_one_sided.with_one_sided(false));
    let img_two = r.render(&sunward).expect("render two-sided sunward");
    let two_top = mean_rgb_patch(&img_two, stx, sty, 2);
    assert!(
        two_top[0] > 160.0 && two_top[0] > two_top[1] + 90.0,
        "one_sided=false must project red upper half onto sunward receiver too, got {two_top:?}"
    );
}

/// Verifies planar reflections (Pass 0r) and baked octahedral reflection probes evaluate the
/// exact same world-space directional light filter, and that subsequent unfiltered frames on
/// the same renderer do not leak stale filter textures.
#[test]
fn planar_reflection_and_baked_probe_preserve_world_space_filter() {
    let mut r = new_test_renderer(160, 160);
    let cam = Camera {
        eye: Vec3::new(0.0, 1.4, 2.6),
        target: Vec3::new(0.0, 0.1, -2.0),
        up: Vec3::Y,
        fov_y_deg: 55.0,
        near: 0.1,
        far: 30.0,
    };
    let mut frame = Frame {
        camera: cam.clone(),
        environment: dark_env(),
        sun: DirectionalLight {
            direction: Vec3::new(0.0, -0.2, -1.0),
            color: [1.0, 1.0, 1.0],
            intensity: 3.0,
            casts_shadow: false,
            shadow_bounds: None,
            shadow_bias: None,
            shadow_cascade: None,
            light_filter: Some(DirectionalLightFilter::new(
                42,
                Vec3::new(0.0, 1.5, 0.0),
                Vec3::new(3.0, 0.0, 0.0),
                Vec3::new(0.0, 3.0, 0.0),
            )),
        },
        post_fx: PostFxConfig {
            hdr_pipeline: true,
            tonemap: TonemapMode::AgX,
            ..PostFxConfig::default()
        },
        planar_reflection: Some(PlanarReflectionConfig::new(0.0)),
        ..Frame::default()
    };
    frame
        .textures
        .insert(42, solid_srgb_tex([255, 20, 20, 255]));

    // Mirror floor at y = 0.
    let mut mirror = Material::matte(0.08, 0.08, 0.08, 0.04);
    mirror.reflection_strength = 0.95;
    frame.instances.push(Instance::new(
        1,
        "mirror_floor",
        Primitive::Plane {
            half_extents: Vec2::new(6.0, 6.0),
            subdivisions: 1,
        },
        Vec3::ZERO,
        mirror,
    ));
    // Vertical white matte pillar standing on floor at z = -2.0.
    frame.instances.push(Instance::new(
        2,
        "white_pillar",
        Primitive::Cube {
            half_extents: Vec3::new(0.7, 1.2, 0.25),
        },
        Vec3::new(0.0, 1.2, -2.0),
        Material::matte(0.92, 0.92, 0.92, 0.85),
    ));

    let img_red = r
        .render(&frame)
        .expect("render planar reflection with filter");
    // Direct view of pillar at y = +1.0, z = -1.75; mirrored view at y = -1.0, z = -1.75!
    let (px, py) = project_to_pixel(&cam, 160, 160, Vec3::new(0.0, 1.0, -1.75));
    let (mx, my) = project_to_pixel(&cam, 160, 160, Vec3::new(0.0, -0.75, -1.75));
    let direct_rgb = mean_rgb_patch(&img_red, px, py, 2);
    let mirror_rgb = mean_rgb_patch(&img_red, mx, my, 2);

    assert!(
        direct_rgb[0] > 150.0 && direct_rgb[0] > direct_rgb[2] + 80.0,
        "pillar must be red-tinted in main view, got {direct_rgb:?}"
    );
    assert!(
        mirror_rgb[0] > 100.0 && mirror_rgb[0] > mirror_rgb[2] + 60.0,
        "planar mirror reflection must show the same world-space red sun tint, got {mirror_rgb:?}"
    );

    // Swap texture key 42 in-place to blue without resizing planar reflection target:
    // Pass 0r `reflection_pass_shadow_bg` must rebuild and turn the reflected pillar blue.
    let mut blue_frame = frame.clone();
    blue_frame
        .textures
        .insert(42, solid_srgb_tex([20, 30, 255, 255]));
    let img_blue = r
        .render(&blue_frame)
        .expect("render planar reflection after in-place blue swap");
    let mirror_blue = mean_rgb_patch(&img_blue, mx, my, 2);
    assert!(
        mirror_blue[2] > 100.0 && mirror_blue[2] > mirror_blue[0] + 60.0,
        "Pass 0r reflection_pass_shadow_bg must update when filter key 42 swaps in-place to blue, got {mirror_blue:?}"
    );

    // Bake an octahedral reflection probe in front of the red-lit white pillar and verify
    // the baked probe captures strong red radiance (R >> B).
    let probe_spec = ReflectionProbeBakeSpec::new(Vec3::new(0.0, 1.0, -0.4))
        .with_face_size(32)
        .with_probe_size(32)
        .with_mip_levels(4);
    let probe_data = r
        .bake_reflection_probe(&frame, &probe_spec)
        .expect("bake reflection probe with sun light filter");
    let sampled = probe_data.sample_linear(Vec3::NEG_Z, 0.0);
    assert!(
        sampled[0] > 0.3 && sampled[0] > sampled[2] * 5.0,
        "baked reflection probe must capture red-filtered sun on pillar toward -Z, got {sampled:?}"
    );

    // Render unfiltered frame on the same renderer immediately after probe bake & Pass 0r:
    // both direct pillar and mirror reflection must snap back to neutral white!
    let mut unfiltered = frame.clone();
    unfiltered.sun.light_filter = None;
    let img_white = r
        .render(&unfiltered)
        .expect("render unfiltered after filter");
    let white_direct = mean_rgb_patch(&img_white, px, py, 2);
    let white_mirror = mean_rgb_patch(&img_white, mx, my, 2);
    assert!(
        white_direct[0] > 160.0 && (white_direct[0] - white_direct[2]).abs() < 10.0,
        "unfiltered pillar must return to neutral white, got {white_direct:?}"
    );
    assert!(
        white_mirror[0] > 100.0 && (white_mirror[0] - white_mirror[2]).abs() < 10.0,
        "unfiltered mirror reflection must return to neutral white, got {white_mirror:?}"
    );
}

/// Verifies same-key texture replacement, Srgb vs Linear filter interpretation, coexistence with
/// HDR AgX + 2-split CSM + SurfaceShader + MultiviewCapture, parallel-sun telemetry fallback,
/// and bit-exact default invariance (`light_filter: None`).
#[test]
fn reupload_color_space_coexistence_fallback_and_default_invariance() {
    let mut r = new_test_renderer(160, 120);
    let cam = Camera {
        eye: Vec3::new(0.0, 4.0, -2.0),
        target: Vec3::new(0.0, 0.0, -2.0),
        up: Vec3::NEG_Z,
        fov_y_deg: 55.0,
        near: 0.1,
        far: 30.0,
    };
    let mut base = Frame {
        camera: cam.clone(),
        environment: dark_env(),
        sun: DirectionalLight {
            direction: Vec3::new(0.0, -1.0, -1.0),
            color: [1.0, 1.0, 1.0],
            intensity: 2.5,
            casts_shadow: true,
            shadow_bounds: Some(Aabb {
                min: Vec3::new(-5.0, -1.0, -5.0),
                max: Vec3::new(5.0, 5.0, 5.0),
            }),
            shadow_bias: Some(DirectionalShadowBias::texel_default()),
            shadow_cascade: Some(DirectionalShadowCascadeConfig::new(5.0)),
            light_filter: None,
        },
        post_fx: PostFxConfig {
            hdr_pipeline: true,
            tonemap: TonemapMode::AgX,
            ..PostFxConfig::default()
        },
        ..Frame::default()
    };
    // Procedural SurfaceShader floor to prove full coexistence with eval_surface.
    base.surface_shaders.insert(
        1,
        SurfaceShaderData::new(
            "fn eval_surface(in: SurfaceInput) -> SurfaceOutput { \
                var out = surface_output_from_input(in); \
                out.albedo = vec3<f32>(0.88, 0.88, 0.88); \
                return out; \
            }",
        )
        .unwrap(),
    );
    base.instances.push(Instance::new(
        1,
        "surface_floor",
        Primitive::Plane {
            half_extents: Vec2::new(6.0, 6.0),
            subdivisions: 1,
        },
        Vec3::ZERO,
        Material::matte(0.5, 0.5, 0.5, 0.85).with_surface_shader(1, [[0.0; 4]; 4]),
    ));

    // Baseline render before any filter has ever been bound.
    let baseline_img = r.render(&base).expect("render baseline");

    let filter = DirectionalLightFilter::new(
        50,
        Vec3::new(0.0, 2.0, 0.0),
        Vec3::new(4.0, 0.0, 0.0),
        Vec3::new(0.0, 2.0, 0.0),
    );
    let (cx, cy) = project_to_pixel(&cam, 160, 120, Vec3::new(0.0, 0.0, -2.0));

    // 1. Same texture key (50) replaced in-place from red -> blue must trigger bind group rebuild.
    let mut f_red = base.clone();
    f_red
        .textures
        .insert(50, solid_srgb_tex([255, 20, 20, 255]));
    f_red.sun.light_filter = Some(filter);
    let img_red = r.render(&f_red).expect("render red key 50");
    let rgb_red = mean_rgb_patch(&img_red, cx, cy, 2);
    assert!(
        rgb_red[0] > 140.0 && rgb_red[0] > rgb_red[2] + 70.0,
        "red key 50 must tint SurfaceShader + HDR + CSM floor red, got {rgb_red:?}"
    );

    let mut f_blue = base.clone();
    f_blue
        .textures
        .insert(50, solid_srgb_tex([20, 30, 255, 255]));
    f_blue.sun.light_filter = Some(filter);
    let img_blue = r.render(&f_blue).expect("render blue key 50");
    let rgb_blue = mean_rgb_patch(&img_blue, cx, cy, 2);
    assert!(
        rgb_blue[2] > 140.0 && rgb_blue[2] > rgb_blue[0] + 70.0,
        "in-place pixel update on key 50 must switch floor to blue, got {rgb_blue:?}"
    );

    // 2. Srgb vs Linear mid-gray (128): Linear (~0.502) must be significantly brighter than Srgb (~0.216).
    let mut f_srgb_mid = base.clone();
    f_srgb_mid.textures.insert(
        50,
        TextureData::from_rgba_srgb(4, 4, [128, 128, 128, 255].repeat(16)).unwrap(),
    );
    f_srgb_mid.sun.light_filter = Some(filter);
    let rgb_srgb = mean_rgb_patch(&r.render(&f_srgb_mid).unwrap(), cx, cy, 2);

    let mut f_lin_mid = base.clone();
    f_lin_mid.textures.insert(
        50,
        TextureData::from_rgba_linear(4, 4, [128, 128, 128, 255].repeat(16)).unwrap(),
    );
    f_lin_mid.sun.light_filter = Some(filter);
    let rgb_lin = mean_rgb_patch(&r.render(&f_lin_mid).unwrap(), cx, cy, 2);
    assert!(
        rgb_lin[0] > rgb_srgb[0] + 25.0,
        "Linear 128 filter ({rgb_lin:?}) must transmit more light than Srgb 128 ({rgb_srgb:?})"
    );

    // 3. MultiviewCapture shares the active directional sun light filter across all views.
    let mut mv_renderer = new_test_renderer(120, 90);
    let mut mv = MultiviewCapture::new(MultiviewConfig {
        selection: InstanceSelection::IdRange(1..=1),
        isolate: false,
        width: 120,
        height: 90,
        cols: 2,
        pad: 2,
        max_ticks: 2,
        views: vec![
            ViewSpec {
                name: "top".into(),
                camera: ViewCamera::Absolute(cam.clone()),
            },
            ViewSpec {
                name: "angle".into(),
                camera: ViewCamera::Absolute(Camera {
                    eye: Vec3::new(0.0, 3.5, 0.5),
                    target: Vec3::new(0.0, 0.0, -2.0),
                    up: Vec3::Y,
                    fov_y_deg: 55.0,
                    near: 0.1,
                    far: 30.0,
                }),
            },
        ],
    })
    .expect("multiview init");
    mv.capture_frame(&mut mv_renderer, &f_red)
        .expect("multiview capture");
    let mv_out = mv.finish().expect("multiview finish");
    assert_eq!(mv_out.images.len(), 2);
    for (idx, tile) in mv_out.images.iter().enumerate() {
        let center = mean_rgb_patch(tile, tile.width() / 2, tile.height() / 2, 3);
        assert!(
            center[0] > 120.0 && center[0] > center[2] + 60.0,
            "multiview tile {idx} must preserve red sun filter, got {center:?}"
        );
    }

    // 4. Parallel-sun graceful fallback: telemetry records reason and pixels match unfiltered bit-exact.
    let mut parallel_unfiltered = base.clone();
    parallel_unfiltered.sun.direction = Vec3::new(1.0, -1.0, 0.0); // parallel to XY window at z=0!
    let parallel_base_img = r.render(&parallel_unfiltered).unwrap();

    let mut parallel_filtered = parallel_unfiltered.clone();
    parallel_filtered
        .textures
        .insert(50, solid_srgb_tex([255, 0, 0, 255]));
    parallel_filtered.sun.light_filter = Some(filter);
    let tel_parallel = r.frame_rendering_telemetry(&parallel_filtered);
    assert!(!tel_parallel.sun_light_filter_active);
    assert!(
        tel_parallel
            .sun_light_filter_fallback_reason
            .as_deref()
            .is_some_and(|s| s.contains("parallel")),
        "expected parallel fallback telemetry, got {tel_parallel:?}"
    );
    let parallel_img = r.render(&parallel_filtered).unwrap();
    assert_eq!(
        parallel_img.rgba(),
        parallel_base_img.rgba(),
        "parallel-sun fallback must match unfiltered frame bit-identically"
    );

    // 5. Zero sun intensity disables filter cleanly with no error fallback reason.
    let mut zero_sun = f_red.clone();
    zero_sun.sun.intensity = 0.0;
    let tel_zero = r.frame_rendering_telemetry(&zero_sun);
    assert!(!tel_zero.sun_light_filter_active);
    assert_eq!(tel_zero.sun_light_filter_fallback_reason, None);

    // 6. Bit-exact stateless invariance: rendering `base` (light_filter: None) AFTER filtered
    // renders on the same Renderer must match `baseline_img` byte-for-byte.
    let post_img = r.render(&base).expect("render baseline post-filter");
    assert_eq!(
        post_img.rgba(),
        baseline_img.rgba(),
        "stateless renderer invariant violated: light_filter: None drifted after filtered renders"
    );
}

/// Verifies HDR Pass 1b screen-space refraction (`refraction_shadow_bind_group`) binds and
/// dynamically rebuilds `@group(1) @binding(11)` when `sun.light_filter` changes in place.
#[test]
fn refraction_pass_1b_tracks_sun_light_filter_updates() {
    use crate::ir::TransmissionConfig;

    let mut r = new_test_renderer(160, 120);
    let cam = Camera {
        eye: Vec3::new(0.0, 1.5, 3.0),
        target: Vec3::new(0.0, 1.5, -1.0),
        up: Vec3::Y,
        fov_y_deg: 50.0,
        near: 0.1,
        far: 20.0,
    };
    let filter = DirectionalLightFilter::new(
        77,
        Vec3::new(0.0, 1.5, 1.0),
        Vec3::new(4.0, 0.0, 0.0),
        Vec3::new(0.0, 4.0, 0.0),
    );
    let mut frame = Frame {
        camera: cam.clone(),
        environment: dark_env(),
        sun: DirectionalLight {
            direction: Vec3::new(0.0, 0.0, -1.0),
            color: [1.0, 1.0, 1.0],
            intensity: 3.0,
            casts_shadow: false,
            shadow_bounds: None,
            shadow_bias: None,
            shadow_cascade: None,
            light_filter: Some(filter),
        },
        post_fx: PostFxConfig {
            hdr_pipeline: true,
            tonemap: TonemapMode::AgX,
            ..PostFxConfig::default()
        },
        ..Frame::default()
    };
    frame
        .textures
        .insert(77, solid_srgb_tex([255, 20, 20, 255]));
    // Opaque backdrop behind the transmissive pane.
    frame.instances.push(Instance::new(
        1,
        "backdrop",
        Primitive::Cube {
            half_extents: Vec3::new(2.5, 2.5, 0.1),
        },
        Vec3::new(0.0, 1.5, -1.5),
        Material::matte(0.85, 0.85, 0.85, 0.9),
    ));
    // Partially transmissive frosted panel routed through Pass 1b (`refraction_shadow_bind_group`),
    // keeping 50% opaque diffuse contribution so its own direct sun shading uses binding 11 directly.
    let trans_mat = Material::matte(0.9, 0.9, 0.9, 0.6)
        .with_transmission(TransmissionConfig::new(0.5, 1.5, 0.2));
    frame.instances.push(Instance::new(
        2,
        "frosted_pane",
        Primitive::Cube {
            half_extents: Vec3::new(0.9, 0.9, 0.08),
        },
        Vec3::new(0.0, 1.5, 0.0),
        trans_mat,
    ));

    let img_red = r.render(&frame).expect("render Pass 1b with red filter");
    assert_eq!(r.last_render_stats().unwrap().refraction_passes, 1);
    let (cx, cy) = project_to_pixel(&cam, 160, 120, Vec3::new(0.0, 1.5, 0.08));
    let rgb_red = mean_rgb_patch(&img_red, cx, cy, 3);
    assert!(
        rgb_red[0] > 140.0 && rgb_red[0] > rgb_red[2] + 70.0,
        "Pass 1b refractive surface must see red filter, got {rgb_red:?}"
    );

    // Swap filter texture 77 in-place to blue without resizing HDR targets:
    // `refraction_shadow_bind_group` must rebuild and switch to blue.
    let mut frame_blue = frame.clone();
    frame_blue
        .textures
        .insert(77, solid_srgb_tex([20, 30, 255, 255]));
    let img_blue = r
        .render(&frame_blue)
        .expect("render Pass 1b with blue filter");
    assert_eq!(r.last_render_stats().unwrap().refraction_passes, 1);
    let rgb_blue = mean_rgb_patch(&img_blue, cx, cy, 3);
    assert!(
        rgb_blue[2] > 140.0 && rgb_blue[2] > rgb_blue[0] + 70.0,
        "Pass 1b refraction_shadow_bind_group must update when filter key 77 changes to blue, got {rgb_blue:?}"
    );
}
