use super::*;
use crate::image::RenderedImage;
use crate::ir::{
    AreaLight, Camera, DirectionalLight, DirectionalLightFilter, Environment, Frame, Instance,
    Material, PlanarReflectionConfig, PostFxConfig, Primitive, ReflectionProbeBakeSpec,
    SurfaceFieldConfig, TextureData, TonemapMode, TransmissionConfig,
};
use crate::mesh::Aabb;
use crate::multiview::{
    InstanceSelection, MultiviewCapture, MultiviewConfig, ViewCamera, ViewSpec,
};
use crate::surface_shader::SurfaceShaderData;
use scrim_core::glam::{Quat, Vec2, Vec3};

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

fn mean_rgba_patch(img: &RenderedImage, cx: u32, cy: u32, radius: u32) -> [f32; 4] {
    let mut sum = [0.0f64; 4];
    let mut count = 0u64;
    let x0 = cx.saturating_sub(radius);
    let x1 = (cx + radius).min(img.width().saturating_sub(1));
    let y0 = cy.saturating_sub(radius);
    let y1 = (cy + radius).min(img.height().saturating_sub(1));
    for y in y0..=y1 {
        for x in x0..=x1 {
            let p = img.pixel(x, y).expect("in-bounds pixel");
            for c in 0..4 {
                sum[c] += f64::from(p[c]);
            }
            count += 1;
        }
    }
    assert!(count > 0, "empty pixel patch at ({cx}, {cy})");
    [
        (sum[0] / count as f64) as f32,
        (sum[1] / count as f64) as f32,
        (sum[2] / count as f64) as f32,
        (sum[3] / count as f64) as f32,
    ]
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

fn solid_linear_tex(rgba: [u8; 4]) -> TextureData {
    TextureData::from_rgba_linear(4, 4, rgba.repeat(16)).unwrap()
}

fn striped_stone_albedo_srgb() -> TextureData {
    // High-contrast vertical stripes in mesh-local U so rotating a stone 90° visibly flips stripe direction.
    let w = 32u32;
    let h = 32u32;
    let mut pixels = Vec::with_capacity((w * h * 4) as usize);
    for _y in 0..h {
        for x in 0..w {
            let bright = (x / 8) % 2 == 0;
            let c = if bright { 235 } else { 45 };
            pixels.extend_from_slice(&[c, c, c, 255]);
        }
    }
    TextureData::from_rgba_srgb(w, h, pixels).unwrap()
}

fn subtle_normal_linear() -> TextureData {
    TextureData::from_rgba_linear(4, 4, [132u8, 124, 255, 255].repeat(16)).unwrap()
}

/// Issue #224 primary contract:
/// Two differently rotated stone slabs (`0°` and `90°`), each with its own repeating sRGB albedo
/// and linear normal map, plus a third rotated slab extending beyond the field domain, sample ONE
/// shared world-space `SurfaceFieldConfig::world_xz` linear grid via `SurfaceInput.field`.
/// The field is smooth across the world seam regardless of mesh rotation, clamps cleanly outside
/// the grid, and leaves each stone's local repeating texture UVs untouched.
#[test]
fn shared_surface_field_crosses_rotated_stones_seam_with_distinct_uvs_and_clamps_edges() {
    let mut r = new_test_renderer(256, 256);
    let cam = Camera {
        eye: Vec3::new(0.25, 7.5, 0.001),
        target: Vec3::new(0.25, 0.0, 0.0),
        up: Vec3::NEG_Z,
        fov_y_deg: 55.0,
        near: 0.1,
        far: 40.0,
    };

    // 32x32 linear simulation grid over world XZ [-2, 2] x [-2, 2]:
    //   R = smooth depth ramp left(255) -> right(0)
    //   G = smooth flow ramp top(-Z=0) -> bottom(+Z=255)
    //   B = right-edge marker ramp left(0) -> right(255)
    //   A = heat band (255 for z > 0, 0 for z <= 0) — pure linear data, NOT opacity!
    let w = 32u32;
    let h = 32u32;
    let mut grid = Vec::with_capacity((w * h * 4) as usize);
    for y in 0..h {
        let fy = (y as f32 + 0.5) / (h as f32);
        for x in 0..w {
            let fx = (x as f32 + 0.5) / (w as f32);
            let r_ch = ((1.0 - fx) * 255.0).round() as u8;
            let g_ch = (fy * 255.0).round() as u8;
            let b_ch = (fx * 255.0).round() as u8;
            let a_ch = if fy > 0.5 { 240 } else { 0 };
            grid.extend_from_slice(&[r_ch, g_ch, b_ch, a_ch]);
        }
    }
    let field_tex = TextureData::from_rgba_linear(w, h, grid).unwrap();

    // Pure field readout shader (emissive = in.field.rgb, albedo = 0) so lighting cancels out.
    let field_readout_shader = SurfaceShaderData::new(
        r#"
fn eval_surface(in: SurfaceInput) -> SurfaceOutput {
    var out = surface_output_from_input(in);
    out.albedo = vec3<f32>(0.0);
    out.emissive = in.field.rgb;
    return out;
}
"#,
    )
    .unwrap();

    // Combined shader: keeps stone's own repeating local UV grain (base_albedo) + adds world heat (in.field.a).
    let combined_shader = SurfaceShaderData::new(
        r#"
fn eval_surface(in: SurfaceInput) -> SurfaceOutput {
    var out = surface_output_from_input(in);
    out.albedo = in.base_albedo;
    out.emissive = vec3<f32>(in.field.a * 1.2, 0.0, 0.0);
    return out;
}
"#,
    )
    .unwrap();

    let mut frame = Frame {
        camera: cam.clone(),
        environment: dark_env(),
        sun: DirectionalLight {
            direction: Vec3::new(0.0, -1.0, 0.0),
            color: [1.0, 1.0, 1.0],
            intensity: 1.5,
            casts_shadow: false,
            ..DirectionalLight::default()
        },
        ..Frame::default()
    };
    frame.textures.insert(1, striped_stone_albedo_srgb());
    frame.textures.insert(2, subtle_normal_linear());
    frame.textures.insert(10, field_tex);
    frame.surface_shaders.insert(1, field_readout_shader);
    frame.surface_shaders.insert(2, combined_shader);
    frame.surface_field = Some(SurfaceFieldConfig::world_xz(10, [-2.0, -2.0], [2.0, 2.0]));

    let stone_mat_readout = Material::matte(1.0, 1.0, 1.0, 0.8)
        .with_base_color_texture(1, [2.0, 2.0], [0.0, 0.0])
        .with_normal_texture(2, 0.5)
        .with_surface_shader(1, [[0.0; 4]; 4]);

    // Stone A: x in [-2, 0], rotation 0°
    let stone_a = Instance::new(
        1,
        "stone_a",
        Primitive::Cube {
            half_extents: Vec3::new(1.0, 0.1, 1.5),
        },
        Vec3::new(-1.0, -0.1, 0.0),
        stone_mat_readout,
    );
    // Stone B: x in [0, 2], rotated 90° around Y (half_extents swapped so world footprint is [0, 2] x [-1.5, 1.5])
    let mut stone_b = Instance::new(
        2,
        "stone_b",
        Primitive::Cube {
            half_extents: Vec3::new(1.5, 0.1, 1.0),
        },
        Vec3::new(1.0, -0.1, 0.0),
        stone_mat_readout,
    );
    stone_b.rotation = scrim_math::spatial::quat_from_rotation_y(std::f32::consts::FRAC_PI_2);
    // Stone C: rotated 37° extending beyond x = +2.0 to verify ClampToEdge outside field bounds.
    let mut stone_c = Instance::new(
        3,
        "stone_c_outside",
        Primitive::Cube {
            half_extents: Vec3::new(0.8, 0.1, 0.8),
        },
        Vec3::new(2.7, -0.1, 0.0),
        stone_mat_readout,
    );
    stone_c.rotation = scrim_math::spatial::quat_from_rotation_y(0.645_771_8);

    frame.instances.push(stone_a.clone());
    frame.instances.push(stone_b.clone());
    frame.instances.push(stone_c);

    let telemetry = r.frame_rendering_telemetry(&frame);
    assert!(telemetry.surface_field_active);

    let img = r.render(&frame).unwrap();

    // Sample left of domain (on stone A), across the seam (stone A x=-0.12 vs stone B x=+0.12),
    // right inside domain (on stone B), and outside domain (on stone C x=+2.7).
    let p_left = project_to_pixel(&cam, 256, 256, Vec3::new(-1.6, 0.0, 0.0));
    let p_seam_a = project_to_pixel(&cam, 256, 256, Vec3::new(-0.12, 0.0, 0.0));
    let p_seam_b = project_to_pixel(&cam, 256, 256, Vec3::new(0.12, 0.0, 0.0));
    let p_right = project_to_pixel(&cam, 256, 256, Vec3::new(1.6, 0.0, 0.0));
    let p_outside = project_to_pixel(&cam, 256, 256, Vec3::new(2.7, 0.0, 0.0));

    let c_left = mean_rgba_patch(&img, p_left.0, p_left.1, 2);
    let c_seam_a = mean_rgba_patch(&img, p_seam_a.0, p_seam_a.1, 2);
    let c_seam_b = mean_rgba_patch(&img, p_seam_b.0, p_seam_b.1, 2);
    let c_right = mean_rgba_patch(&img, p_right.0, p_right.1, 2);
    let c_outside = mean_rgba_patch(&img, p_outside.0, p_outside.1, 2);

    // Left is high-R / low-B; right is low-R / high-B.
    assert!(
        c_left[0] > c_left[2] + 90.0,
        "left of grid should be high R / low B, got {c_left:?}"
    );
    assert!(
        c_right[2] > c_right[0] + 90.0,
        "right of grid should be high B / low R, got {c_right:?}"
    );
    // Seam across rotated Stone A (0°) and Stone B (90°) is smooth and continuous in R, G, and B!
    assert!(
        (c_seam_a[0] - c_seam_b[0]).abs() < 24.0
            && (c_seam_a[1] - c_seam_b[1]).abs() < 12.0
            && (c_seam_a[2] - c_seam_b[2]).abs() < 24.0,
        "world-space field must cross rotated seam smoothly: seam_a={c_seam_a:?}, seam_b={c_seam_b:?}"
    );
    // Outside domain (x = +2.7 > +2.0) clamps to right-edge texel (low R, high B, mid G).
    assert!(
        c_outside[2] > c_outside[0] + 120.0 && c_outside[1] > 100.0,
        "outside domain must clamp cleanly to right edge, got {c_outside:?}"
    );
    // Verify G channel ramps along world Z (north z=-1.2 vs south z=+1.2 on rotated Stone B).
    let p_north = project_to_pixel(&cam, 256, 256, Vec3::new(1.0, 0.0, -1.2));
    let p_south = project_to_pixel(&cam, 256, 256, Vec3::new(1.0, 0.0, 1.2));
    let c_north = mean_rgba_patch(&img, p_north.0, p_north.1, 2);
    let c_south = mean_rgba_patch(&img, p_south.0, p_south.1, 2);
    assert!(
        c_south[1] > c_north[1] + 60.0,
        "G channel must ramp along world Z even on 90°-rotated Stone B: north={c_north:?}, south={c_south:?}"
    );

    // Part 2: Switch to combined shader that preserves each stone's local repeating stripe grain
    // while overlaying the shared world-space `in.field.a` heat band (z > 0).
    let mut combined_frame = frame.clone();
    combined_frame.instances.truncate(2);
    for inst in &mut combined_frame.instances {
        inst.material.surface_shader = Some(2);
    }
    let img_comb = r.render(&combined_frame).unwrap();
    // On Stone A (0°), stripes vary along X at fixed Z = -0.7 (cool half, field.a == 0).
    let mut a_min_g = 255.0_f32;
    let mut a_max_g = 0.0_f32;
    for step in 0..24 {
        let wx = -1.8 + (step as f32) * (1.6 / 23.0);
        let (px, py) = project_to_pixel(&cam, 256, 256, Vec3::new(wx, 0.0, -0.7));
        let g = f32::from(img_comb.pixel(px, py).unwrap()[1]);
        a_min_g = scrim_math::dmath::min(a_min_g, g);
        a_max_g = scrim_math::dmath::max(a_max_g, g);
    }
    assert!(
        a_max_g - a_min_g > 60.0,
        "Stone A must preserve its own repeating local-UV albedo stripes (range {a_min_g}..{a_max_g})"
    );
    // On Stone B (90°), stripes run along Z (rotated!) while the world heat band lights z = +0.7 red on BOTH stones.
    let mut b_min_g = 255.0_f32;
    let mut b_max_g = 0.0_f32;
    for step in 0..24 {
        let wz = -1.3 + (step as f32) * (1.1 / 23.0);
        let (px, py) = project_to_pixel(&cam, 256, 256, Vec3::new(1.0, 0.0, wz));
        let g = f32::from(img_comb.pixel(px, py).unwrap()[1]);
        b_min_g = scrim_math::dmath::min(b_min_g, g);
        b_max_g = scrim_math::dmath::max(b_max_g, g);
    }
    assert!(
        b_max_g - b_min_g > 60.0,
        "90°-rotated Stone B must preserve its own rotated repeating local-UV stripes (range {b_min_g}..{b_max_g})"
    );
    let hot_a = project_to_pixel(&cam, 256, 256, Vec3::new(-0.3, 0.0, 0.7));
    let cool_a = project_to_pixel(&cam, 256, 256, Vec3::new(-0.3, 0.0, -0.7));
    let hot_b = project_to_pixel(&cam, 256, 256, Vec3::new(0.3, 0.0, 0.7));
    let cool_b = project_to_pixel(&cam, 256, 256, Vec3::new(0.3, 0.0, -0.7));
    let ca_hot = mean_rgba_patch(&img_comb, hot_a.0, hot_a.1, 3);
    let ca_cool = mean_rgba_patch(&img_comb, cool_a.0, cool_a.1, 3);
    let cb_hot = mean_rgba_patch(&img_comb, hot_b.0, hot_b.1, 3);
    let cb_cool = mean_rgba_patch(&img_comb, cool_b.0, cool_b.1, 3);
    assert!(
        (ca_hot[0] - ca_hot[2]) > (ca_cool[0] - ca_cool[2]) + 70.0
            && (cb_hot[0] - cb_hot[2]) > (cb_cool[0] - cb_cool[2]) + 70.0,
        "shared field.a heat band must warm both stones across the seam: a_hot={ca_hot:?} a_cool={ca_cool:?} b_hot={cb_hot:?} b_cool={cb_cool:?}"
    );
}

/// Verifies dynamic same-key updates (`60 Hz` grid updates), zero material bind-group eviction,
/// instanced draw coalescing, strict opacity when `field.a == 0` (even with `transparent_background`),
/// frozen-draw bit-exact determinism, and clean reset to `vec4(0.0)` when `surface_field = None`.
#[test]
fn dynamic_same_key_updates_stay_opaque_preserve_material_groups_and_frozen_draw_is_bit_exact() {
    let mut r = new_test_renderer(160, 160);
    let cam = Camera {
        eye: Vec3::new(0.0, 5.0, 0.01),
        target: Vec3::ZERO,
        up: Vec3::NEG_Z,
        fov_y_deg: 50.0,
        near: 0.1,
        far: 30.0,
    };

    let shader = SurfaceShaderData::new(
        r#"
fn eval_surface(in: SurfaceInput) -> SurfaceOutput {
    var out = surface_output_from_input(in);
    out.albedo = vec3<f32>(0.0);
    out.emissive = in.field.rgb;
    return out;
}
"#,
    )
    .unwrap();

    let mut frame = Frame {
        camera: cam.clone(),
        environment: Environment {
            transparent_background: true,
            ..dark_env()
        },
        sun: DirectionalLight {
            color: [1.0, 1.0, 1.0],
            casts_shadow: true,
            ..DirectionalLight::default()
        },
        ..Frame::default()
    };
    frame.textures.insert(1, striped_stone_albedo_srgb());
    // Linear field key 7 has A = 0 everywhere — must NEVER make opaque meshes translucent!
    frame.textures.insert(7, solid_linear_tex([255, 0, 0, 0]));
    frame.surface_shaders.insert(1, shader);
    frame.surface_field = Some(SurfaceFieldConfig::world_xz(7, [-3.0, -3.0], [3.0, 3.0]));

    let mat = Material::matte(1.0, 1.0, 1.0, 0.7)
        .with_base_color_texture(1, [1.0, 1.0], [0.0, 0.0])
        .with_surface_shader(1, [[0.0; 4]; 4]);
    let stone_mat_key = texture::material_key(&mat);

    // Three identical-primitive stones sharing `mat` must coalesce into 1 instanced main draw!
    for (i, x) in [-1.2_f32, 0.0, 1.2].into_iter().enumerate() {
        frame.instances.push(Instance::new(
            (i + 1) as u64,
            format!("stone_{i}"),
            Primitive::Cube {
                half_extents: Vec3::new(0.45, 0.1, 0.45),
            },
            Vec3::new(x, -0.1, 0.0),
            mat,
        ));
    }

    let img_red = r.render(&frame).unwrap();
    let stats_red = r.last_render_stats().unwrap().clone();
    assert_eq!(
        stats_red.translucent_draws, 0,
        "field A=0 must never classify opaque meshes as translucent"
    );
    assert_eq!(
        stats_red.opaque_draws, 1,
        "shared surface_field must preserve instanced draw coalescing"
    );
    assert_eq!(stats_red.main_draws, 1);
    assert_eq!(
        stats_red.shadow_draws, 1,
        "opaque stones must retain shadow casting"
    );
    assert!(r.textures.has_group(stone_mat_key));

    let p_center = project_to_pixel(&cam, 160, 160, Vec3::ZERO);
    let px_red = mean_rgba_patch(&img_red, p_center.0, p_center.1, 2);
    assert!(
        px_red[0] > 180.0 && px_red[0] > px_red[2] + 150.0 && (px_red[3] - 255.0).abs() < 0.5,
        "Frame 1 must render solid opaque red with alpha=255, got {px_red:?}"
    );
    // Background corner outside stones must remain transparent (alpha == 0).
    assert_eq!(img_red.pixel(2, 2).unwrap()[3], 0);

    // Update SAME texture key 7 in-place to blue (R=0, G=0, B=255, A=128) — material group stays cached!
    frame.textures.insert(7, solid_linear_tex([0, 0, 255, 128]));
    let img_blue_a = r.render(&frame).unwrap();
    assert!(
        r.textures.has_group(stone_mat_key),
        "updating surface_field key 7 must not invalidate unrelated material bind groups"
    );
    let px_blue = mean_rgba_patch(&img_blue_a, p_center.0, p_center.1, 2);
    assert!(
        px_blue[2] > 180.0 && px_blue[2] > px_blue[0] + 150.0 && (px_blue[3] - 255.0).abs() < 0.5,
        "Frame 2 must immediately reflect same-key update to blue, got {px_blue:?}"
    );

    // Frozen second render on same renderer must be bit-for-bit identical!
    let img_blue_b = r.render(&frame).unwrap();
    assert_eq!(img_blue_a.rgba(), img_blue_b.rgba());

    // Clearing surface_field to None resets SurfaceInput.field to vec4(0.0) and matches a fresh renderer.
    let mut off_frame = frame.clone();
    off_frame.surface_field = None;
    assert!(!r.frame_rendering_telemetry(&off_frame).surface_field_active);
    let img_off_reused = r.render(&off_frame).unwrap();
    let px_off = mean_rgba_patch(&img_off_reused, p_center.0, p_center.1, 2);
    // With field = vec4(0.0), emissive is 0 so only neutral gray sun specular remains (R ~= G ~= B << 180).
    assert!(
        px_off[0] < 40.0 && (px_off[0] - px_off[2]).abs() < 3.0 && (px_off[3] - 255.0).abs() < 0.5,
        "surface_field=None must deliver vec4(0.0) while keeping stone opaque, got {px_off:?}"
    );

    let mut fresh = new_test_renderer(160, 160);
    let img_off_fresh = fresh.render(&off_frame).unwrap();
    assert_eq!(img_off_reused.rgba(), img_off_fresh.rgba());
}

/// Verifies world-space `surface_field` propagation through Pass 0r planar reflections,
/// Pass 1b HDR screen-space refraction, `bake_reflection_probe`, `MultiviewCapture`,
/// and non-XZ tilted 3D planar mappings.
#[test]
fn surface_field_works_in_planar_reflection_hdr_refraction_baked_probe_and_multiview() {
    let mut r = new_test_renderer(192, 192);
    let field_emissive_shader = SurfaceShaderData::new(
        r#"
fn eval_surface(in: SurfaceInput) -> SurfaceOutput {
    var out = surface_output_from_input(in);
    out.albedo = vec3<f32>(0.0);
    out.emissive = in.field.rgb * 1.4;
    return out;
}
"#,
    )
    .unwrap();

    // 1. Pass 0r planar mirror reflecting a field-driven vertical wall (using a tilted 3D XY domain!).
    let mirror_cam = Camera {
        eye: Vec3::new(0.0, 2.2, 4.5),
        target: Vec3::new(0.0, 0.2, -2.0),
        up: Vec3::Y,
        fov_y_deg: 55.0,
        near: 0.1,
        far: 40.0,
    };
    let mut mirror_frame = Frame {
        camera: mirror_cam.clone(),
        environment: dark_env(),
        sun: DirectionalLight {
            intensity: 0.0,
            casts_shadow: false,
            ..DirectionalLight::default()
        },
        planar_reflection: Some(PlanarReflectionConfig {
            plane_y: 0.0,
            resolution_scale: 1.0,
            clip_bias: 0.02,
            distortion_scale: 0.0,
            filter_mips: 0,
        }),
        ..Frame::default()
    };
    mirror_frame
        .textures
        .insert(20, solid_linear_tex([255, 16, 16, 255]));
    mirror_frame
        .surface_shaders
        .insert(1, field_emissive_shader.clone());
    // Vertical XY domain spanning x in [-2, 2], y in [0, 3] at z = -2.0.
    mirror_frame.surface_field = Some(SurfaceFieldConfig::new(
        20,
        Vec3::new(-2.0, 0.0, -2.0),
        Vec3::new(4.0, 0.0, 0.0),
        Vec3::new(0.0, 3.0, 0.0),
    ));
    // Bright chrome mirror floor at y = 0 (high metallic F0 reflects full field color).
    let mut mirror_mat = Material::matte(0.95, 0.95, 0.95, 0.04);
    mirror_mat.metallic = 1.0;
    mirror_mat.reflection_strength = 1.0;
    mirror_frame.instances.push(Instance::new(
        1,
        "mirror",
        Primitive::Plane {
            half_extents: Vec2::new(6.0, 6.0),
            subdivisions: 2,
        },
        Vec3::ZERO,
        mirror_mat,
    ));
    // Field-driven emissive board standing above the mirror at z = -2.0, y in [0.4, 2.4].
    mirror_frame.instances.push(Instance::new(
        2,
        "board",
        Primitive::Cube {
            half_extents: Vec3::new(1.5, 1.0, 0.1),
        },
        Vec3::new(0.0, 1.4, -2.0),
        Material::matte(1.0, 1.0, 1.0, 0.8).with_surface_shader(1, [[0.0; 4]; 4]),
    ));

    let img_refl_red = r.render(&mirror_frame).unwrap();
    // Reflected point of (0, 1.4, -2.0) across y = 0 is (0, -1.4, -2.0).
    let p_refl = project_to_pixel(&mirror_cam, 192, 192, Vec3::new(0.0, -1.4, -2.0));
    let c_refl_red = mean_rgba_patch(&img_refl_red, p_refl.0, p_refl.1, 2);
    assert!(
        c_refl_red[0] > c_refl_red[1] + 90.0 && c_refl_red[0] > 140.0,
        "Pass 0r planar reflection must reflect red surface_field board, got {c_refl_red:?}"
    );

    // Update same key 20 to green -> Pass 0r reflection_pass_shadow_bg MUST update immediately!
    mirror_frame
        .textures
        .insert(20, solid_linear_tex([16, 255, 16, 255]));
    let img_refl_green = r.render(&mirror_frame).unwrap();
    let c_refl_green = mean_rgba_patch(&img_refl_green, p_refl.0, p_refl.1, 2);
    assert!(
        c_refl_green[1] > c_refl_green[0] + 90.0 && c_refl_green[1] > 140.0,
        "Pass 0r planar reflection must update on same-key field change to green, got {c_refl_green:?}"
    );

    // 2. Pass 1b HDR refraction (`refraction_shadow_bind_group`) tracks same-key surface_field updates!
    assert!(
        r.hdr_supported(),
        "test adapter must support HDR so Pass 1b surface_field test is non-vacuous"
    );
    {
        let mut refr_frame = Frame {
            camera: Camera {
                eye: Vec3::new(0.0, 1.0, 4.0),
                target: Vec3::new(0.0, 1.0, 0.0),
                up: Vec3::Y,
                fov_y_deg: 50.0,
                near: 0.1,
                far: 30.0,
            },
            environment: dark_env(),
            sun: DirectionalLight {
                intensity: 0.0,
                casts_shadow: false,
                ..DirectionalLight::default()
            },
            post_fx: PostFxConfig {
                hdr_pipeline: true,
                tonemap: TonemapMode::Aces,
                ..PostFxConfig::default()
            },
            ..Frame::default()
        };
        refr_frame
            .textures
            .insert(30, solid_linear_tex([255, 10, 10, 255]));
        refr_frame
            .surface_shaders
            .insert(1, field_emissive_shader.clone());
        refr_frame.surface_field = Some(SurfaceFieldConfig::world_xz(30, [-3.0, -3.0], [3.0, 3.0]));
        // Opaque backdrop at z = -2 so Pass 1a -> snapshot -> Pass 1b executes.
        refr_frame.instances.push(Instance::new(
            1,
            "backdrop",
            Primitive::Cube {
                half_extents: Vec3::new(4.0, 4.0, 0.1),
            },
            Vec3::new(0.0, 1.0, -2.0),
            Material::matte(0.05, 0.05, 0.05, 0.9),
        ));
        // Transmissive panel routed through Pass 1b (`refraction_shadow_bind_group`) with surface shader.
        let mut glass_mat = Material::matte(1.0, 1.0, 1.0, 0.2)
            .with_transmission(TransmissionConfig {
                factor: 0.6,
                ior: 1.33,
                thickness: 0.2,
                attenuation_color: [1.0, 1.0, 1.0],
                attenuation_distance: None,
            })
            .with_surface_shader(1, [[0.0; 4]; 4]);
        glass_mat.albedo = [0.2, 0.2, 0.2, 1.0];
        refr_frame.instances.push(Instance::new(
            2,
            "refr_panel",
            Primitive::Cube {
                half_extents: Vec3::new(1.5, 1.5, 0.05),
            },
            Vec3::new(0.0, 1.0, 0.0),
            glass_mat,
        ));
        let img_1b_red = r.render(&refr_frame).unwrap();
        assert_eq!(r.last_render_stats().unwrap().refraction_passes, 1);
        let c_1b_red = mean_rgba_patch(&img_1b_red, 96, 96, 3);
        assert!(
            c_1b_red[0] > c_1b_red[2] + 80.0,
            "Pass 1b refractive panel must read red surface_field, got {c_1b_red:?}"
        );

        refr_frame
            .textures
            .insert(30, solid_linear_tex([10, 10, 255, 255]));
        let img_1b_blue = r.render(&refr_frame).unwrap();
        let c_1b_blue = mean_rgba_patch(&img_1b_blue, 96, 96, 3);
        assert!(
            c_1b_blue[2] > c_1b_blue[0] + 80.0,
            "Pass 1b refraction_shadow_bind_group must update on same-key field change to blue, got {c_1b_blue:?}"
        );
    }

    // 3. Baked reflection probe captures world-space surface_field and updates on same-key change!
    let mut probe_scene = Frame {
        environment: dark_env(),
        sun: DirectionalLight {
            intensity: 0.0,
            casts_shadow: false,
            ..DirectionalLight::default()
        },
        ..Frame::default()
    };
    probe_scene
        .textures
        .insert(40, solid_linear_tex([255, 10, 10, 255]));
    probe_scene
        .surface_shaders
        .insert(1, field_emissive_shader.clone());
    probe_scene.surface_field = Some(SurfaceFieldConfig::world_xz(40, [-5.0, -5.0], [5.0, 5.0]));
    // Enclose probe center (0, 1, 0) with a large field-driven emissive wall on -Z.
    probe_scene.instances.push(Instance::new(
        1,
        "field_wall",
        Primitive::Cube {
            half_extents: Vec3::new(4.0, 4.0, 0.2),
        },
        Vec3::new(0.0, 1.0, -3.0),
        Material::matte(1.0, 1.0, 1.0, 0.8).with_surface_shader(1, [[0.0; 4]; 4]),
    ));
    let spec = ReflectionProbeBakeSpec::new(Vec3::new(0.0, 1.0, 0.0))
        .with_face_size(32)
        .with_probe_size(32)
        .with_mip_levels(4);
    let probe_red = r.bake_reflection_probe(&probe_scene, &spec).unwrap();
    let sample_red = probe_red.sample_linear(Vec3::NEG_Z, 0.0);
    assert!(
        sample_red[0] > sample_red[2] * 3.0 + 0.1,
        "baked probe must capture red surface_field wall, got {sample_red:?}"
    );
    probe_scene
        .textures
        .insert(40, solid_linear_tex([10, 10, 255, 255]));
    let probe_blue = r.bake_reflection_probe(&probe_scene, &spec).unwrap();
    let sample_blue = probe_blue.sample_linear(Vec3::NEG_Z, 0.0);
    assert!(
        sample_blue[2] > sample_blue[0] * 3.0 + 0.1,
        "baked probe must rebuild Group 1 and capture updated blue surface_field, got {sample_blue:?}"
    );

    // 4. MultiviewCapture evaluates identical world-space field across cameras and matches single render().
    let mut mv_frame = Frame {
        environment: dark_env(),
        sun: DirectionalLight {
            intensity: 0.0,
            casts_shadow: false,
            ..DirectionalLight::default()
        },
        ..Frame::default()
    };
    mv_frame
        .textures
        .insert(50, solid_linear_tex([32, 220, 96, 255]));
    mv_frame.surface_shaders.insert(1, field_emissive_shader);
    mv_frame.surface_field = Some(SurfaceFieldConfig::world_xz(50, [-3.0, -3.0], [3.0, 3.0]));
    mv_frame.instances.push(Instance::new(
        1,
        "tile",
        Primitive::Cube {
            half_extents: Vec3::new(1.5, 0.1, 1.5),
        },
        Vec3::new(0.0, -0.1, 0.0),
        Material::matte(1.0, 1.0, 1.0, 0.8).with_surface_shader(1, [[0.0; 4]; 4]),
    ));
    let cam_a = Camera {
        eye: Vec3::new(0.0, 4.0, 2.5),
        target: Vec3::ZERO,
        up: Vec3::Y,
        fov_y_deg: 50.0,
        near: 0.1,
        far: 30.0,
    };
    let cam_b = Camera {
        eye: Vec3::new(0.0, 4.0, -2.5),
        target: Vec3::ZERO,
        up: Vec3::Y,
        fov_y_deg: 50.0,
        near: 0.1,
        far: 30.0,
    };
    let mv_cfg = MultiviewConfig {
        width: 192,
        height: 192,
        selection: InstanceSelection::Ids(vec![1]),
        isolate: false,
        cols: 2,
        pad: 0,
        max_ticks: 2,
        views: vec![
            ViewSpec {
                name: "front".into(),
                camera: ViewCamera::Absolute(cam_a.clone()),
            },
            ViewSpec {
                name: "back".into(),
                camera: ViewCamera::Absolute(cam_b),
            },
        ],
    };
    let mut mv = MultiviewCapture::new(mv_cfg).unwrap();
    mv.capture_frame(&mut r, &mv_frame).unwrap();
    let mv_out = mv.finish().unwrap();
    assert_eq!(mv_out.images.len(), 2);
    let mut single_a = mv_frame.clone();
    single_a.camera = cam_a;
    let img_single_a = r.render(&single_a).unwrap();
    assert_eq!(mv_out.images[0].rgba(), img_single_a.rgba());
    let c_front = mean_rgba_patch(&mv_out.images[0], 96, 96, 3);
    let c_back = mean_rgba_patch(&mv_out.images[1], 96, 96, 3);
    assert!(
        c_front[1] > c_front[0] + 60.0 && c_back[1] > c_back[0] + 60.0,
        "both multiview cameras must read green world-space surface_field: front={c_front:?}, back={c_back:?}"
    );
}

/// Simultaneous 15/16 fragment texture stress & packed PBR LUT parity test:
/// Renders skin SSS (`pbr_lut_tex` rows 0..65), GGX LTC area light (`pbr_lut_tex` rows 65..193),
/// `SurfaceFieldConfig` (`@binding(6)` `surface_field_tex`), and `DirectionalLightFilter`
/// (`@binding(11)` `sun_light_filter_tex`) together in one live Lavapipe pass and proves every
/// subsystem produces non-zero physical contribution with bit-exact repeatability.
#[test]
fn packed_pbr_lut_sss_ltc_surface_field_and_sun_filter_work_together() {
    let mut r = new_test_renderer(192, 192);
    let cam = Camera {
        eye: Vec3::new(0.0, 2.6, 6.0),
        target: Vec3::new(0.0, 0.7, 0.0),
        up: Vec3::Y,
        fov_y_deg: 50.0,
        near: 0.1,
        far: 40.0,
    };

    let field_shader = SurfaceShaderData::new(
        r#"
fn eval_surface(in: SurfaceInput) -> SurfaceOutput {
    var out = surface_output_from_input(in);
    out.albedo = mix(in.base_albedo, in.field.rgb, 0.85);
    return out;
}
"#,
    )
    .unwrap();

    let mut frame = Frame {
        camera: cam.clone(),
        environment: dark_env(),
        sun: DirectionalLight {
            direction: Vec3::new(0.0, -1.0, -1.0),
            color: [1.0, 1.0, 1.0],
            intensity: 2.8,
            casts_shadow: true,
            shadow_bounds: Some(Aabb {
                min: Vec3::new(-5.0, -1.0, -5.0),
                max: Vec3::new(5.0, 4.0, 5.0),
            }),
            ..DirectionalLight::default()
        },
        ..Frame::default()
    };

    // Sun light filter positioned over the right cube (`x in [0.2, 3.2]`) tinting its sun cyan-green
    // while leaving the left skin sphere illuminated by full-spectrum white sun for strong red SSS.
    let filter_tex = TextureData::from_rgba_srgb(4, 4, [60u8, 255, 220, 255].repeat(16)).unwrap();
    frame.textures.insert(1, filter_tex);
    frame.sun = frame.sun.with_light_filter(DirectionalLightFilter::new(
        1,
        Vec3::new(1.7, 2.0, 2.0),
        Vec3::new(3.0, 0.0, 0.0),
        Vec3::new(0.0, 6.0, 0.0),
    ));

    // Shared linear surface field tinting right-side stone magenta.
    frame
        .textures
        .insert(2, solid_linear_tex([255, 20, 220, 255]));
    frame.surface_field = Some(SurfaceFieldConfig::world_xz(2, [-4.0, -4.0], [4.0, 4.0]));
    frame.surface_shaders.insert(1, field_shader);

    // Warm rectangular LTC area light illuminating a glossy metallic floor from above.
    frame.area_lights.push(AreaLight {
        position: Vec3::new(0.0, 2.5, -1.5),
        rotation: Quat::from_xyzw(0.0, 0.0, 0.0, 1.0),
        half_extents: [1.2, 0.8],
        color: [1.0, 0.65, 0.25],
        intensity: 8.0,
        two_sided: true,
    });

    // Glossy metallic floor at y = 0 catching the LTC area light.
    let mut floor_mat = Material::matte(0.85, 0.85, 0.85, 0.22);
    floor_mat.metallic = 0.85;
    frame.instances.push(Instance::new(
        1,
        "glossy_floor",
        Primitive::Plane {
            half_extents: Vec2::new(5.0, 5.0),
            subdivisions: 2,
        },
        Vec3::ZERO,
        floor_mat,
    ));

    // Left: Skin sphere with strong SSS (`pbr_lut_tex` rows 0..65).
    let mut skin_mat = Material::matte(0.85, 0.62, 0.52, 0.55);
    skin_mat.sss_strength = 1.0;
    skin_mat.sss_curvature = 0.85;
    frame.instances.push(Instance::new(
        2,
        "skin_sphere",
        Primitive::Sphere {
            radius: 0.75,
            segments: 24,
            rings: 16,
        },
        Vec3::new(-1.5, 0.75, 0.0),
        skin_mat,
    ));

    // Right: Surface-field-driven cube (`surface_field_tex` @binding(6)).
    frame.instances.push(Instance::new(
        3,
        "field_cube",
        Primitive::Cube {
            half_extents: Vec3::splat(0.65),
        },
        Vec3::new(1.5, 0.65, 0.0),
        Material::matte(0.9, 0.9, 0.9, 0.75).with_surface_shader(1, [[0.0; 4]; 4]),
    ));

    let tel = r.frame_rendering_telemetry(&frame);
    assert!(tel.sss_lut);
    assert_eq!(tel.area_lights, 1);
    assert!(tel.sun_light_filter_active);
    assert!(tel.surface_field_active);

    let img_all = r.render(&frame).unwrap();
    let img_repeat = r.render(&frame).unwrap();
    assert_eq!(img_all.rgba(), img_repeat.rgba());

    // Verify skin SSS terminator actually alters pixels vs sss_strength = 0.0 (proves packed rows 0..65 work!).
    let mut no_sss = frame.clone();
    no_sss.instances[1].material.sss_strength = 0.0;
    let img_no_sss = r.render(&no_sss).unwrap();
    // Lower-front face of sphere (`n ~ (0, -0.7, +0.7)`) lies right on the N·L ~ 0 terminator for to_sun = (0, +1, +1)/sqrt2!
    let p_skin_term = project_to_pixel(&cam, 192, 192, Vec3::new(-1.5, 0.25, 0.55));
    let c_sss = mean_rgba_patch(&img_all, p_skin_term.0, p_skin_term.1, 3);
    let c_no_sss = mean_rgba_patch(&img_no_sss, p_skin_term.0, p_skin_term.1, 3);
    assert!(
        c_sss[0] > c_no_sss[0] + 15.0,
        "packed pbr_lut_tex SSS rows must visibly warm skin terminator in red: sss={c_sss:?} vs no_sss={c_no_sss:?}"
    );

    // Verify LTC area light actually illuminates the glossy floor vs area_lights.clear() (proves packed rows 65..193 work!).
    let mut no_ltc = frame.clone();
    no_ltc.area_lights.clear();
    let img_no_ltc = r.render(&no_ltc).unwrap();
    let p_floor = project_to_pixel(&cam, 192, 192, Vec3::new(0.0, 0.0, -0.5));
    let c_ltc = mean_rgba_patch(&img_all, p_floor.0, p_floor.1, 4);
    let c_no_ltc = mean_rgba_patch(&img_no_ltc, p_floor.0, p_floor.1, 4);
    assert!(
        c_ltc[0] > c_no_ltc[0] + 20.0,
        "packed pbr_lut_tex LTC rows must illuminate glossy floor: ltc={c_ltc:?} vs no_ltc={c_no_ltc:?}"
    );

    // Verify surface_field tints the right cube vs surface_field = None.
    let mut no_field = frame.clone();
    no_field.surface_field = None;
    let img_no_field = r.render(&no_field).unwrap();
    let p_cube = project_to_pixel(&cam, 192, 192, Vec3::new(1.5, 0.8, 0.65));
    let c_field = mean_rgba_patch(&img_all, p_cube.0, p_cube.1, 3);
    let c_no_field = mean_rgba_patch(&img_no_field, p_cube.0, p_cube.1, 3);
    assert!(
        c_field[2] > c_no_field[2] + 40.0,
        "surface_field must tint right cube: with_field={c_field:?} vs without={c_no_field:?}"
    );

    // Verify sun_light_filter visibly suppresses red sun radiance on the right cube vs light_filter = None.
    let mut no_filter = frame.clone();
    no_filter.sun.light_filter = None;
    let img_no_filter = r.render(&no_filter).unwrap();
    let c_no_filter = mean_rgba_patch(&img_no_filter, p_cube.0, p_cube.1, 3);
    assert!(
        c_no_filter[0] > c_field[0] + 40.0,
        "cyan-green sun_light_filter must suppress red on right cube: filtered={c_field:?} vs unfiltered={c_no_filter:?}"
    );
}

/// Regression test for P1 telemetry 1:1 parity on unvalidated frames (missing key, Srgb texture,
/// degenerate/subnormal domains) plus 0-instance frame, `MultiviewCapture` `isolate: true`,
/// and shared-key (`surface_field` + `material.normal_texture`) updates.
#[test]
fn telemetry_predicate_matches_gpu_on_unvalidated_and_edge_lifecycle_frames() {
    let mut r = new_test_renderer(128, 128);
    let lin_red = solid_linear_tex([255, 20, 20, 255]);
    let srgb_tex = TextureData::from_rgba_srgb(4, 4, [255u8, 255, 255, 255].repeat(16)).unwrap();
    let valid_cfg = SurfaceFieldConfig::world_xz(10, [-2.0, -2.0], [2.0, 2.0]);

    // 1. Default None -> false.
    let empty = Frame::default();
    assert!(!r.frame_rendering_telemetry(&empty).surface_field_active);

    // 2. Missing texture key -> false (matches GPU uniforms inactive).
    let missing = Frame {
        surface_field: Some(valid_cfg),
        ..Frame::default()
    };
    assert!(!r.frame_rendering_telemetry(&missing).surface_field_active);

    // 3. Srgb texture key -> false (Linear required by Frame::validate and resolve_surface_field).
    let mut bad_space = Frame::default();
    bad_space.textures.insert(10, srgb_tex);
    bad_space.surface_field = Some(valid_cfg);
    assert!(!r.frame_rendering_telemetry(&bad_space).surface_field_active);

    // 4. Degenerate / collinear / NaN / extreme-subnormal domains -> false.
    for bad in [
        SurfaceFieldConfig::new(10, Vec3::ZERO, Vec3::ZERO, Vec3::Z),
        SurfaceFieldConfig::new(10, Vec3::ZERO, Vec3::X, Vec3::X),
        SurfaceFieldConfig::new(10, Vec3::new(f32::NAN, 0.0, 0.0), Vec3::X, Vec3::Z),
        SurfaceFieldConfig::new(
            10,
            Vec3::ZERO,
            Vec3::new(1e38, 0.0, 0.0),
            Vec3::new(0.0, 0.0, 1e38),
        ),
    ] {
        let mut f = Frame::default();
        f.textures.insert(10, lin_red.clone());
        f.surface_field = Some(bad);
        assert!(
            !r.frame_rendering_telemetry(&f).surface_field_active,
            "telemetry must report false for invalid domain {bad:?}"
        );
    }

    // 5. Valid Linear texture + non-degenerate domain on a 0-instance frame -> true & renders cleanly!
    let mut zero_inst = Frame {
        environment: dark_env(),
        ..Frame::default()
    };
    zero_inst.textures.insert(10, lin_red);
    zero_inst.surface_field = Some(valid_cfg);
    assert!(r.frame_rendering_telemetry(&zero_inst).surface_field_active);
    let _ = r.render(&zero_inst).unwrap();
    assert!(r.textures.has_image(10));

    // 6. MultiviewCapture with `isolate: true` + shared Linear key across `surface_field` and `normal_texture`.
    let cam = Camera {
        eye: Vec3::new(0.0, 4.5, 0.01),
        target: Vec3::ZERO,
        up: Vec3::NEG_Z,
        fov_y_deg: 50.0,
        near: 0.1,
        far: 30.0,
    };
    let shader = SurfaceShaderData::new(
        r#"
fn eval_surface(in: SurfaceInput) -> SurfaceOutput {
    var out = surface_output_from_input(in);
    out.albedo = vec3<f32>(0.0);
    out.emissive = in.field.rgb;
    return out;
}
"#,
    )
    .unwrap();
    let mut shared = Frame {
        camera: cam.clone(),
        environment: dark_env(),
        sun: DirectionalLight {
            intensity: 0.0,
            casts_shadow: false,
            ..DirectionalLight::default()
        },
        ..Frame::default()
    };
    shared
        .textures
        .insert(10, solid_linear_tex([255, 16, 16, 255]));
    shared.surface_shaders.insert(1, shader);
    shared.surface_field = Some(valid_cfg);
    // Instance 1 shares key 10 as both normal_texture and frame.surface_field; Instance 2 is excluded by isolate=true.
    shared.instances.push(Instance::new(
        1,
        "isolated_tile",
        Primitive::Cube {
            half_extents: Vec3::new(1.5, 0.1, 1.5),
        },
        Vec3::new(0.0, -0.1, 0.0),
        Material::matte(1.0, 1.0, 1.0, 0.8)
            .with_normal_texture(10, 0.5)
            .with_surface_shader(1, [[0.0; 4]; 4]),
    ));
    shared.instances.push(Instance::new(
        2,
        "excluded_prop",
        Primitive::Cube {
            half_extents: Vec3::splat(0.5),
        },
        Vec3::new(0.0, 1.0, 0.0),
        Material::matte(0.2, 0.2, 0.2, 0.8),
    ));

    let mv_cfg = MultiviewConfig {
        width: 128,
        height: 128,
        selection: InstanceSelection::Ids(vec![1]),
        isolate: true,
        cols: 1,
        pad: 0,
        max_ticks: 2,
        views: vec![ViewSpec {
            name: "iso".into(),
            camera: ViewCamera::Absolute(cam),
        }],
    };
    let mut mv = MultiviewCapture::new(mv_cfg).unwrap();
    mv.capture_frame(&mut r, &shared).unwrap();
    let out = mv.finish().unwrap();
    let px_red = mean_rgba_patch(&out.images[0], 64, 64, 3);
    assert!(
        px_red[0] > px_red[2] + 150.0,
        "isolated multiview with shared key 10 must render red field, got {px_red:?}"
    );

    // Replace shared key 10 in-place with blue -> both Group 1 (surface_field) and Group 2 (normal_texture) rebuild cleanly!
    shared
        .textures
        .insert(10, solid_linear_tex([16, 16, 255, 255]));
    let img_blue = r.render(&shared).unwrap();
    // Sample outside the central excluded_prop (at x = 1.0 on isolated_tile).
    let (px, py) = project_to_pixel(&shared.camera, 128, 128, Vec3::new(1.0, 0.0, 0.0));
    let px_blue = mean_rgba_patch(&img_blue, px, py, 2);
    assert!(
        px_blue[2] > px_blue[0] + 150.0,
        "in-place replacement of shared key 10 must update surface_field cleanly, got {px_blue:?}"
    );
}
