//! Headless Lavapipe / Metal / hardware pixel-QA tests for extended PBR
//! material channels (normal mapping, glTF metallic-roughness, emissive maps,
//! alpha-cutout shadows, cache invalidation / LRU group caps, and MultiviewCapture parity).
use super::*;
use crate::ir::{Instance, Material, TextureColorSpace, TextureData};
use crate::mesh::build_plane;
use crate::multiview::{
    InstanceSelection, MultiviewCapture, MultiviewConfig, ViewCamera, ViewSpec,
};
use scrim_core::glam::Vec2;

fn make_renderer(pref: BackendPref) -> Renderer {
    let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
    desc.backends = wgpu::Backends::PRIMARY;
    let instance = wgpu::Instance::new(desc);
    let adapter = request_adapter(&instance, pref).unwrap();
    let mut limits = required_limits(&adapter.limits());
    limits.max_texture_dimension_2d = 1024;
    let (d, q) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_limits: limits,
        ..Default::default()
    }))
    .unwrap();
    let cfg = RenderConfig {
        width: 96,
        height: 96,
        shadow_size: 256,
        backend: pref,
    };
    Renderer::from_device(
        d,
        q,
        adapter.get_info().into(),
        wgpu::TextureFormat::Rgba8Unorm,
        cfg,
    )
    .unwrap()
}

fn render_both_paths(r: &mut Renderer, f: &Frame) -> RenderedImage {
    let result = r.render(f).unwrap();
    let target = r.device.create_texture(&wgpu::TextureDescriptor {
        label: None,
        size: r.color_tex.size(),
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: r.target_format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    r.render_to_view(f, &target.create_view(&Default::default()), 96, 96)
        .unwrap();
    let cmd = r.device.create_command_encoder(&Default::default());
    assert_eq!(result.rgba(), r.readback(cmd, &target).unwrap().rgba());
    result
}

fn max_delta(a: &RenderedImage, b: &RenderedImage) -> u8 {
    a.rgba()
        .iter()
        .zip(b.rgba())
        .map(|(x, y)| x.abs_diff(*y))
        .max()
        .unwrap()
}

fn top_down_frame() -> Frame {
    let mut f = Frame::default();
    f.camera.eye = Vec3::new(0.0, 4.0, 0.0);
    f.camera.target = Vec3::ZERO;
    f.camera.up = Vec3::NEG_Z;
    f.camera.fov_y_deg = 53.13;
    f.environment.fog_density = 0.0;
    f.environment.ambient_intensity = 0.0;
    f.sun.casts_shadow = false;
    f.sun.color = [1.0, 1.0, 1.0];
    f.sun.intensity = 2.5;
    f
}

fn luma(px: [u8; 4]) -> i32 {
    i32::from(px[0]) + i32::from(px[1]) + i32::from(px[2])
}

fn run_pbr_suite(r: &mut Renderer, pref: BackendPref) {
    // 1. Grazing normal-map asymmetry (+X/-X, +Y/-Y glTF convention, U-mirror, V-flip,
    //    cube upright V-flip, non-uniform scale, normal_scale=0 & f32::MAX, raw_z<=0 guard,
    //    and degenerate UV fallback).
    {
        let mut f = top_down_frame();
        // Grazing light from +X (`to_sun = (+0.92, +0.39, 0)`).
        f.sun.direction = Vec3::new(-0.92, -0.39, 0.0);
        f.instances.push(Instance::new(
            1,
            "plane",
            Primitive::plane(2.0, 2.0),
            Vec3::ZERO,
            Material::matte(0.8, 0.8, 0.8, 0.85),
        ));
        let flat = render_both_paths(r, &f);
        let flat_luma = luma(flat.pixel(48, 48).unwrap());

        // +X tilted normal (+∇U): brighter toward +X sun.
        f.textures.insert(
            10,
            TextureData::from_rgba_linear(1, 1, [245, 128, 175, 255]).unwrap(),
        );
        f.instances[0].material = Material::matte(0.8, 0.8, 0.8, 0.85).with_normal_texture(10, 1.0);
        let tilt_pos_x = render_both_paths(r, &f);
        let pos_x_luma = luma(tilt_pos_x.pixel(48, 48).unwrap());

        // U-mirror (`uv_scale = [-1.0, 1.0]`): reverses +X tilt away from +X sun.
        f.instances[0].material = f.instances[0]
            .material
            .with_uv_transform([-1.0, 1.0], [1.0, 0.0]);
        let mirror_x = render_both_paths(r, &f);
        let mirror_x_luma = luma(mirror_x.pixel(48, 48).unwrap());
        assert!(
            mirror_x_luma + 60 < flat_luma,
            "U-mirror must reverse +X normal tilt: mirror={mirror_x_luma}, flat={flat_luma}"
        );
        f.instances[0].material = f.instances[0]
            .material
            .with_uv_transform([1.0, 1.0], [0.0, 0.0]);

        // -X tilted normal (-∇U): darker away from +X sun.
        f.textures.insert(
            10,
            TextureData::from_rgba_linear(1, 1, [10, 128, 175, 255]).unwrap(),
        );
        let tilt_neg_x = render_both_paths(r, &f);
        let neg_x_luma = luma(tilt_neg_x.pixel(48, 48).unwrap());
        assert!(
            pos_x_luma > flat_luma + 60 && flat_luma > neg_x_luma + 60,
            "expected +X ({pos_x_luma}) > flat ({flat_luma}) > -X ({neg_x_luma})"
        );

        // Non-uniformly scaled instance still perturbs normals cleanly in world space.
        f.textures.insert(
            10,
            TextureData::from_rgba_linear(1, 1, [245, 128, 175, 255]).unwrap(),
        );
        let mut scaled_f = f.clone();
        scaled_f.instances[0].scale = Vec3::new(3.0, 0.5, 1.0);
        let scaled_tilted = render_both_paths(r, &scaled_f);
        scaled_f.instances[0].material.normal_texture = None;
        let scaled_flat = render_both_paths(r, &scaled_f);
        assert!(
            luma(scaled_tilted.pixel(48, 48).unwrap())
                > luma(scaled_flat.pixel(48, 48).unwrap()) + 40,
            "non-uniformly scaled normal map must tilt toward +X sun"
        );

        // normal_scale = 0.0 must match untextured geometric normal exactly.
        f.instances[0].material.normal_scale = 0.0;
        let zero_scale = render_both_paths(r, &f);
        assert_eq!(max_delta(&flat, &zero_scale), 0);

        // Extreme finite normal_scale (including f32::MAX) must stay bright and finite
        // without FTZ subnormal reciprocal collapse.
        f.instances[0].material.normal_scale = f32::MAX;
        let huge_scale = render_both_paths(r, &f);
        assert!(
            luma(huge_scale.pixel(48, 48).unwrap()) > flat_luma + 40,
            "f32::MAX normal_scale must stay bright and finite (no FTZ collapse)"
        );

        // Malformed outward-hemisphere normal texels (B <= 127 => raw_z <= 0) must fall back
        // to geo_n rather than flipping the normal inside-out and blacking out the surface.
        f.instances[0].material.normal_scale = 1.0;
        for bad_z in [[128, 128, 0, 255], [128, 128, 127, 255]] {
            f.textures
                .insert(10, TextureData::from_rgba_linear(1, 1, bad_z).unwrap());
            let guarded = render_both_paths(r, &f);
            assert!(
                max_delta(&guarded, &flat) <= 1,
                "normal texel {bad_z:?} with raw_z <= 0 must fall back to geo_n, delta={}",
                max_delta(&guarded, &flat)
            );
        }

        // glTF §3.9.3 +Y convention: green > 128 tilts toward -∇V (-Z on build_plane).
        f.sun.direction = Vec3::new(0.0, -0.39, 0.92);
        f.instances[0].material = Material::matte(0.8, 0.8, 0.8, 0.85);
        let flat_z = render_both_paths(r, &f);
        let flat_z_luma = luma(flat_z.pixel(48, 48).unwrap());

        f.textures.insert(
            11,
            TextureData::from_rgba_linear(1, 1, [128, 245, 175, 255]).unwrap(),
        );
        f.instances[0].material = Material::matte(0.8, 0.8, 0.8, 0.85).with_normal_texture(11, 1.0);
        let pos_y = render_both_paths(r, &f);
        let pos_y_luma = luma(pos_y.pixel(48, 48).unwrap());
        assert!(
            pos_y_luma > flat_z_luma + 60,
            "glTF +Y normal must tilt toward -∇V (-Z): pos_y={pos_y_luma}, flat={flat_z_luma}"
        );

        // V-flip (`uv_scale = [1.0, -1.0]`) reverses the tilt so it faces away from -Z sun.
        f.instances[0].material = f.instances[0]
            .material
            .with_uv_transform([1.0, -1.0], [0.0, 1.0]);
        let flipped_y = render_both_paths(r, &f);
        let flipped_y_luma = luma(flipped_y.pixel(48, 48).unwrap());
        assert!(
            flipped_y_luma + 60 < flat_z_luma,
            "V-flip must reverse +Y normal asymmetry: flipped={flipped_y_luma}, flat={flat_z_luma}"
        );

        // Cube +Z front face with upright V-flip (`uv_scale = [1, -1], uv_offset = [0, 1]`):
        // glTF +Y normal tilts UP toward world +Y under grazing sun from +Y.
        let mut cube_f = Frame::default();
        cube_f.camera.eye = Vec3::new(0.0, 0.0, 4.0);
        cube_f.camera.target = Vec3::ZERO;
        cube_f.camera.up = Vec3::Y;
        cube_f.camera.fov_y_deg = 50.0;
        cube_f.environment.fog_density = 0.0;
        cube_f.environment.ambient_intensity = 0.0;
        cube_f.sun.casts_shadow = false;
        cube_f.sun.color = [1.0, 1.0, 1.0];
        cube_f.sun.intensity = 2.5;
        cube_f.sun.direction = Vec3::new(0.0, -0.92, -0.39); // to_sun = (0, +0.92, +0.39)
        cube_f.textures.insert(
            12,
            TextureData::from_rgba_linear(1, 1, [128, 245, 175, 255]).unwrap(),
        );
        cube_f.textures.insert(
            13,
            TextureData::from_rgba_linear(1, 1, [128, 10, 175, 255]).unwrap(),
        );
        cube_f.instances.push(Instance::new(
            1,
            "cube",
            Primitive::cube(1.5, 1.5, 1.5),
            Vec3::ZERO,
            Material::matte(0.8, 0.8, 0.8, 0.85),
        ));
        let cube_flat = luma(render_both_paths(r, &cube_f).pixel(48, 48).unwrap());
        cube_f.instances[0].material = Material::matte(0.8, 0.8, 0.8, 0.85)
            .with_normal_texture(12, 1.0)
            .with_uv_transform([1.0, -1.0], [0.0, 1.0]);
        let cube_up = luma(render_both_paths(r, &cube_f).pixel(48, 48).unwrap());
        cube_f.instances[0].material = Material::matte(0.8, 0.8, 0.8, 0.85)
            .with_normal_texture(13, 1.0)
            .with_uv_transform([1.0, -1.0], [0.0, 1.0]);
        let cube_down = luma(render_both_paths(r, &cube_f).pixel(48, 48).unwrap());
        assert!(
            cube_up > cube_flat + 60 && cube_flat > cube_down + 60,
            "upright V-flipped cube face: up={cube_up}, flat={cube_flat}, down={cube_down}"
        );

        // Degenerate constant-UV custom mesh must cleanly fall back to geometric normal.
        let mut degen_mesh = build_plane(Vec2::splat(2.0), 1);
        for v in &mut degen_mesh.vertices {
            v.uv = [0.5, 0.5];
        }
        f.custom_meshes.insert("degen".into(), degen_mesh);
        f.instances[0].mesh = Primitive::Custom("degen".into());
        f.instances[0].material = Material::matte(0.8, 0.8, 0.8, 0.85).with_normal_texture(11, 1.0);
        let degen_img = render_both_paths(r, &f);
        assert!(
            max_delta(&degen_img, &flat_z) <= 1,
            "degenerate UVs must fall back to geo_n without NaN"
        );
    }

    // 2. glTF metallic-roughness packing (G = roughness, B = metallic, R ignored) + linear decoding.
    {
        let mut f = top_down_frame();
        f.camera.eye = Vec3::new(0.0, 4.0, 2.0);
        f.camera.up = Vec3::Y;
        f.sun.direction = Vec3::new(0.0, -4.0, 2.0);
        f.sun.intensity = 3.0;
        f.environment.ambient_intensity = 0.25;

        f.textures.insert(
            20,
            TextureData::from_rgba_linear(1, 1, [255, 51, 255, 255]).unwrap(),
        );
        let mut mr_mat = Material::default().with_metallic_roughness_texture(20);
        mr_mat.albedo = [0.9, 0.7, 0.2, 1.0];
        mr_mat.metallic = 1.0;
        mr_mat.roughness = 1.0;
        f.instances.push(Instance::new(
            1,
            "mr_metal",
            Primitive::plane(2.0, 2.0),
            Vec3::ZERO,
            mr_mat,
        ));
        let mr_metal_img = render_both_paths(r, &f);

        // Changing R from 255 to 0 must produce zero visual difference.
        f.textures.insert(
            20,
            TextureData::from_rgba_linear(1, 1, [0, 51, 255, 255]).unwrap(),
        );
        let mr_r0_img = render_both_paths(r, &f);
        assert_eq!(max_delta(&mr_metal_img, &mr_r0_img), 0);

        // Must match untextured metallic=1.0, roughness=51/255 control closely.
        let mut ctrl = f.clone();
        ctrl.textures.clear();
        ctrl.instances[0].material = Material {
            albedo: [0.9, 0.7, 0.2, 1.0],
            metallic: 1.0,
            roughness: 51.0 / 255.0,
            ..Default::default()
        };
        let ctrl_metal = render_both_paths(r, &ctrl);
        assert!(
            max_delta(&mr_metal_img, &ctrl_metal) <= 3,
            "glTF MR G/B metal mismatch: delta={}",
            max_delta(&mr_metal_img, &ctrl_metal)
        );

        // Mid-value Linear [0, 128, 128, 255] must decode linearly (~0.502), NOT sRGB (~0.216).
        f.textures.insert(
            20,
            TextureData::from_rgba_linear(1, 1, [0, 128, 128, 255]).unwrap(),
        );
        let mr_mid = render_both_paths(r, &f);
        ctrl.instances[0].material.metallic = 128.0 / 255.0;
        ctrl.instances[0].material.roughness = 128.0 / 255.0;
        let ctrl_mid_linear = render_both_paths(r, &ctrl);
        assert!(
            max_delta(&mr_mid, &ctrl_mid_linear) <= 3,
            "MR map must sample linearly (0.502), delta={}",
            max_delta(&mr_mid, &ctrl_mid_linear)
        );
        ctrl.instances[0].material.metallic = 0.216;
        ctrl.instances[0].material.roughness = 0.216;
        let ctrl_mid_srgb = render_both_paths(r, &ctrl);
        assert!(
            max_delta(&mr_mid, &ctrl_mid_srgb) > 15,
            "Linear MR should clearly differ from sRGB-decoded 0.216"
        );
    }

    // 3. Emissive sRGB map in complete darkness (including mid-gray sRGB decoding verification).
    {
        let mut f = top_down_frame();
        f.sun.intensity = 0.0;
        f.environment.ambient_intensity = 0.0;
        f.textures.insert(
            30,
            TextureData::from_rgba_srgb(
                2,
                2,
                [
                    255, 0, 0, 255, // top-left: red
                    0, 255, 0, 255, // top-right: green
                    0, 0, 255, 255, // bottom-left: blue
                    0, 0, 0, 255, // bottom-right: black
                ],
            )
            .unwrap(),
        );
        f.instances.push(Instance::new(
            1,
            "glow",
            Primitive::plane(2.0, 2.0),
            Vec3::ZERO,
            Material::matte(0.0, 0.0, 0.0, 0.9).with_emissive_texture(30, [1.5, 1.5, 1.5]),
        ));
        let glow = render_both_paths(r, &f);
        let tl = glow.pixel(24, 24).unwrap();
        let tr = glow.pixel(72, 24).unwrap();
        let bl = glow.pixel(24, 72).unwrap();
        let br = glow.pixel(72, 72).unwrap();
        assert!(tl[0] > 180 && tl[1] < 35 && tl[2] < 35, "tl={tl:?}");
        assert!(tr[1] > 180 && tr[0] < 35 && tr[2] < 35, "tr={tr:?}");
        assert!(bl[2] > 180 && bl[0] < 35 && bl[1] < 35, "bl={bl:?}");
        assert!(br[0] < 35 && br[1] < 35 && br[2] < 35, "br={br:?}");

        // Mid-gray sRGB [128, 128, 128, 255] must sRGB-decode to ~0.21586 linear, NOT 0.502!
        f.textures.insert(
            31,
            TextureData::from_rgba_srgb(1, 1, [128, 128, 128, 255]).unwrap(),
        );
        f.instances[0].material =
            Material::matte(0.0, 0.0, 0.0, 0.9).with_emissive_texture(31, [1.0, 1.0, 1.0]);
        let em_srgb = render_both_paths(r, &f);
        let mut em_ctrl = f.clone();
        em_ctrl.textures.clear();
        let lin_128 = crate::srgb_to_linear_channel(128.0 / 255.0);
        em_ctrl.instances[0].material = Material {
            albedo: [0.0, 0.0, 0.0, 1.0],
            emissive: [lin_128, lin_128, lin_128],
            ..Default::default()
        };
        let em_expected_srgb = render_both_paths(r, &em_ctrl);
        assert!(
            max_delta(&em_srgb, &em_expected_srgb) <= 3,
            "emissive_texture must decode as sRGB (~0.216), delta={}",
            max_delta(&em_srgb, &em_expected_srgb)
        );
        em_ctrl.instances[0].material.emissive = [128.0 / 255.0; 3];
        let em_wrong_linear = render_both_paths(r, &em_ctrl);
        assert!(
            max_delta(&em_srgb, &em_wrong_linear) > 35,
            "emissive_texture must clearly differ from linear 0.502 upload"
        );

        // Zero emissive factor multiplies the emissive map to black.
        f.instances[0].material.emissive = [0.0, 0.0, 0.0];
        let dark = render_both_paths(r, &f);
        assert_eq!(dark.pixel(24, 24).unwrap(), [0, 0, 0, 255]);
    }

    // 4. Alpha-cutout masking, albedo[3] multiplication, opaque out_alpha, Some(1.0) & Some(0.0),
    //    and perforated vs solid directional shadow casting.
    {
        let mut vis = top_down_frame();
        vis.sun.direction = Vec3::NEG_Y;
        vis.textures.insert(
            40,
            TextureData::from_rgba_srgb(
                2,
                1,
                [
                    0, 255, 0, 255, // left half opaque green
                    0, 255, 0, 0, // right half transparent cutout
                ],
            )
            .unwrap(),
        );
        vis.instances.push(Instance::new(
            1,
            "red_floor",
            Primitive::plane(2.0, 2.0),
            Vec3::ZERO,
            Material::matte(1.0, 0.0, 0.0, 0.9),
        ));
        vis.instances.push(Instance::new(
            2,
            "cutout_overlay",
            Primitive::plane(2.0, 2.0),
            Vec3::new(0.0, 0.5, 0.0),
            Material::matte(1.0, 1.0, 1.0, 0.9)
                .with_base_color_texture(40, [1.0, 1.0], [0.0, 0.0])
                .with_alpha_cutoff(0.5),
        ));
        let cut_vis = render_both_paths(r, &vis);
        let left = cut_vis.pixel(24, 48).unwrap();
        let right = cut_vis.pixel(72, 48).unwrap();
        assert!(
            left[1] > 150 && left[0] < 20 && left[3] == 255,
            "left opaque half should be solid green with alpha=255, got {left:?}"
        );
        assert!(
            right[0] > 150 && right[1] < 20 && right[3] == 255,
            "right discarded hole should reveal red floor, got {right:?}"
        );

        // albedo[3] * texel.a under alpha_cutoff=Some(0.5): overrides alpha blending!
        // Left: 0.6 * 1.0 = 0.6 >= 0.5 -> opaque green (no red bleed, alpha=255).
        // Right: 0.6 * (128/255) = 0.301 < 0.5 -> discarded, reveals red floor.
        vis.textures.insert(
            42,
            TextureData::from_rgba_srgb(2, 1, [0, 255, 0, 255, 0, 255, 0, 128]).unwrap(),
        );
        vis.instances[1].material = Material {
            albedo: [1.0, 1.0, 1.0, 0.6],
            ..Material::matte(1.0, 1.0, 1.0, 0.9)
        }
        .with_base_color_texture(42, [1.0, 1.0], [0.0, 0.0])
        .with_alpha_cutoff(0.5);
        let mul_vis = render_both_paths(r, &vis);
        let mul_left = mul_vis.pixel(24, 48).unwrap();
        let mul_right = mul_vis.pixel(72, 48).unwrap();
        assert_eq!(
            mul_left, left,
            "surviving cutout fragment with albedo[3]=0.6 must stay opaque (no red blend)"
        );
        assert!(
            mul_right[0] > 150 && mul_right[1] < 20,
            "albedo[3]*tex_a < cutoff must discard, got {mul_right:?}"
        );

        // alpha_cutoff = Some(1.0) boundary: 1x1 alpha=254 discarded, 1x1 alpha=255 kept opaque
        // (separate 1x1 textures avoid bilinear filtering blending 254 into 255 below 1.0).
        vis.textures.insert(
            43,
            TextureData::from_rgba_srgb(1, 1, [0, 255, 0, 254]).unwrap(),
        );
        vis.instances[1].material = Material::matte(1.0, 1.0, 1.0, 0.9)
            .with_base_color_texture(43, [1.0, 1.0], [0.0, 0.0])
            .with_alpha_cutoff(1.0);
        let cut1_254 = render_both_paths(r, &vis);
        assert!(
            cut1_254.pixel(48, 48).unwrap()[0] > 150 && cut1_254.pixel(48, 48).unwrap()[1] < 20,
            "alpha=254 < 1.0 must discard"
        );
        vis.textures.insert(
            43,
            TextureData::from_rgba_srgb(1, 1, [0, 255, 0, 255]).unwrap(),
        );
        let cut1_255 = render_both_paths(r, &vis);
        let px_255 = cut1_255.pixel(48, 48).unwrap();
        assert!(
            px_255[1] > 150 && px_255[0] < 20 && px_255[3] == 255,
            "alpha=255 == 1.0 must stay opaque, got {px_255:?}"
        );

        // alpha_cutoff = Some(1.0) untextured with albedo[3] = 0.99 discarded completely.
        vis.instances[1].material = Material {
            albedo: [0.0, 1.0, 0.0, 0.99],
            ..Material::matte(0.0, 1.0, 0.0, 0.9)
        }
        .with_alpha_cutoff(1.0);
        let untex_disc = render_both_paths(r, &vis);
        assert!(
            untex_disc.pixel(48, 48).unwrap()[0] > 150 && untex_disc.pixel(48, 48).unwrap()[1] < 20,
            "untextured albedo[3]=0.99 < alpha_cutoff=1.0 must discard"
        );

        // Shadow perforation test: camera BELOW overhead cutout caster looks at white floor.
        let mut sh = Frame::default();
        sh.camera.eye = Vec3::new(0.0, 1.0, 3.2);
        sh.camera.target = Vec3::new(0.0, 0.0, 0.0);
        sh.camera.up = Vec3::Y;
        sh.camera.fov_y_deg = 50.0;
        sh.environment.fog_density = 0.0;
        sh.environment.ambient_intensity = 0.05;
        sh.sun.direction = Vec3::NEG_Y;
        sh.sun.color = [1.0, 1.0, 1.0];
        sh.sun.intensity = 3.0;
        sh.sun.casts_shadow = true;
        sh.textures.insert(
            41,
            TextureData::from_rgba_srgb(
                2,
                1,
                [
                    255, 255, 255, 255, // left half (-X): opaque shadow caster
                    255, 255, 255, 0, // right half (+X): alpha=0 hole
                ],
            )
            .unwrap(),
        );
        sh.instances.push(
            Instance::new(
                1,
                "receiver",
                Primitive::plane(4.0, 4.0),
                Vec3::ZERO,
                Material::matte(0.9, 0.9, 0.9, 0.9),
            )
            .with_cast_shadow(false),
        );
        sh.instances.push(Instance::new(
            2,
            "perforated_roof",
            Primitive::plane(2.5, 2.5),
            Vec3::new(0.0, 2.0, 0.0),
            Material::matte(1.0, 1.0, 1.0, 0.9)
                .with_base_color_texture(41, [1.0, 1.0], [0.0, 0.0])
                .with_alpha_cutoff(0.5),
        ));
        let perf_img = render_both_paths(r, &sh);
        let shadow_px = perf_img.pixel(28, 56).unwrap();
        let lit_px = perf_img.pixel(68, 56).unwrap();
        assert!(
            luma(lit_px) > luma(shadow_px) + 180,
            "cutout shadow hole must let sunlight reach floor: shadow={shadow_px:?}, lit={lit_px:?}"
        );

        // alpha_cutoff = Some(0.0): `0.0 < 0.0` is false -> entire roof casts solid shadow.
        sh.instances[1].material.alpha_cutoff = Some(0.0);
        let solid_img = render_both_paths(r, &sh);
        let solid_left = solid_img.pixel(28, 56).unwrap();
        let solid_right = solid_img.pixel(68, 56).unwrap();
        assert!(
            luma(solid_right) < luma(lit_px) - 180
                && (luma(solid_left) - luma(solid_right)).abs() <= 12,
            "alpha_cutoff=Some(0.0) must cast solid shadow across alpha=0 texels"
        );

        // alpha_cutoff = Some(1.0) untextured with albedo[3] = 0.99 casts NO shadow.
        sh.instances[1].material = Material {
            albedo: [1.0, 1.0, 1.0, 0.99],
            ..Material::matte(1.0, 1.0, 1.0, 0.9)
        }
        .with_alpha_cutoff(1.0);
        let no_shadow = render_both_paths(r, &sh);
        assert!(
            luma(no_shadow.pixel(28, 56).unwrap()) > luma(shadow_px) + 180,
            "untextured albedo[3]=0.99 < alpha_cutoff=1.0 must discard shadow caster"
        );
    }

    // 5. Non-vacuous TextureCache invalidation (color-space flip, slot-1 replacement,
    //    and MAX_CACHED_GROUPS LRU eviction + shrink-back) + MultiviewCapture isolation.
    {
        // 5a. Color-space flip on identical pixel bytes: proves Rgba8UnormSrgb is replaced
        //     with Rgba8Unorm at BOTH cache-state AND rendered-pixel level!
        // Use [210, 128, 175, 255]: Linear R=0.824 (strong +X tilt) vs sRGB R=0.644 (weak tilt).
        let mut fresh = make_renderer(pref);
        let mut cs_f = top_down_frame();
        cs_f.sun.direction = Vec3::new(-0.92, -0.39, 0.0);
        let ambig_px = [210, 128, 175, 255];
        cs_f.textures
            .insert(77, TextureData::from_rgba_srgb(1, 1, ambig_px).unwrap());
        cs_f.instances.push(Instance::new(
            1,
            "tile",
            Primitive::plane(2.0, 2.0),
            Vec3::ZERO,
            Material::matte(0.8, 0.8, 0.8, 0.85).with_base_color_texture(
                77,
                [1.0, 1.0],
                [0.0, 0.0],
            ),
        ));
        fresh.render(&cs_f).unwrap();
        assert!(
            fresh
                .textures
                .has_group([Some(77), None, None, None, None, None])
        );
        assert_eq!(
            fresh.textures.image_color_space(77),
            Some(TextureColorSpace::Srgb)
        );
        assert_eq!(fresh.textures.cached_group_count(), 1);

        // Replace key 77 with identical bytes in Linear space and bind as normal_texture.
        cs_f.textures
            .insert(77, TextureData::from_rgba_linear(1, 1, ambig_px).unwrap());
        cs_f.instances[0].material =
            Material::matte(0.8, 0.8, 0.8, 0.85).with_normal_texture(77, 1.0);
        let after_flip = fresh.render(&cs_f).unwrap();
        // Old [Some(77), None, None, None, None, None] tuple MUST have been purged; count stays 1!
        assert!(
            !fresh
                .textures
                .has_group([Some(77), None, None, None, None, None])
        );
        assert!(
            fresh
                .textures
                .has_group([None, Some(77), None, None, None, None])
        );
        assert_eq!(
            fresh.textures.image_color_space(77),
            Some(TextureColorSpace::Linear)
        );
        assert_eq!(fresh.textures.cached_group_count(), 1);
        // Rendered pixels must match a brand-new Linear upload on a clean key (key 78).
        cs_f.textures
            .insert(78, TextureData::from_rgba_linear(1, 1, ambig_px).unwrap());
        cs_f.instances[0].material =
            Material::matte(0.8, 0.8, 0.8, 0.85).with_normal_texture(78, 1.0);
        let clean_linear = fresh.render(&cs_f).unwrap();
        assert_eq!(
            max_delta(&after_flip, &clean_linear),
            0,
            "Srgb->Linear replacement must sample as Rgba8Unorm, not stale Rgba8UnormSrgb"
        );

        // 5b. Slot-1 invalidation: replacing key B invalidates [Some(A), Some(B), None, None, None, None]
        //     without touching [Some(A), None, None, None, None, None].
        let mut tc = texture::TextureCache::new(&r.device, &r.queue);
        let mut sf = Frame::default();
        sf.textures.insert(
            1,
            TextureData::from_rgba_srgb(1, 1, [200, 200, 200, 255]).unwrap(),
        );
        sf.textures.insert(
            2,
            TextureData::from_rgba_linear(1, 1, [128, 128, 255, 255]).unwrap(),
        );
        sf.instances.push(Instance::new(
            1,
            "a_only",
            Primitive::plane(1.0, 1.0),
            Vec3::ZERO,
            Material::default().with_base_color_texture(1, [1.0, 1.0], [0.0, 0.0]),
        ));
        sf.instances.push(Instance::new(
            2,
            "a_and_b",
            Primitive::plane(1.0, 1.0),
            Vec3::ZERO,
            Material::default()
                .with_base_color_texture(1, [1.0, 1.0], [0.0, 0.0])
                .with_normal_texture(2, 1.0),
        ));
        tc.prepare(
            &r.device,
            &r.queue,
            &sf,
            &sf.instances,
            MAX_TEXTURE_CACHE_BYTES,
        );
        let a_only_bg = tc.group([Some(1), None, None, None, None, None]).clone();
        let a_and_b_bg = tc.group([Some(1), Some(2), None, None, None, None]).clone();
        // Replace key 2 (slot 1) with different pixels.
        sf.textures.insert(
            2,
            TextureData::from_rgba_linear(1, 1, [200, 128, 220, 255]).unwrap(),
        );
        tc.prepare(
            &r.device,
            &r.queue,
            &sf,
            &sf.instances,
            MAX_TEXTURE_CACHE_BYTES,
        );
        assert_eq!(
            tc.group([Some(1), None, None, None, None, None]),
            &a_only_bg
        );
        assert_ne!(
            tc.group([Some(1), Some(2), None, None, None, None]),
            &a_and_b_bg
        );

        // 5c. MAX_CACHED_GROUPS (512) LRU cap + shrink-back after a >512-tuple frame.
        let mut gc = texture::TextureCache::new(&r.device, &r.queue);
        let mut gf = Frame::default();
        let srgb_one = TextureData::from_rgba_srgb(1, 1, [255, 255, 255, 255]).unwrap();
        let lin_one = TextureData::from_rgba_linear(1, 1, [128, 128, 255, 255]).unwrap();
        for a in 0..24u64 {
            gf.textures.insert(a, srgb_one.clone());
        }
        for b in 100..124u64 {
            gf.textures.insert(b, lin_one.clone());
        }
        // Build 520 distinct (base=a, normal=b) tuples in one frame (> MAX_CACHED_GROUPS = 512).
        let mut id = 0u64;
        'outer: for a in 0..22u64 {
            for b in 100..124u64 {
                gf.instances.push(Instance::new(
                    id,
                    "t",
                    Primitive::plane(1.0, 1.0),
                    Vec3::ZERO,
                    Material::default()
                        .with_base_color_texture(a, [1.0, 1.0], [0.0, 0.0])
                        .with_normal_texture(b, 1.0),
                ));
                id += 1;
                if id == 520 {
                    break 'outer;
                }
            }
        }
        gc.prepare(
            &r.device,
            &r.queue,
            &gf,
            &gf.instances,
            MAX_TEXTURE_CACHE_BYTES,
        );
        assert_eq!(gc.cached_group_count(), 520);
        // Next frame uses 1 fresh tuple -> cache shrinks cleanly back to MAX_CACHED_GROUPS (512),
        // evicting the 9 lexicographically smallest cold tuples from seq 1.
        gf.instances = vec![Instance::new(
            999,
            "fresh",
            Primitive::plane(1.0, 1.0),
            Vec3::ZERO,
            Material::default()
                .with_base_color_texture(23, [1.0, 1.0], [0.0, 0.0])
                .with_normal_texture(100, 1.0),
        )];
        gc.prepare(
            &r.device,
            &r.queue,
            &gf,
            &gf.instances,
            MAX_TEXTURE_CACHE_BYTES,
        );
        assert_eq!(gc.cached_group_count(), texture::MAX_CACHED_GROUPS);
        assert!(gc.has_group([Some(23), Some(100), None, None, None, None]));
        assert!(!gc.has_group([Some(0), Some(100), None, None, None, None]));
        assert!(!gc.has_group([Some(0), Some(108), None, None, None, None]));
        assert!(gc.has_group([Some(0), Some(109), None, None, None, None]));

        // 5d. MultiviewCapture with isolate: true excludes unselected texture uploads,
        //     shares 1 shadow pass across views, and exercises the cutout shadow pass cleanly.
        let mut mv_r = make_renderer(pref);
        let mut mv_frame = top_down_frame();
        mv_frame.sun.casts_shadow = true;
        mv_frame.sun.direction = Vec3::new(-0.3, -0.9, -0.2);
        mv_frame.textures.insert(
            1,
            TextureData::from_rgba_srgb(2, 1, [220, 180, 140, 255, 220, 180, 140, 0]).unwrap(),
        );
        mv_frame.textures.insert(
            2,
            TextureData::from_rgba_linear(1, 1, [180, 128, 220, 255]).unwrap(),
        );
        mv_frame.textures.insert(
            3,
            TextureData::from_rgba_linear(1, 1, [0, 120, 60, 255]).unwrap(),
        );
        mv_frame.textures.insert(
            4,
            TextureData::from_rgba_srgb(1, 1, [40, 200, 255, 255]).unwrap(),
        );
        mv_frame.textures.insert(
            888,
            TextureData::from_rgba_srgb(1, 1, [255, 0, 255, 255]).unwrap(),
        );
        mv_frame.instances.push(Instance::new(
            10,
            "pbr_box",
            Primitive::cube(1.0, 1.0, 1.0),
            Vec3::ZERO,
            Material::default()
                .with_base_color_texture(1, [1.0, 1.0], [0.0, 0.0])
                .with_normal_texture(2, 1.0)
                .with_metallic_roughness_texture(3)
                .with_emissive_texture(4, [0.5, 0.5, 0.5])
                .with_alpha_cutoff(0.5),
        ));
        mv_frame.instances.push(Instance::new(
            99,
            "excluded_prop",
            Primitive::cube(1.0, 1.0, 1.0),
            Vec3::new(6.0, 0.0, 0.0),
            Material::default().with_base_color_texture(888, [1.0, 1.0], [0.0, 0.0]),
        ));
        let cfg = MultiviewConfig {
            selection: InstanceSelection::Ids(vec![10]),
            isolate: true,
            views: vec![
                ViewSpec {
                    name: "front".into(),
                    camera: ViewCamera::SelectionOffset {
                        eye_offset: Vec3::new(0.0, 1.5, 4.0),
                        target_offset: Vec3::ZERO,
                        up: Vec3::Y,
                        fov_y_deg: 50.0,
                        near: 0.1,
                        far: 50.0,
                    },
                },
                ViewSpec {
                    name: "side".into(),
                    camera: ViewCamera::SelectionOffset {
                        eye_offset: Vec3::new(4.0, 1.5, 0.0),
                        target_offset: Vec3::ZERO,
                        up: Vec3::Y,
                        fov_y_deg: 50.0,
                        near: 0.1,
                        far: 50.0,
                    },
                },
            ],
            max_ticks: 1,
            width: 96,
            height: 96,
            cols: 2,
            pad: 4,
        };
        let mut cap = MultiviewCapture::new(cfg).unwrap();
        let shadows_before = mv_r.passes.shadows;
        cap.capture_frame(&mut mv_r, &mv_frame).unwrap();
        assert_eq!(mv_r.passes.shadows - shadows_before, 1);
        assert!(
            !mv_r.textures.has_image(888),
            "isolated MultiviewCapture must not upload unselected instance textures"
        );
        assert_eq!(mv_r.cached_texture_count(), 4);
        let out = cap.finish().unwrap();
        assert_eq!(out.images.len(), 2);
        assert!(out.images[0].metrics().mean_luma > 0.05);
        assert!(out.images[1].metrics().mean_luma > 0.05);
        assert_ne!(out.images[0].rgba(), out.images[1].rgba());
    }
}

#[test]
fn pbr_materials_on_headless_adapter() {
    let pref = if cfg!(target_os = "macos") {
        BackendPref::Auto
    } else {
        BackendPref::Software
    };
    let mut r = make_renderer(pref);
    run_pbr_suite(&mut r, pref);
}

#[test]
#[ignore = "requires a hardware GPU"]
fn pbr_materials_on_hardware() {
    let mut r = make_renderer(BackendPref::Hardware);
    eprintln!("{:?}", r.adapter_summary());
    run_pbr_suite(&mut r, BackendPref::Hardware);
}
