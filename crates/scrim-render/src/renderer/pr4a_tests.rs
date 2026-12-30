//! Lavapipe / hardware GPU pixel-QA tests for M7c PR 4a visual fidelity & post-FX:
//! pre-integrated skin SSS LUT, grazing fuzz, footprint-fading triplanar micro-detail,
//! 15-tap contact AO, depth-bilateral trimmed SSGI indirect bounce, 12-tap DoF with near-field bleed guard,
//! luminance-preserving `tint_key`, edge-aware `spatial_aa`, opt-in deterministic TPDF
//! `dither`, and `render()` / `render_to_view()` / `MultiviewCapture` parity.

use super::*;
use crate::ir::{
    Camera, ContactAoConfig, DirectionalLight, DofConfig, Environment, Frame, Instance, Material,
    PostFxConfig, Primitive, SpatialAaConfig, SsgiConfig, TextureData, TonemapMode,
};
use crate::multiview::{
    InstanceSelection, MultiviewCapture, MultiviewConfig, ViewCamera, ViewSpec,
};

fn test_renderer(width: u32, height: u32) -> Renderer {
    Renderer::new(RenderConfig {
        width,
        height,
        shadow_size: 256,
        backend: BackendPref::Auto,
    })
    .expect("renderer init")
}

fn host_device(
    format: wgpu::TextureFormat,
    width: u32,
    height: u32,
) -> (wgpu::Device, wgpu::Queue, Renderer) {
    let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
    desc.backends = wgpu::Backends::PRIMARY;
    let instance = wgpu::Instance::new(desc);
    let adapter = request_adapter(&instance, BackendPref::Auto).expect("adapter");
    let summary = AdapterSummary::from(adapter.get_info());
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("pr4a-test-device"),
        required_features: wgpu::Features::empty(),
        required_limits: required_limits(&adapter.limits()),
        ..wgpu::DeviceDescriptor::default()
    }))
    .expect("device");
    let renderer = Renderer::from_device(
        device.clone(),
        queue.clone(),
        summary,
        format,
        RenderConfig {
            width,
            height,
            shadow_size: 256,
            backend: BackendPref::Auto,
        },
    )
    .expect("from_device");
    (device, queue, renderer)
}

fn make_target(
    device: &wgpu::Device,
    format: wgpu::TextureFormat,
    width: u32,
    height: u32,
) -> (wgpu::Texture, wgpu::TextureView) {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("pr4a-host-target"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
    (tex, view)
}

fn readback_texture(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    tex: &wgpu::Texture,
    width: u32,
    height: u32,
    format: wgpu::TextureFormat,
) -> RenderedImage {
    let unpadded = width * 4;
    let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    let padded = unpadded.div_ceil(align) * align;
    let buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("pr4a-host-readback"),
        size: u64::from(padded) * u64::from(height),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    enc.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture: tex,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &buf,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(padded),
                rows_per_image: Some(height),
            },
        },
        wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
    );
    queue.submit(Some(enc.finish()));
    let slice = buf.slice(..);
    let (tx, rx) = mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    let _ = device.poll(wgpu::PollType::Wait {
        submission_index: None,
        timeout: None,
    });
    rx.recv().unwrap().unwrap();
    let mapped = slice.get_mapped_range().unwrap();
    let is_bgra = matches!(
        format,
        wgpu::TextureFormat::Bgra8Unorm | wgpu::TextureFormat::Bgra8UnormSrgb
    );
    let mut rgba = Vec::with_capacity((width * height * 4) as usize);
    for row in 0..height as usize {
        let start = row * padded as usize;
        let line = &mapped[start..start + unpadded as usize];
        if is_bgra {
            for px in line.as_chunks::<4>().0 {
                rgba.extend_from_slice(&[px[2], px[1], px[0], px[3]]);
            }
        } else {
            rgba.extend_from_slice(line);
        }
    }
    drop(mapped);
    buf.unmap();
    RenderedImage::new(width, height, rgba).unwrap()
}

fn mean_rgb_rect(img: &RenderedImage, x0: u32, y0: u32, x1: u32, y1: u32) -> [f64; 3] {
    let mut sum = [0.0_f64; 3];
    let mut n = 0.0_f64;
    let rgba = img.rgba();
    let w = img.width();
    for y in y0..y1 {
        for x in x0..x1 {
            let i = ((y * w + x) * 4) as usize;
            sum[0] += f64::from(rgba[i]);
            sum[1] += f64::from(rgba[i + 1]);
            sum[2] += f64::from(rgba[i + 2]);
            n += 1.0;
        }
    }
    [sum[0] / n, sum[1] / n, sum[2] / n]
}

fn luma_rgb(rgb: [f64; 3]) -> f64 {
    0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]
}

fn max_channel_diff(a: &RenderedImage, b: &RenderedImage) -> u8 {
    assert_eq!(a.width(), b.width());
    assert_eq!(a.height(), b.height());
    a.rgba()
        .iter()
        .zip(b.rgba())
        .map(|(&x, &y)| x.abs_diff(y))
        .max()
        .unwrap_or(0)
}

#[test]
fn sss_terminator_warms_skin_and_grazing_fuzz_brightens_rim() {
    let (w, h) = (96, 96);
    let mut r = test_renderer(w, h);

    // Dark studio, pure side sun (+X) so vertical center column x=48 sits right on the N·L=0 terminator.
    let base_scene = |mat: Material| Frame {
        camera: Camera {
            eye: Vec3::new(0.0, 0.0, 2.6),
            target: Vec3::ZERO,
            up: Vec3::Y,
            fov_y_deg: 45.0,
            near: 0.1,
            far: 40.0,
        },
        environment: Environment {
            sky_top: [0.02, 0.02, 0.02],
            sky_horizon: [0.02, 0.02, 0.02],
            ground_color: [0.02, 0.02, 0.02],
            ambient_intensity: 0.05,
            fog_color: [0.0; 3],
            fog_density: 0.0,
            transparent_background: false,
        },
        sun: DirectionalLight {
            direction: Vec3::new(-1.0, 0.0, 0.0), // shines from +X toward -X
            color: [1.0, 1.0, 1.0],
            intensity: 3.5,
            casts_shadow: false,
            shadow_bounds: None,
            shadow_bias: None,
            shadow_cascade: None,
            light_filter: None,
        },
        instances: vec![Instance::new(
            1,
            "head_sphere",
            Primitive::Sphere {
                radius: 0.85,
                segments: 32,
                rings: 16,
            },
            Vec3::ZERO,
            mat,
        )],
        ..Frame::default()
    };

    // 1. Skin SSS terminator warmth shift (R - B increases across terminator column x=44..52).
    let neutral_skin = Material::matte(0.85, 0.85, 0.85, 0.55);
    let img_no_sss = r.render(&base_scene(neutral_skin)).unwrap();
    let img_sss = r
        .render(&base_scene(neutral_skin.with_sss(1.0, 0.85)))
        .unwrap();

    let term_no = mean_rgb_rect(&img_no_sss, 44, 38, 52, 58);
    let term_yes = mean_rgb_rect(&img_sss, 44, 38, 52, 58);
    let warmth_no = term_no[0] - term_no[2];
    let warmth_yes = term_yes[0] - term_yes[2];
    assert!(
        warmth_yes > warmth_no + 8.0,
        "SSS terminator must shift warm (R - B): no_sss={term_no:?} sss={term_yes:?}"
    );
    assert!(
        term_yes[0] > term_no[0] + 8.0,
        "SSS terminator red channel must brighten across shadow edge: {term_no:?} -> {term_yes:?}"
    );

    // 2. Grazing fuzz rim brightening: rim brightens markedly more than center facing camera.
    let mut fuzz_scene = base_scene(Material::matte(0.25, 0.25, 0.25, 0.75));
    fuzz_scene.environment.ambient_intensity = 0.6;
    fuzz_scene.environment.sky_top = [0.6, 0.6, 0.6];
    fuzz_scene.environment.sky_horizon = [0.6, 0.6, 0.6];
    fuzz_scene.environment.ground_color = [0.6, 0.6, 0.6];
    fuzz_scene.sun.direction = Vec3::new(0.0, 0.0, -1.0); // front-lit
    let img_no_fuzz = r.render(&fuzz_scene).unwrap();
    fuzz_scene.instances[0].material = fuzz_scene.instances[0]
        .material
        .with_fuzz([1.0, 0.95, 0.9], 1.0);
    let img_fuzz = r.render(&fuzz_scene).unwrap();

    // Sphere projects roughly onto radius ~40 px around center (48, 48); top rim sits at y ~ 8..14.
    let center_no = luma_rgb(mean_rgb_rect(&img_no_fuzz, 44, 44, 52, 52));
    let center_yes = luma_rgb(mean_rgb_rect(&img_fuzz, 44, 44, 52, 52));
    let rim_no = luma_rgb(mean_rgb_rect(&img_no_fuzz, 44, 10, 52, 15));
    let rim_yes = luma_rgb(mean_rgb_rect(&img_fuzz, 44, 10, 52, 15));
    let center_gain = center_yes - center_no;
    let rim_gain = rim_yes - rim_no;
    assert!(
        rim_gain > 12.0 && rim_gain > center_gain * 3.0,
        "grazing fuzz must brighten rim ({rim_gain:.2}) much more than center ({center_gain:.2})"
    );
}

#[test]
fn micro_detail_perturbs_closeup_and_widens_distant_roughness() {
    let (w, h) = (96, 96);
    let mut r = test_renderer(w, h);

    // High-contrast 8x8 linear micro-detail map: alternating +X/-X slopes and dark cavities.
    let mut rgba = Vec::with_capacity(8 * 8 * 4);
    for y in 0..8u32 {
        for x in 0..8u32 {
            let ridge = (x + y) % 2 == 0;
            if ridge {
                rgba.extend_from_slice(&[245, 245, 255, 255]);
            } else {
                rgba.extend_from_slice(&[10, 10, 40, 255]);
            }
        }
    }
    let micro_tex = TextureData::from_rgba_linear(8, 8, rgba).unwrap();

    // Close-up: micro-detail texture strongly modulates flat matte plane.
    let mut close_base = Frame {
        camera: Camera {
            eye: Vec3::new(0.0, 1.2, 0.2),
            target: Vec3::ZERO,
            up: Vec3::Y,
            fov_y_deg: 45.0,
            near: 0.05,
            far: 400.0,
        },
        sun: DirectionalLight {
            direction: Vec3::new(-0.7, -0.7, -0.2),
            color: [1.0, 1.0, 1.0],
            intensity: 3.0,
            casts_shadow: false,
            shadow_bounds: None,
            shadow_bias: None,
            shadow_cascade: None,
            light_filter: None,
        },
        instances: vec![Instance::new(
            1,
            "plate",
            Primitive::plane(4.0, 4.0),
            Vec3::ZERO,
            Material::matte(0.6, 0.6, 0.6, 0.12),
        )],
        ..Frame::default()
    };
    let close_plain = r.render(&close_base).unwrap();
    close_base.textures.insert(7, micro_tex.clone());
    close_base.instances[0].material = close_base.instances[0]
        .material
        .with_micro_detail_texture(7, 8.0, 1.5);
    let close_micro = r.render(&close_base).unwrap();
    assert!(
        max_channel_diff(&close_plain, &close_micro) > 20,
        "close-up micro-detail must visibly perturb surface shading"
    );

    // Far view (footprint >> texel_world): variance-to-roughness folding softens tight mirror specular peak.
    let mut far_base = Frame {
        camera: Camera {
            eye: Vec3::new(0.0, 35.0, 35.0),
            target: Vec3::ZERO,
            up: Vec3::Y,
            fov_y_deg: 45.0,
            near: 0.5,
            far: 400.0,
        },
        environment: Environment {
            sky_top: [0.05, 0.05, 0.05],
            sky_horizon: [0.05, 0.05, 0.05],
            ground_color: [0.05, 0.05, 0.05],
            ambient_intensity: 0.05,
            fog_color: [0.0; 3],
            fog_density: 0.0,
            transparent_background: false,
        },
        sun: DirectionalLight {
            // Mirror reflection straight into camera at (0, 35, 35) for a +Y normal.
            direction: Vec3::new(0.0, -1.0, 1.0),
            color: [1.0, 1.0, 1.0],
            intensity: 8.0,
            casts_shadow: false,
            shadow_bounds: None,
            shadow_bias: None,
            shadow_cascade: None,
            light_filter: None,
        },
        instances: vec![Instance::new(
            1,
            "far_plate",
            Primitive::plane(15.0, 15.0),
            Vec3::ZERO,
            Material::metal(0.9, 0.9, 0.9, 0.08),
        )],
        ..Frame::default()
    };
    let far_sharp = r.render(&far_base).unwrap();
    far_base.textures.insert(7, micro_tex);
    far_base.instances[0].material = far_base.instances[0]
        .material
        .with_micro_detail_texture(7, 32.0, 1.8);
    let far_folded = r.render(&far_base).unwrap();

    let peak_sharp = luma_rgb(mean_rgb_rect(&far_sharp, 42, 42, 54, 54));
    let peak_folded = luma_rgb(mean_rgb_rect(&far_folded, 42, 42, 54, 54));
    assert!(
        peak_folded < peak_sharp - 10.0,
        "distant micro-detail roughness folding must lower sharp specular peak: sharp={peak_sharp:.2} folded={peak_folded:.2}"
    );
}

#[test]
fn hdr_contact_ao_ssgi_dof_tint_key_spatial_aa_and_tpdf_dither_pass_pixel_qa() {
    let (w, h) = (96, 72);
    let mut r = test_renderer(w, h);

    // 1. Contact AO: cube sitting on matte floor -> crease near cube base darkens, open floor unchanged.
    let mut ao_frame = Frame {
        camera: Camera {
            eye: Vec3::new(0.0, 2.2, 3.6),
            target: Vec3::new(0.0, 0.2, 0.0),
            up: Vec3::Y,
            fov_y_deg: 45.0,
            near: 0.1,
            far: 50.0,
        },
        environment: Environment {
            sky_top: [0.6, 0.6, 0.6],
            sky_horizon: [0.6, 0.6, 0.6],
            ground_color: [0.5, 0.5, 0.5],
            ambient_intensity: 0.45,
            fog_color: [0.0; 3],
            fog_density: 0.0,
            transparent_background: false,
        },
        sun: DirectionalLight {
            direction: Vec3::new(0.0, -1.0, -0.15),
            color: [1.0, 1.0, 1.0],
            intensity: 1.0,
            casts_shadow: false,
            shadow_bounds: None,
            shadow_bias: None,
            shadow_cascade: None,
            light_filter: None,
        },
        instances: vec![
            Instance::new(
                1,
                "floor",
                Primitive::plane(8.0, 8.0),
                Vec3::ZERO,
                Material::matte(0.55, 0.55, 0.55, 0.85),
            ),
            Instance::new(
                2,
                "block",
                Primitive::cube(0.55, 0.55, 0.55),
                Vec3::new(0.0, 0.55, 0.0),
                Material::matte(0.55, 0.55, 0.55, 0.85),
            ),
        ],
        post_fx: PostFxConfig {
            hdr_pipeline: true,
            ..PostFxConfig::default()
        },
        ..Frame::default()
    };
    let no_ao = r.render(&ao_frame).unwrap();
    ao_frame.post_fx.contact_ao = ContactAoConfig {
        enabled: true,
        radius_px: 14.0,
        world_radius: 1.0,
        bias: 0.02,
        strength: 1.5,
    };
    let with_ao = r.render(&ao_frame).unwrap();

    // Front cube-floor crease projects onto y ~ 46.3 (x=36..60, y=46..51) vs open corner (x=4..16, y=58..68).
    let crease_no = luma_rgb(mean_rgb_rect(&no_ao, 36, 46, 60, 51));
    let crease_yes = luma_rgb(mean_rgb_rect(&with_ao, 36, 46, 60, 51));
    let open_no = luma_rgb(mean_rgb_rect(&no_ao, 4, 58, 16, 68));
    let open_yes = luma_rgb(mean_rgb_rect(&with_ao, 4, 58, 16, 68));
    assert!(
        crease_yes < crease_no - 6.0,
        "contact AO must darken cube-floor crease: no={crease_no:.2} yes={crease_yes:.2}"
    );
    assert!(
        (open_yes - open_no).abs() < 3.0,
        "contact AO must leave flat open floor unoccluded: no={open_no:.2} yes={open_yes:.2}"
    );
    // Enabling spatial_aa alongside contact_ao must not undo AO darkening on the crease.
    let mut ao_plus_aa = ao_frame.clone();
    ao_plus_aa.post_fx.spatial_aa = SpatialAaConfig {
        enabled: true,
        strength: 1.0,
        edge_threshold: 0.08,
    };
    let with_ao_aa = r.render(&ao_plus_aa).unwrap();
    let crease_ao_aa = luma_rgb(mean_rgb_rect(&with_ao_aa, 36, 46, 60, 51));
    assert!(
        (crease_ao_aa - crease_yes).abs() < 5.0,
        "spatial_aa must preserve contact_ao crease darkening: ao={crease_yes:.2} ao+aa={crease_ao_aa:.2}"
    );

    // 2. SSGI indirect bounce: glowing red floor next to dark/shadowed white wall warms the wall.
    let mut ssgi_frame = Frame {
        camera: Camera {
            eye: Vec3::new(0.0, 0.8, 3.0),
            target: Vec3::new(0.0, 0.5, 0.0),
            up: Vec3::Y,
            fov_y_deg: 50.0,
            near: 0.1,
            far: 40.0,
        },
        environment: Environment {
            sky_top: [0.05, 0.05, 0.05],
            sky_horizon: [0.05, 0.05, 0.05],
            ground_color: [0.05, 0.05, 0.05],
            ambient_intensity: 0.1,
            fog_color: [0.0; 3],
            fog_density: 0.0,
            transparent_background: false,
        },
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
        instances: vec![
            Instance::new(
                1,
                "red_floor",
                Primitive::plane(4.0, 4.0),
                Vec3::ZERO,
                Material::emissive(1.0, 0.05, 0.05, 3.0),
            ),
            Instance::new(
                2,
                "white_wall",
                Primitive::cube(3.0, 2.0, 0.15),
                Vec3::new(0.0, 1.0, -0.5),
                Material::matte(0.9, 0.9, 0.9, 0.9),
            ),
        ],
        post_fx: PostFxConfig {
            hdr_pipeline: true,
            ..PostFxConfig::default()
        },
        ..Frame::default()
    };
    let no_ssgi = r.render(&ssgi_frame).unwrap();
    ssgi_frame.post_fx.ssgi = SsgiConfig {
        enabled: true,
        radius_px: 20.0,
        intensity: 1.0,
        depth_falloff: 2.0,
    };
    let with_ssgi = r.render(&ssgi_frame).unwrap();
    let wall_no = mean_rgb_rect(&no_ssgi, 28, 30, 68, 42);
    let wall_yes = mean_rgb_rect(&with_ssgi, 28, 30, 68, 42);
    assert!(
        (wall_yes[0] - wall_yes[2]) > (wall_no[0] - wall_no[2]) + 15.0,
        "SSGI must bounce warm red radiance onto shadowed white wall: no={wall_no:?} yes={wall_yes:?}"
    );

    // 3. DoF bokeh blur + near-field bleed guard.
    let mut checker_bg = Material::matte(0.9, 0.9, 0.9, 0.8);
    checker_bg.checker_scale = 2.0;
    let mut dof_frame = Frame {
        camera: Camera {
            eye: Vec3::new(0.0, 0.6, 4.0),
            target: Vec3::new(0.0, 0.6, 0.0),
            up: Vec3::Y,
            fov_y_deg: 50.0,
            near: 0.1,
            far: 60.0,
        },
        sun: DirectionalLight {
            direction: Vec3::new(-0.3, -0.8, -0.5),
            color: [1.0, 1.0, 1.0],
            intensity: 2.5,
            casts_shadow: false,
            shadow_bounds: None,
            shadow_bias: None,
            shadow_cascade: None,
            light_filter: None,
        },
        instances: vec![
            // Sharp focused foreground green block at z = +2.0 (view_z = 2.0 m).
            Instance::new(
                1,
                "fg_focus",
                Primitive::cube(0.32, 0.32, 0.2),
                Vec3::new(-0.35, 0.6, 2.0),
                Material::emissive(0.05, 1.0, 0.05, 1.5),
            ),
            // High-contrast vertical background wall at z = -10.0 (view_z = 14.0 m).
            Instance::new(
                2,
                "bg_wall",
                Primitive::cube(12.0, 8.0, 0.2),
                Vec3::new(0.0, 0.6, -10.0),
                checker_bg,
            )
            .with_rotation(scrim_math::spatial::quat_from_rotation_x(0.3)),
        ],
        post_fx: PostFxConfig {
            hdr_pipeline: true,
            ..PostFxConfig::default()
        },
        ..Frame::default()
    };
    let no_dof = r.render(&dof_frame).unwrap();
    dof_frame.post_fx.dof = DofConfig {
        enabled: true,
        focus_dist: 2.0,
        focus_range: 3.0,
        max_blur_px: 10.0,
    };
    let with_dof = r.render(&dof_frame).unwrap();
    // Measure high-frequency horizontal gradient variance on the right-side background wall (x=54..88, y=16..56).
    let bg_grad = |img: &RenderedImage| -> f64 {
        let mut s = 0.0_f64;
        let rgba = img.rgba();
        let iw = img.width();
        for y in 16..56u32 {
            for x in 54..88u32 {
                let i = ((y * iw + x) * 4) as usize;
                let j = ((y * iw + (x + 1)) * 4) as usize;
                s += (f64::from(rgba[i]) - f64::from(rgba[j])).abs();
            }
        }
        s
    };
    let grad_sharp = bg_grad(&no_dof);
    let grad_blur = bg_grad(&with_dof);
    assert!(
        grad_blur < grad_sharp * 0.75,
        "DoF must blur distant background: grad_sharp={grad_sharp:.1} grad_blur={grad_blur:.1}"
    );
    // Near-field bleed guard: background pixels just right of the bright green foreground cube
    // (fg_focus right edge projects to x ~ 46.7) must not gain green tint relative to no_dof.
    let bg_adj_no = mean_rgb_rect(&no_dof, 48, 30, 56, 44);
    let bg_adj_yes = mean_rgb_rect(&with_dof, 48, 30, 56, 44);
    let green_shift = (bg_adj_yes[1] - bg_adj_yes[0]) - (bg_adj_no[1] - bg_adj_no[0]);
    assert!(
        green_shift < 8.0,
        "DoF near-field guard must block sharp green foreground bleeding into background: no={bg_adj_no:?} yes={bg_adj_yes:?} shift={green_shift:.2}"
    );

    // 4. Luminance-preserving tint_key: strong warm tint shifts chroma R > B while preserving mean luma.
    let mut tint_frame = Frame {
        camera: ao_frame.camera.clone(),
        environment: ao_frame.environment.clone(),
        sun: ao_frame.sun.clone(),
        instances: vec![Instance::new(
            1,
            "neutral_floor",
            Primitive::plane(8.0, 8.0),
            Vec3::ZERO,
            Material::matte(0.6, 0.6, 0.6, 0.8),
        )],
        post_fx: PostFxConfig {
            hdr_pipeline: true,
            ..PostFxConfig::default()
        },
        ..Frame::default()
    };
    let untinted = r.render(&tint_frame).unwrap();
    tint_frame.post_fx.tint_key = [1.45, 1.0, 0.55];
    let tinted = r.render(&tint_frame).unwrap();
    let rgb_un = mean_rgb_rect(&untinted, 20, 40, 76, 68);
    let rgb_ti = mean_rgb_rect(&tinted, 20, 40, 76, 68);
    assert!(
        (rgb_ti[0] - rgb_ti[2]) > (rgb_un[0] - rgb_un[2]) + 25.0,
        "tint_key must shift chroma warm: un={rgb_un:?} ti={rgb_ti:?}"
    );
    assert!(
        (luma_rgb(rgb_ti) - luma_rgb(rgb_un)).abs() < 12.0,
        "tint_key must approximately preserve luminance: un_luma={:.1} ti_luma={:.1}",
        luma_rgb(rgb_un),
        luma_rgb(rgb_ti)
    );

    // 5. Edge-aware spatial AA: softens high-contrast diagonal silhouette without altering flat interior.
    let mut aa_frame = Frame {
        camera: Camera {
            eye: Vec3::new(0.0, 0.0, 3.0),
            target: Vec3::ZERO,
            up: Vec3::Y,
            fov_y_deg: 45.0,
            near: 0.1,
            far: 40.0,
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
            direction: Vec3::new(0.0, 0.0, -1.0),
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
                "diag_box",
                Primitive::cube(0.75, 0.75, 0.1),
                Vec3::ZERO,
                Material::emissive(1.0, 1.0, 1.0, 2.0),
            )
            .with_rotation(scrim_math::spatial::quat_from_rotation_z(0.65)),
        ],
        post_fx: PostFxConfig {
            hdr_pipeline: true,
            ..PostFxConfig::default()
        },
        ..Frame::default()
    };
    let no_aa = r.render(&aa_frame).unwrap();
    aa_frame.post_fx.spatial_aa = SpatialAaConfig {
        enabled: true,
        strength: 1.0,
        edge_threshold: 0.1,
    };
    let with_aa = r.render(&aa_frame).unwrap();
    // Count intermediate mid-gray pixels (20 < r < 200): spatial AA introduces smooth edge transitions.
    let mid_pixels = |img: &RenderedImage| -> usize {
        img.rgba()
            .as_chunks::<4>()
            .0
            .iter()
            .filter(|px| px[0] > 20 && px[0] < 200)
            .count()
    };
    assert!(
        mid_pixels(&with_aa) > mid_pixels(&no_aa) + 20,
        "spatial AA must soften aliased diagonal edges: no_aa={} with_aa={}",
        mid_pixels(&no_aa),
        mid_pixels(&with_aa)
    );
    // Flat bright interior center stays unchanged.
    let center_idx = ((36 * w + 48) * 4) as usize;
    assert_eq!(
        &no_aa.rgba()[center_idx..center_idx + 4],
        &with_aa.rgba()[center_idx..center_idx + 4],
        "spatial AA must leave flat interior center untouched"
    );

    // 6. Deterministic opt-in TPDF dither: repeatable across runs and bounded ±2 LSB
    // (Unorm vs hardware Srgb single-encoding parity is verified in the full-stack test below).
    let mut dither_frame = tint_frame.clone();
    dither_frame.post_fx.tint_key = [1.0, 1.0, 1.0];
    dither_frame.post_fx.exposure = 0.08; // dark smooth gradient where quantization banding appears
    let no_dither = r.render(&dither_frame).unwrap();
    dither_frame.post_fx.dither = true;
    let dither_1 = r.render(&dither_frame).unwrap();
    let dither_2 = r.render(&dither_frame).unwrap();
    assert_eq!(
        max_channel_diff(&dither_1, &dither_2),
        0,
        "TPDF dither must be 100% deterministic across repeated renders"
    );
    let dither_delta = max_channel_diff(&no_dither, &dither_1);
    assert!(
        (1..=2).contains(&dither_delta),
        "TPDF dither must perturb by 1..=2 LSB, got {dither_delta}"
    );
}

#[test]
fn pass1_regressions_border_normal_large_scale_camera_and_dof_blur_r_aa_gate() {
    let (w, h) = (96, 72);
    let mut r = test_renderer(w, h);

    // 1. Border estimate_normal regression (P1-1a): crease extending to x=0 must darken cleanly at x=0,
    // not collapse n_est to -cam_fwd on viewport edges.
    let mut border_frame = Frame {
        camera: Camera {
            eye: Vec3::new(0.0, 2.2, 3.6),
            target: Vec3::new(0.0, 0.2, 0.0),
            up: Vec3::Y,
            fov_y_deg: 45.0,
            near: 0.1,
            far: 50.0,
        },
        environment: Environment {
            sky_top: [0.6, 0.6, 0.6],
            sky_horizon: [0.6, 0.6, 0.6],
            ground_color: [0.5, 0.5, 0.5],
            ambient_intensity: 0.45,
            fog_color: [0.0; 3],
            fog_density: 0.0,
            transparent_background: false,
        },
        sun: DirectionalLight {
            direction: Vec3::new(0.0, -1.0, -0.15),
            color: [1.0, 1.0, 1.0],
            intensity: 1.0,
            casts_shadow: false,
            shadow_bounds: None,
            shadow_bias: None,
            shadow_cascade: None,
            light_filter: None,
        },
        instances: vec![
            Instance::new(
                1,
                "wide_floor",
                Primitive::plane(12.0, 12.0),
                Vec3::ZERO,
                Material::matte(0.55, 0.55, 0.55, 0.85),
            ),
            Instance::new(
                2,
                "wide_wall",
                Primitive::cube(12.0, 0.6, 0.55),
                Vec3::new(0.0, 0.6, 0.0),
                Material::matte(0.55, 0.55, 0.55, 0.85),
            ),
        ],
        post_fx: PostFxConfig {
            hdr_pipeline: true,
            ..PostFxConfig::default()
        },
        ..Frame::default()
    };
    let border_no_ao = r.render(&border_frame).unwrap();
    border_frame.post_fx.contact_ao = ContactAoConfig {
        enabled: true,
        radius_px: 14.0,
        world_radius: 1.0,
        bias: 0.02,
        strength: 1.5,
    };
    let border_ao = r.render(&border_frame).unwrap();
    // Column x=0..1 and x=w-1..w along the crease y=46..51 must darken similarly to interior x=8..12.
    let left_no = luma_rgb(mean_rgb_rect(&border_no_ao, 0, 46, 1, 51));
    let left_ao = luma_rgb(mean_rgb_rect(&border_ao, 0, 46, 1, 51));
    let right_no = luma_rgb(mean_rgb_rect(&border_no_ao, w - 1, 46, w, 51));
    let right_ao = luma_rgb(mean_rgb_rect(&border_ao, w - 1, 46, w, 51));
    let inner_ao = luma_rgb(mean_rgb_rect(&border_ao, 8, 46, 12, 51));
    assert!(
        left_ao < left_no - 6.0 && right_ao < right_no - 6.0,
        "viewport-edge crease AO must darken cleanly: left {left_no:.2}->{left_ao:.2}, right {right_no:.2}->{right_ao:.2}"
    );
    assert!(
        (left_ao - inner_ao).abs() < 12.0 && (right_ao - inner_ao).abs() < 12.0,
        "viewport-edge AO must stay consistent with interior crease: left={left_ao:.2} right={right_ao:.2} inner={inner_ao:.2}"
    );

    // 2. Large-scale camera regression (P1-1b): near=1e16, far=1e22 with geometry at view_z~4e21
    // (where unscaled cross(dy, dx) ~ (4e19)^2 overflows f32::MAX) must stay finite with AO+SSGI+DoF+AA+dither.
    let huge_frame = Frame {
        camera: Camera {
            eye: Vec3::new(0.0, 2.0e18, 3.5e18),
            target: Vec3::ZERO,
            up: Vec3::Y,
            fov_y_deg: 50.0,
            near: 1.0e16,
            far: 1.0e22,
        },
        environment: Environment {
            sky_top: [0.5, 0.55, 0.65],
            sky_horizon: [0.6, 0.62, 0.66],
            ground_color: [0.4, 0.4, 0.4],
            ambient_intensity: 0.6,
            fog_color: [0.0; 3],
            fog_density: 0.0,
            transparent_background: false,
        },
        sun: DirectionalLight {
            direction: Vec3::new(-0.3, -1.0, -0.4),
            color: [1.0, 1.0, 1.0],
            intensity: 1.5,
            casts_shadow: false,
            shadow_bounds: None,
            shadow_bias: None,
            shadow_cascade: None,
            light_filter: None,
        },
        instances: vec![
            // Small shadow-bounds anchor keeps light-space projection finite while huge_wall sits at view_z~4e21.
            Instance::new(
                1,
                "shadow_anchor",
                Primitive::cube(1.0, 1.0, 1.0),
                Vec3::ZERO,
                Material::matte(0.5, 0.5, 0.5, 0.8),
            ),
            {
                let mut inst = Instance::new(
                    2,
                    "huge_wall",
                    Primitive::cube(5.0e21, 5.0e21, 1.0e20),
                    Vec3::new(0.0, 0.0, -4.0e21),
                    Material::matte(0.65, 0.62, 0.58, 0.8),
                );
                inst.cast_shadow = false;
                inst
            },
        ],
        post_fx: PostFxConfig {
            hdr_pipeline: true,
            contact_ao: ContactAoConfig {
                enabled: true,
                ..ContactAoConfig::default()
            },
            ssgi: SsgiConfig {
                enabled: true,
                intensity: 0.4,
                ..SsgiConfig::default()
            },
            dof: DofConfig {
                enabled: true,
                focus_dist: 1.0e3,
                focus_range: 1.0e2,
                max_blur_px: 4.0,
            },
            spatial_aa: SpatialAaConfig {
                enabled: true,
                ..SpatialAaConfig::default()
            },
            dither: true,
            ..PostFxConfig::default()
        },
        ..Frame::default()
    };
    let huge_img = r.render(&huge_frame).unwrap();
    assert!(
        huge_img
            .rgba()
            .as_chunks::<4>()
            .0
            .iter()
            .all(|px| px[3] == 255),
        "large-scale camera render must produce opaque finite pixels"
    );
    let huge_luma = luma_rgb(mean_rgb_rect(&huge_img, 16, 16, 80, 56));
    assert!(
        huge_luma > 30.0,
        "large-scale camera must not collapse to black/NaN under AO+SSGI: luma={huge_luma:.2}"
    );

    // 3. DoF blur_r vs spatial_aa gate regression (P1-2):
    // Plane at view_z=10.0 with focus_dist=8.0, focus_range=4.0, max_blur_px=24.0 => center_coc=0.5, blur_r=12.0 px.
    // spatial_aa must skip completely (max_channel_diff == 0) instead of injecting sharp raw contrast.
    let mut checker = Material::matte(0.9, 0.9, 0.9, 0.8);
    checker.checker_scale = 2.0;
    let mut dof_aa_frame = Frame {
        camera: Camera {
            eye: Vec3::new(0.0, 0.0, 10.0),
            target: Vec3::ZERO,
            up: Vec3::Y,
            fov_y_deg: 50.0,
            near: 0.1,
            far: 40.0,
        },
        sun: DirectionalLight {
            direction: Vec3::new(-0.2, -0.5, -0.8),
            color: [1.0, 1.0, 1.0],
            intensity: 2.0,
            casts_shadow: false,
            shadow_bounds: None,
            shadow_bias: None,
            shadow_cascade: None,
            light_filter: None,
        },
        instances: vec![
            Instance::new(
                1,
                "checker_wall",
                Primitive::cube(12.0, 12.0, 0.1),
                Vec3::new(0.0, 0.0, -0.1),
                checker,
            )
            .with_rotation(scrim_math::spatial::quat_from_rotation_x(0.35)),
        ],
        post_fx: PostFxConfig {
            hdr_pipeline: true,
            dof: DofConfig {
                enabled: true,
                focus_dist: 8.0,
                focus_range: 4.0,
                max_blur_px: 24.0,
            },
            ..PostFxConfig::default()
        },
        ..Frame::default()
    };
    let dof_only = r.render(&dof_aa_frame).unwrap();
    dof_aa_frame.post_fx.spatial_aa = SpatialAaConfig {
        enabled: true,
        strength: 1.0,
        edge_threshold: 0.05,
    };
    let dof_with_aa = r.render(&dof_aa_frame).unwrap();
    let mut max_center_diff = 0u8;
    for y in 16..56u32 {
        for x in 16..80u32 {
            let i = ((y * w + x) * 4) as usize;
            for c in 0..3 {
                max_center_diff =
                    max_center_diff.max(dof_only.rgba()[i + c].abs_diff(dof_with_aa.rgba()[i + c]));
            }
        }
    }
    assert_eq!(
        max_center_diff, 0,
        "spatial_aa must not run on heavily DoF-blurred pixels (blur_r=12px, center_coc=0.5)"
    );
}

#[test]
fn pr4a_full_stack_matches_across_render_render_to_view_and_multiview() {
    let (w, h) = (64, 48);
    let mut micro_px = Vec::with_capacity(4 * 4 * 4);
    for i in 0..16u8 {
        micro_px.extend_from_slice(&[110 + i * 2, 140 - i * 2, 220, 255]);
    }
    let mut frame = Frame {
        camera: Camera {
            eye: Vec3::new(0.0, 1.8, 3.8),
            target: Vec3::new(0.0, 0.4, 0.0),
            up: Vec3::Y,
            fov_y_deg: 50.0,
            near: 0.1,
            far: 60.0,
        },
        instances: vec![
            Instance::new(
                1,
                "floor",
                Primitive::plane(8.0, 8.0),
                Vec3::ZERO,
                Material::matte(0.7, 0.65, 0.6, 0.6).with_micro_detail_texture(1, 6.0, 0.8),
            ),
            Instance::new(
                2,
                "character",
                Primitive::Sphere {
                    radius: 0.6,
                    segments: 24,
                    rings: 12,
                },
                Vec3::new(0.0, 0.6, 0.0),
                Material::matte(0.85, 0.68, 0.58, 0.45)
                    .with_sss(0.85, 0.65)
                    .with_fuzz([0.95, 0.85, 0.8], 0.4),
            ),
        ],
        post_fx: PostFxConfig {
            hdr_pipeline: true,
            tonemap: TonemapMode::AgX,
            exposure: 1.05,
            depth_fog: true,
            bloom: crate::ir::BloomConfig {
                enabled: true,
                threshold: 0.8,
                soft_knee: 0.4,
                intensity: 0.25,
                mip_levels: 3,
                ..crate::ir::BloomConfig::default()
            },
            outline: crate::ir::OutlineConfig {
                enabled: true,
                color: [0.05, 0.05, 0.08],
                strength: 0.75,
                depth_threshold: 0.12,
            },
            contact_ao: ContactAoConfig {
                enabled: true,
                ..ContactAoConfig::default()
            },
            ssgi: SsgiConfig {
                enabled: true,
                ..SsgiConfig::default()
            },
            dof: DofConfig {
                enabled: true,
                focus_dist: 3.8,
                focus_range: 4.0,
                max_blur_px: 4.0,
            },
            spatial_aa: SpatialAaConfig {
                enabled: true,
                ..SpatialAaConfig::default()
            },
            tint_key: [1.08, 1.0, 0.92],
            dither: true,
            ..PostFxConfig::default()
        },
        ..Frame::default()
    };
    frame
        .textures
        .insert(1, TextureData::from_rgba_linear(4, 4, micro_px).unwrap());

    let mut base_r = test_renderer(w, h);
    let capture_unorm = base_r.render(&frame).unwrap();

    for fmt in [
        wgpu::TextureFormat::Rgba8Unorm,
        wgpu::TextureFormat::Rgba8UnormSrgb,
        wgpu::TextureFormat::Bgra8Unorm,
        wgpu::TextureFormat::Bgra8UnormSrgb,
    ] {
        let (dev, q, mut r) = host_device(fmt, w, h);
        let (tex, view) = make_target(&dev, fmt, w, h);
        r.render_to_view(&frame, &view, w, h).unwrap();
        let via_view = readback_texture(&dev, &q, &tex, w, h, fmt);
        let via_render = r.render(&frame).unwrap();
        assert!(
            max_channel_diff(&via_view, &via_render) <= 1,
            "{fmt:?} render_to_view vs render mismatch"
        );
        assert!(
            max_channel_diff(&capture_unorm, &via_view) <= 2,
            "{fmt:?} sRGB single-encoding parity mismatch"
        );
    }

    let mut mv = MultiviewCapture::new(MultiviewConfig {
        selection: InstanceSelection::Ids(vec![2]),
        isolate: false,
        views: vec![ViewSpec {
            name: "main".into(),
            camera: ViewCamera::Absolute(frame.camera.clone()),
        }],
        max_ticks: 1,
        width: w,
        height: h,
        cols: 1,
        pad: 0,
    })
    .unwrap();
    mv.capture_frame(&mut base_r, &frame).unwrap();
    let out = mv.finish().unwrap();
    assert!(
        max_channel_diff(&out.images[0], &capture_unorm) <= 1,
        "MultiviewCapture must match standalone render for full PR 4a stack"
    );
}

#[test]
fn ssgi_suppresses_isolated_hdr_glint_echoes_across_hues_and_widths() {
    // Issue #105 minimal repro: tiny 32x-emissive square on a matte slab must NOT repeat as a
    // ring of 10 bright ghost copies across the 8 <= r < 48 px annulus when SSGI is enabled.
    // Broad diffuse bounce preservation is paired-verified in
    // `hdr_contact_ao_ssgi_dof_tint_key_spatial_aa_and_tpdf_dither_pass_pixel_qa`.
    let (w, h) = (256, 256);
    let mut r = test_renderer(w, h);
    let mut frame = Frame {
        camera: Camera {
            eye: Vec3::Z * 2.0,
            target: Vec3::ZERO,
            up: Vec3::Y,
            fov_y_deg: 40.0,
            near: 0.1,
            far: 5.0,
        },
        instances: vec![
            Instance::new(
                1,
                "slab",
                Primitive::cube(2.0, 2.0, 0.02),
                Vec3::ZERO,
                Material::matte(0.28, 0.23, 0.22, 0.81),
            ),
            Instance::new(
                2,
                "spot",
                Primitive::cube(0.024, 0.024, 0.008),
                Vec3::Z * 0.016,
                Material::emissive(1.0, 0.26, 0.03, 32.0),
            ),
        ],
        ..Frame::default()
    };
    frame.sun.direction = Vec3::NEG_Z;
    frame.sun.intensity = 1.0;
    frame.sun.casts_shadow = false;
    frame.environment.fog_density = 0.0;
    frame.environment.ambient_intensity = 0.2;
    frame.post_fx.hdr_pipeline = true;
    frame.post_fx.ssgi = SsgiConfig {
        enabled: false,
        radius_px: 44.0,
        intensity: 0.207,
        depth_falloff: 0.23,
    };

    let measure_annulus =
        |img: &RenderedImage, ch: usize, r_min: usize, r_max: usize| -> (u8, u8, usize) {
            let mut low = u8::MAX;
            let mut high = 0u8;
            let mut bright = 0usize;
            for (i, px) in img.rgba().as_chunks::<4>().0.iter().enumerate() {
                let dx = (i % (w as usize)).abs_diff(128);
                let dy = (i / (w as usize)).abs_diff(128);
                let r2 = dx * dx + dy * dy;
                if (r_min * r_min..r_max * r_max).contains(&r2) {
                    let v = px[ch];
                    low = low.min(v);
                    high = high.max(v);
                    bright += usize::from(v > 160);
                }
            }
            (low, high, bright)
        };

    let off = r.render(&frame).unwrap();
    let (off_low, off_high, off_bright) = measure_annulus(&off, 0, 8, 48);
    assert_eq!(
        off_bright, 0,
        "baseline SSGI off must have no annulus spikes"
    );

    frame.post_fx.ssgi.enabled = true;
    let on = r.render(&frame).unwrap();
    let on_repeat = r.render(&frame).unwrap();
    assert_eq!(
        on.metrics().pixel_hash,
        on_repeat.metrics().pixel_hash,
        "SSGI glint suppression must remain bit-exact repeatable"
    );
    let (on_low, on_high, on_bright) = measure_annulus(&on, 0, 8, 48);
    assert_eq!(
        on_bright, 0,
        "SSGI must not repeat isolated red-orange HDR highlight at sample offsets (off={off_low}..{off_high}, on={on_low}..{on_high}, over_160={on_bright})"
    );
    assert!(
        on_high.saturating_sub(on_low) <= 4,
        "annulus around isolated glint must stay smooth without 10-tap echo ring (on={on_low}..{on_high})"
    );

    // Pure-blue extreme HDR glint must be suppressed identically (max-channel ranking, not Rec.709-only).
    frame.instances[1].material = Material::emissive(0.02, 0.05, 1.0, 64.0);
    let on_blue = r.render(&frame).unwrap();
    let (b_low, b_high, b_bright) = measure_annulus(&on_blue, 2, 8, 48);
    assert_eq!(
        b_bright, 0,
        "SSGI must suppress isolated pure-blue HDR highlights symmetrically (blue={b_low}..{b_high})"
    );
    assert!(
        b_high.saturating_sub(b_low) <= 4,
        "pure-blue glint annulus must stay smooth without echo ring (blue={b_low}..{b_high})"
    );

    // Slightly wider isolated glint spanning 2 adjacent tap offsets must also remain suppressed
    // in the annulus outside the wider emissive square itself.
    frame.instances[1].scale = Vec3::new(2.5, 2.5, 1.0);
    frame.instances[1].material = Material::emissive(1.0, 0.26, 0.03, 32.0);
    frame.post_fx.ssgi.enabled = false;
    let off_wide = r.render(&frame).unwrap();
    let (_, _, off_wide_bright) = measure_annulus(&off_wide, 0, 16, 48);
    assert_eq!(
        off_wide_bright, 0,
        "wide baseline annulus must clear the source square"
    );
    frame.post_fx.ssgi.enabled = true;
    let on_wide = r.render(&frame).unwrap();
    let (w_low, w_high, w_bright) = measure_annulus(&on_wide, 0, 16, 48);
    assert_eq!(
        w_bright, 0,
        "SSGI must suppress slightly wider isolated HDR highlights without echo ring (wide={w_low}..{w_high})"
    );
    assert!(
        w_high.saturating_sub(w_low) <= 4,
        "wide glint annulus must stay smooth without echo ring (wide={w_low}..{w_high})"
    );
}

#[test]
fn ssgi_closeup_broad_contour_has_smooth_monotonic_penumbra_across_radii() {
    // Issue #137 minimal repro: broad foreground card in close-up over a dark background card
    // must cast a smooth, monotonic indirect-bounce penumbra across radii without a detached
    // ghost-silhouette cliff or dark-halo dip, while preserving lazy allocation & disabled parity.
    let mut r = test_renderer(640, 360);
    let mut frame = Frame {
        camera: Camera {
            eye: Vec3::Z * 0.55,
            target: Vec3::ZERO,
            up: Vec3::Y,
            fov_y_deg: 40.0,
            near: 0.01,
            far: 100.0,
        },
        sun: DirectionalLight {
            intensity: 0.0,
            ..DirectionalLight::default()
        },
        environment: Environment {
            fog_density: 0.0,
            ambient_intensity: 0.0,
            ..Environment::default()
        },
        post_fx: PostFxConfig {
            hdr_pipeline: true,
            tonemap: TonemapMode::AgX,
            ..PostFxConfig::default()
        },
        ..Frame::default()
    };
    for (id, x, z, half_x, rgb) in [
        (1u64, -0.06f32, 0.0f32, 1.0f32, [0.025, 0.025, 0.025]),
        (2u64, -0.11f32, 0.08f32, 0.11f32, [0.76, 0.31, 0.12]),
    ] {
        frame.instances.push(
            Instance::new(
                id,
                format!("card_{id}"),
                Primitive::cube(half_x, 1.0, 0.001),
                Vec3::new(x, 0.0, z),
                Material {
                    emissive: rgb,
                    ..Material::default()
                },
            )
            .with_cast_shadow(false),
        );
    }

    // Disabled baseline: flat background, zero SSGI target allocation.
    let off = r.render(&frame).unwrap();
    assert!(
        !r.hdr.as_ref().expect("hdr state").has_ssgi_target(),
        "ssgi_view must remain lazily unallocated when SSGI is disabled"
    );
    let off_red: Vec<u8> = (320..352).map(|x| off.pixel(x, 180).unwrap()[0]).collect();
    assert!(
        off_red.iter().all(|&v| v == off_red[0]),
        "SSGI-off background row must stay uniform, got {off_red:?}"
    );
    let off_base = off_red[0];

    for (radius, falloff, max_allowed_step) in [
        (28.0_f32, 1.9_f32, 14_u8),
        (28.0_f32, 0.06_f32, 12_u8),
        (20.0_f32, 1.5_f32, 18_u8),
        (12.0_f32, 1.5_f32, 20_u8),
        (8.0_f32, 1.5_f32, 24_u8),
    ] {
        frame.post_fx.ssgi = SsgiConfig {
            enabled: true,
            radius_px: radius,
            intensity: 0.73,
            depth_falloff: falloff,
        };
        let a = r.render(&frame).unwrap();
        let b = r.render(&frame).unwrap();
        assert_eq!(
            a.metrics().pixel_hash,
            b.metrics().pixel_hash,
            "SSGI close-up render must be bit-exact repeatable (r={radius}, f={falloff})"
        );
        assert!(
            r.hdr.as_ref().expect("hdr state").has_ssgi_target(),
            "ssgi_view must be allocated while SSGI is active"
        );
        let red: Vec<u8> = (320..352).map(|x| a.pixel(x, 180).unwrap()[0]).collect();
        assert!(
            red[0] >= off_base + 50,
            "expected visible warm close-up bounce next to foreground card (r={radius}, f={falloff}): off={off_base} row={red:?}"
        );
        let max_step = red
            .windows(2)
            .map(|w| w[0].abs_diff(w[1]))
            .max()
            .unwrap_or(0);
        assert!(
            max_step <= max_allowed_step,
            "interior background step must stay smooth without ghost silhouette cliff (r={radius}, f={falloff}): max_step={max_step} > {max_allowed_step}, row={red:?}"
        );
        // Verify monotonic falloff with zero oscillatory ringing and zero dark-halo dip below tail.
        let max_rise = red
            .windows(2)
            .map(|w| w[1].saturating_sub(w[0]))
            .max()
            .unwrap_or(0);
        assert!(
            max_rise <= 2,
            "penumbra must decay monotonically without dark-halo inversion or noise (r={radius}, f={falloff}): max_rise={max_rise}, row={red:?}"
        );
        let far_bg = a.pixel(420, 180).unwrap()[0];
        let min_row = *red.iter().min().unwrap();
        assert!(
            min_row + 2 >= far_bg,
            "penumbra must not dip below far background radiance (r={radius}, f={falloff}): min_row={min_row} far_bg={far_bg} row={red:?}"
        );
    }

    // Disabling SSGI again must release the lazy target and match the initial baseline bit-for-bit.
    frame.post_fx.ssgi.enabled = false;
    let off_after = r.render(&frame).unwrap();
    assert!(
        !r.hdr.as_ref().expect("hdr state").has_ssgi_target(),
        "disabling SSGI must release the lazy ssgi_view target"
    );
    assert_eq!(
        off.rgba(),
        off_after.rgba(),
        "disabling SSGI must restore bit-identical output"
    );

    // Non-filtering HDR (`filterable_hdr == false`) + target resize must work identically via textureLoad.
    let (dev, _q, mut nf) = host_device(wgpu::TextureFormat::Rgba8Unorm, 160, 90);
    nf.hdr_caps.filterable_hdr = false;
    frame.post_fx.ssgi = SsgiConfig {
        enabled: true,
        radius_px: 12.0,
        intensity: 0.73,
        depth_falloff: 1.5,
    };
    let nf_img = nf.render(&frame).unwrap();
    assert!(nf.hdr.as_ref().expect("hdr state").has_ssgi_target());
    assert!(nf_img.pixel(80, 45).unwrap()[0] >= off_base + 40);
    let (_tex, view) = make_target(&dev, wgpu::TextureFormat::Rgba8Unorm, 96, 64);
    nf.render_to_view(&frame, &view, 96, 64).unwrap();
    assert_eq!(nf.hdr.as_ref().expect("hdr state").target_size(), (96, 64));
    assert_eq!(
        nf.hdr.as_ref().expect("hdr state").ssgi_target_size(),
        Some((48, 32))
    );
}

#[test]
fn ssgi_halfres_handles_odd_and_tiny_viewports_sky_and_flat_fast_path() {
    // 1. Odd viewport (161x91): verify half-res `div_ceil(2)` allocation (`81x46`),
    // pure-sky early-out, flat-card uniform fast path (zero even/odd staircase), and
    // real two-box discontinuity repeatability without OOB access.
    let mut r = test_renderer(161, 91);
    let mut base = Frame {
        camera: Camera {
            eye: Vec3::Z * 0.55,
            target: Vec3::ZERO,
            up: Vec3::Y,
            fov_y_deg: 40.0,
            near: 0.01,
            far: 100.0,
        },
        sun: DirectionalLight {
            intensity: 0.0,
            ..DirectionalLight::default()
        },
        environment: Environment {
            fog_density: 0.0,
            ambient_intensity: 0.0,
            ..Environment::default()
        },
        post_fx: PostFxConfig {
            hdr_pipeline: true,
            tonemap: TonemapMode::AgX,
            ssgi: SsgiConfig {
                enabled: false,
                radius_px: 20.0,
                intensity: 0.73,
                depth_falloff: 1.9,
            },
            ..PostFxConfig::default()
        },
        ..Frame::default()
    };

    // Pure sky frame: SSGI on must stay bit-identical to SSGI off (`d_center >= 1.0`).
    let sky_off = r.render(&base).unwrap();
    assert_eq!(r.hdr.as_ref().expect("hdr state").ssgi_target_size(), None);
    base.post_fx.ssgi.enabled = true;
    let sky_on = r.render(&base).unwrap();
    assert_eq!(
        r.hdr.as_ref().expect("hdr state").ssgi_target_size(),
        Some((81, 46))
    );
    assert_eq!(
        sky_off.rgba(),
        sky_on.rgba(),
        "pure-sky pixels must early-out identically when SSGI is enabled"
    );

    // Uniform flat card covering the full viewport (exercises exact flat-surface fast path).
    base.instances.push(
        Instance::new(
            1,
            "flat_card",
            Primitive::cube(2.0, 2.0, 0.001),
            Vec3::ZERO,
            Material {
                emissive: [0.20, 0.14, 0.08],
                ..Material::default()
            },
        )
        .with_cast_shadow(false),
    );
    base.post_fx.ssgi.enabled = false;
    let flat_off = r.render(&base).unwrap();
    base.post_fx.ssgi.enabled = true;
    let flat_on = r.render(&base).unwrap();
    let off_c = flat_off.pixel(80, 45).unwrap()[0];
    let on_c = flat_on.pixel(80, 45).unwrap()[0];
    assert!(
        on_c >= off_c + 10,
        "uniform flat card fast path must preserve indirect diffuse bounce (off={off_c}, on={on_c})"
    );
    // Zero even/odd staircase across interior row & column on odd 161x91 viewport.
    let row_vals: Vec<u8> = (40..120)
        .map(|x| flat_on.pixel(x, 45).unwrap()[0])
        .collect();
    let row_span =
        row_vals.iter().copied().max().unwrap() - row_vals.iter().copied().min().unwrap();
    assert!(
        row_span <= 1,
        "flat-card half-res upsample must not introduce horizontal staircase (span={row_span}, row={row_vals:?})"
    );
    let col_vals: Vec<u8> = (20..70).map(|y| flat_on.pixel(80, y).unwrap()[0]).collect();
    let col_span =
        col_vals.iter().copied().max().unwrap() - col_vals.iter().copied().min().unwrap();
    assert!(
        col_span <= 1,
        "flat-card half-res upsample must not introduce vertical staircase (span={col_span}, col={col_vals:?})"
    );

    // Real discontinuity at odd 161x91 remains bit-exact repeatable.
    base.instances.push(
        Instance::new(
            2,
            "fg_card",
            Primitive::cube(0.11, 1.0, 0.001),
            Vec3::new(-0.11, 0.0, 0.08),
            Material {
                emissive: [0.76, 0.31, 0.12],
                ..Material::default()
            },
        )
        .with_cast_shadow(false),
    );
    let disc_a = r.render(&base).unwrap();
    let disc_b = r.render(&base).unwrap();
    assert_eq!(disc_a.metrics().pixel_hash, disc_b.metrics().pixel_hash);

    // 2. Tiny viewports (3x3 and 1x1) clamp cleanly without panics or OOB textureLoad.
    for (w, h, expected_half) in [(3u32, 3u32, (2u32, 2u32)), (1u32, 1u32, (1u32, 1u32))] {
        let mut tiny = test_renderer(w, h);
        let img = tiny.render(&base).unwrap();
        assert_eq!((img.width(), img.height()), (w, h));
        assert_eq!(
            tiny.hdr.as_ref().expect("hdr state").ssgi_target_size(),
            Some(expected_half)
        );
    }
}

#[test]
fn ssgi_halfres_one_pixel_bar_is_phase_stable_across_depths_and_orientations() {
    // Issue #160 regression: a fully covered 1 px foreground bar shifted across 4 adjacent
    // even/odd pixel phases must stay phase-stable (no 177-level flash when odd columns/rows
    // have zero depth-compatible half-res representatives) at both z=0.08/0.12 (rel_dz > 0.15)
    // and z=0.03 (rel_dz < 0.15), for both vertical (column) and transposed horizontal (row) bars.
    let (w, h) = (320u32, 180u32);
    let mut r = test_renderer(w, h);
    let half_tan = dmath::tan(20.0_f32.to_radians());

    let median_u8 = |vals: &mut [u8]| -> u8 {
        vals.sort_unstable();
        vals[vals.len() / 2]
    };

    for (transposed, z_bar) in [
        (false, 0.08_f32),
        (false, 0.12),
        (false, 0.21),
        (false, 0.03),
        (true, 0.08),
        (true, 0.03),
    ] {
        let pitch = (0.55 - 0.001 - z_bar) * half_tan / (h as f32 * 0.5);
        let mut off_medians = [0u8; 4];
        let mut on_medians = [0u8; 4];

        for phase in 0..4usize {
            let center_offset = (phase as f32 + 0.5) * pitch;
            let (bar_prim, bar_pos, back_pos) = if !transposed {
                (
                    Primitive::cube(pitch * 0.5, 1.0, 0.001),
                    Vec3::new(center_offset, 0.0, z_bar),
                    Vec3::new(-0.06, 0.0, 0.0),
                )
            } else {
                // Transposed horizontal 1 px bar moving downward (+row = -Y in world space).
                (
                    Primitive::cube(1.0, pitch * 0.5, 0.001),
                    Vec3::new(0.0, -center_offset, z_bar),
                    Vec3::new(0.0, 0.06, 0.0),
                )
            };

            let mut frame = Frame {
                camera: Camera {
                    eye: Vec3::Z * 0.55,
                    target: Vec3::ZERO,
                    up: Vec3::Y,
                    fov_y_deg: 40.0,
                    near: 0.01,
                    far: 100.0,
                },
                sun: DirectionalLight {
                    intensity: 0.0,
                    ..DirectionalLight::default()
                },
                environment: Environment {
                    fog_density: 0.0,
                    ambient_intensity: 0.0,
                    ..Environment::default()
                },
                post_fx: PostFxConfig {
                    hdr_pipeline: true,
                    tonemap: TonemapMode::AgX,
                    ssgi: SsgiConfig {
                        enabled: false,
                        radius_px: 28.0,
                        intensity: 0.73,
                        depth_falloff: 1.9,
                    },
                    ..PostFxConfig::default()
                },
                instances: vec![
                    Instance::new(
                        1,
                        "back",
                        Primitive::cube(1.0, 1.0, 0.001),
                        back_pos,
                        Material {
                            emissive: [1.0, 1.0, 1.0],
                            ..Material::default()
                        },
                    )
                    .with_cast_shadow(false),
                    Instance::new(
                        2,
                        "bar",
                        bar_prim,
                        bar_pos,
                        Material {
                            emissive: [0.004, 0.004, 0.004],
                            ..Material::default()
                        },
                    )
                    .with_cast_shadow(false),
                ],
                ..Frame::default()
            };

            let img_off = r.render(&frame).unwrap();
            frame.post_fx.ssgi.enabled = true;
            let img_on = r.render(&frame).unwrap();

            if !transposed {
                let target_x = w / 2 + phase as u32;
                let probe_y = h / 2;
                let dark_cols: Vec<u32> = ((w / 2 - 12)..(w / 2 + 16))
                    .filter(|&x| img_off.pixel(x, probe_y).unwrap()[0] < 32)
                    .collect();
                assert_eq!(
                    dark_cols,
                    vec![target_x],
                    "z={z_bar} phase={phase} off render must have exact 1 px dark bar at x={target_x}, got {dark_cols:?}"
                );
                let mut off_col: Vec<u8> = (45..135)
                    .map(|y| img_off.pixel(target_x, y).unwrap()[0])
                    .collect();
                let mut on_col: Vec<u8> = (45..135)
                    .map(|y| img_on.pixel(target_x, y).unwrap()[0])
                    .collect();
                off_medians[phase] = median_u8(&mut off_col);
                on_medians[phase] = median_u8(&mut on_col);
            } else {
                let target_y = h / 2 + phase as u32;
                let probe_x = w / 2;
                let dark_rows: Vec<u32> = ((h / 2 - 12)..(h / 2 + 16))
                    .filter(|&y| img_off.pixel(probe_x, y).unwrap()[0] < 32)
                    .collect();
                assert_eq!(
                    dark_rows,
                    vec![target_y],
                    "transposed z={z_bar} phase={phase} off render must have exact 1 px dark bar at y={target_y}, got {dark_rows:?}"
                );
                let mut off_row: Vec<u8> = (80..240)
                    .map(|x| img_off.pixel(x, target_y).unwrap()[0])
                    .collect();
                let mut on_row: Vec<u8> = (80..240)
                    .map(|x| img_on.pixel(x, target_y).unwrap()[0])
                    .collect();
                off_medians[phase] = median_u8(&mut off_row);
                on_medians[phase] = median_u8(&mut on_row);
            }
        }

        let min_on = *on_medians.iter().min().unwrap();
        let max_on = *on_medians.iter().max().unwrap();
        assert!(
            off_medians.iter().all(|&v| v <= 10),
            "transposed={transposed} z={z_bar}: expected dark off bar, got {off_medians:?}"
        );
        assert!(
            min_on >= 150 && max_on - min_on <= 4,
            "transposed={transposed} z={z_bar}: 1 px bar flashed across phases: on={on_medians:?} (off={off_medians:?})"
        );
    }
}

#[test]
#[ignore = "requires a hardware GPU"]
fn ssgi_gather_hardware_timing_probe() {
    // Issue #148 hardware benchmark probe: runs alternating off/on/on/off blocks with
    // `render_to_view_paced` (two frames in flight) across empty/sky, flat-card, and the
    // two-box discontinuity fixture at 1280x720 and 1920x1080, printing paired medians.
    fn make_scene(kind: &str, ssgi_enabled: bool) -> Frame {
        let mut f = Frame {
            camera: Camera {
                eye: Vec3::Z * 0.55,
                target: Vec3::ZERO,
                up: Vec3::Y,
                fov_y_deg: 40.0,
                near: 0.01,
                far: 100.0,
            },
            sun: DirectionalLight {
                intensity: 0.0,
                ..DirectionalLight::default()
            },
            environment: Environment {
                fog_density: 0.0,
                ambient_intensity: 0.0,
                ..Environment::default()
            },
            post_fx: PostFxConfig {
                hdr_pipeline: true,
                tonemap: TonemapMode::AgX,
                ssgi: SsgiConfig {
                    enabled: ssgi_enabled,
                    radius_px: 28.0,
                    intensity: 0.73,
                    depth_falloff: 1.9,
                },
                ..PostFxConfig::default()
            },
            ..Frame::default()
        };
        match kind {
            "empty_sky" => {}
            "flat_card" => {
                f.instances.push(
                    Instance::new(
                        1,
                        "card",
                        Primitive::cube(1.0, 1.0, 0.001),
                        Vec3::new(-0.06, 0.0, 0.0),
                        Material {
                            emissive: [0.025; 3],
                            ..Material::default()
                        },
                    )
                    .with_cast_shadow(false),
                );
            }
            _ => {
                for (id, w, x, z, emissive) in [
                    (1u64, 1.0_f32, -0.06_f32, 0.0_f32, [0.025; 3]),
                    (2u64, 0.11_f32, -0.11_f32, 0.08_f32, [0.76, 0.31, 0.12]),
                ] {
                    f.instances.push(
                        Instance::new(
                            id,
                            "card",
                            Primitive::cube(w, 1.0, 0.001),
                            Vec3::new(x, 0.0, z),
                            Material {
                                emissive,
                                ..Material::default()
                            },
                        )
                        .with_cast_shadow(false),
                    );
                }
            }
        }
        f
    }

    fn median_f64(vals: &mut [f64]) -> f64 {
        if vals.is_empty() {
            return f64::NAN;
        }
        vals.sort_by(f64::total_cmp);
        vals[vals.len() / 2]
    }

    for (w, h, timed_frames) in [(1280u32, 720u32, 72usize), (1920u32, 1080u32, 48usize)] {
        let mut r = Renderer::new_with_gpu_timestamps(RenderConfig {
            width: w,
            height: h,
            shadow_size: 2048,
            backend: BackendPref::Hardware,
        })
        .expect("hardware GPU renderer with timestamps");
        r.set_timing_enabled(true);
        let (_tex, view) = make_target(&r.device, r.target_format, w, h);

        for kind in ["empty_sky", "flat_card", "two_box_discontinuity"] {
            let mut off_busy = Vec::new();
            let mut on_busy = Vec::new();
            let mut gather_ms = Vec::new();
            for enabled in [false, true, true, false] {
                let frame = make_scene(kind, enabled);
                for _ in 0..12 {
                    r.render_to_view_paced(&frame, &view, w, h).unwrap();
                }
                let mut wanted = std::collections::BTreeSet::new();
                for _ in 0..timed_frames {
                    r.render_to_view_paced(&frame, &view, w, h).unwrap();
                    if let Some(rep) = r.last_frame_timing() {
                        wanted.insert(rep.frame_seq);
                    }
                    for g in r.poll_gpu_timings() {
                        if let Some(seq) = g.frame_seq
                            && wanted.remove(&seq)
                            && let Some(busy) = g.total_gpu_busy_ms
                        {
                            if enabled {
                                on_busy.push(busy);
                                if let Some(p) =
                                    g.passes.iter().find(|p| p.pass_name == "ssgi_gather")
                                {
                                    gather_ms.push(p.duration_ms);
                                }
                            } else {
                                off_busy.push(busy);
                            }
                        }
                    }
                }
                let _ = r.device.poll(wgpu::PollType::wait_indefinitely());
                for g in r.poll_gpu_timings() {
                    if let Some(seq) = g.frame_seq
                        && wanted.remove(&seq)
                        && let Some(busy) = g.total_gpu_busy_ms
                    {
                        if enabled {
                            on_busy.push(busy);
                            if let Some(p) = g.passes.iter().find(|p| p.pass_name == "ssgi_gather")
                            {
                                gather_ms.push(p.duration_ms);
                            }
                        } else {
                            off_busy.push(busy);
                        }
                    }
                }
            }
            eprintln!(
                "ssgi_probe adapter={:?} {w}x{h} {kind}: off_busy={:.3}ms on_busy={:.3}ms gather={:.3}ms (n_off={}, n_on={})",
                r.adapter_summary().name,
                median_f64(&mut off_busy),
                median_f64(&mut on_busy),
                median_f64(&mut gather_ms),
                off_busy.len(),
                on_busy.len()
            );
        }
    }
}

#[test]
fn spatial_aa_transitions_continuously_across_directional_ties_and_preserves_clear_edges() {
    // Issue #238 regression: a 1/4096 emissive step crossing the horizontal/vertical
    // curvature tie previously flipped the center pixel by 48 sRGB levels (158 -> 110).
    let (w, h) = (65u32, 65u32);
    let mut r = test_renderer(w, h);

    let make_five_tile_frame = |tiles: [(f32, f32, f32); 5], aa_enabled: bool| -> Frame {
        let mut f = Frame::default();
        f.camera.eye = Vec3::new(0.0, 0.0, 32.5);
        f.camera.target = Vec3::ZERO;
        f.camera.fov_y_deg = 90.0;
        f.sun.casts_shadow = false;
        f.sun.intensity = 0.0;
        f.environment.ambient_intensity = 0.0;
        f.environment.fog_density = 0.0;
        f.post_fx.hdr_pipeline = true;
        f.post_fx.tonemap = TonemapMode::Reinhard;
        f.post_fx.spatial_aa = SpatialAaConfig {
            enabled: aa_enabled,
            ..SpatialAaConfig::default()
        };
        for (i, (x, y, v)) in tiles.into_iter().enumerate() {
            f.instances.push(Instance::new(
                i as u64 + 1,
                format!("tile_{i}"),
                Primitive::cube(0.94, 0.94, 0.1),
                Vec3::new(x, y, 0.0),
                Material::emissive(1.0, 1.0, 1.0, v),
            ));
        }
        f
    };

    let center_rgb = |img: &RenderedImage| -> [u8; 3] {
        let i = (32 * w as usize + 32) * 4;
        [img.rgba()[i], img.rgba()[i + 1], img.rgba()[i + 2]]
    };

    // 1. Exact Issue #238 repro at n = 1365 vs 1366 (AA off vs AA on).
    let lr_bright = [
        (0.0, 0.0, 0.0),
        (-1.0, 0.0, 1.0),
        (1.0, 0.0, 1.0),
        (0.0, -1.0, 0.0),
        (0.0, 1.0, 0.0),
    ];
    let mut f_off = make_five_tile_frame(lr_bright, false);
    f_off.instances[0].material.emissive = [1365.0 / 4096.0; 3];
    let off_1365 = center_rgb(&r.render(&f_off).unwrap());
    f_off.instances[0].material.emissive = [1366.0 / 4096.0; 3];
    let off_1366 = center_rgb(&r.render(&f_off).unwrap());
    assert_eq!(off_1365, [137, 137, 137]);
    assert_eq!(off_1366, [137, 137, 137]);

    let mut f_lr = make_five_tile_frame(lr_bright, true);
    f_lr.instances[0].material.emissive = [1365.0 / 4096.0; 3];
    let on_1365 = center_rgb(&r.render(&f_lr).unwrap());
    f_lr.instances[0].material.emissive = [1366.0 / 4096.0; 3];
    let on_1366 = center_rgb(&r.render(&f_lr).unwrap());
    assert_eq!(on_1365[0], on_1365[1]);
    assert_eq!(on_1365[1], on_1365[2]);
    assert_eq!(on_1366[0], on_1366[1]);
    assert_eq!(on_1366[1], on_1366[2]);
    assert!(
        on_1365[0].abs_diff(on_1366[0]) <= 1,
        "Issue #238 adjacent f16 step must not jump: n=1365 -> {on_1365:?}, n=1366 -> {on_1366:?}"
    );

    // 2. Full n = 1344..=1386 unit-step sweep: horizontal bright pair, swapped vertical bright
    //    pair (asserting exact tie-break symmetry), and 3-bright-1-dark asymmetric case.
    let ud_bright = [
        (0.0, 0.0, 0.0),
        (-1.0, 0.0, 0.0),
        (1.0, 0.0, 0.0),
        (0.0, -1.0, 1.0),
        (0.0, 1.0, 1.0),
    ];
    let three_bright = [
        (0.0, 0.0, 0.0),
        (-1.0, 0.0, 1.0),
        (1.0, 0.0, 1.0),
        (0.0, -1.0, 1.0),
        (0.0, 1.0, 0.0),
    ];
    let mut f_ud = make_five_tile_frame(ud_bright, true);
    let mut f_three = make_five_tile_frame(three_bright, true);
    let mut prev_lr: Option<u8> = None;
    let mut prev_ud: Option<u8> = None;
    let mut prev_three: Option<u8> = None;
    for n in 1344..=1386u32 {
        let e = n as f32 / 4096.0;
        f_lr.instances[0].material.emissive = [e; 3];
        f_ud.instances[0].material.emissive = [e; 3];
        f_three.instances[0].material.emissive = [e; 3];
        let c_lr = center_rgb(&r.render(&f_lr).unwrap())[0];
        let c_ud = center_rgb(&r.render(&f_ud).unwrap())[0];
        let c_three = center_rgb(&r.render(&f_three).unwrap())[0];
        assert_eq!(
            c_lr, c_ud,
            "horizontal and vertical tie configurations must be symmetric at n={n}: lr={c_lr} ud={c_ud}"
        );
        if let Some(p) = prev_lr {
            assert!(
                c_lr.abs_diff(p) <= 1,
                "lr sweep jumped by {} at n={n} ({p} -> {c_lr})",
                c_lr.abs_diff(p)
            );
        }
        if let Some(p) = prev_ud {
            assert!(
                c_ud.abs_diff(p) <= 1,
                "ud sweep jumped by {} at n={n} ({p} -> {c_ud})",
                c_ud.abs_diff(p)
            );
        }
        if let Some(p) = prev_three {
            assert!(
                c_three.abs_diff(p) <= 1,
                "3-bright sweep jumped by {} at n={n} ({p} -> {c_three})",
                c_three.abs_diff(p)
            );
        }
        prev_lr = Some(c_lr);
        prev_ud = Some(c_ud);
        prev_three = Some(c_three);
    }

    // 3. Bright HDR tie sweep (neighbors = 64.0 -> Reinhard = 64/65, midpoint = 32/65 -> emissive = 32/33).
    let hdr_tie = [
        (0.0, 0.0, 0.0),
        (-1.0, 0.0, 64.0),
        (1.0, 0.0, 64.0),
        (0.0, -1.0, 0.0),
        (0.0, 1.0, 0.0),
    ];
    let mut f_hdr = make_five_tile_frame(hdr_tie, true);
    let mut prev_hdr: Option<u8> = None;
    for k in 1978..=1994u32 {
        let e = k as f32 / 2048.0;
        f_hdr.instances[0].material.emissive = [e; 3];
        let c = center_rgb(&r.render(&f_hdr).unwrap())[0];
        if let Some(p) = prev_hdr {
            assert!(
                c.abs_diff(p) <= 1,
                "HDR tie sweep jumped by {} at k={k} ({p} -> {c})",
                c.abs_diff(p)
            );
        }
        prev_hdr = Some(c);
    }

    // 4. Clear directional edge preservation: pure horizontal edge (L=R=C=0, U=0, D=1)
    //    must blend purely with avg_ud (0.25 -> Reinhard/sRGB), and pure vertical edge
    //    (U=D=C=0, L=0, R=1) must blend purely with avg_lr and match it identically.
    let pure_h = [
        (0.0, 0.0, 0.0),
        (-1.0, 0.0, 0.0),
        (1.0, 0.0, 0.0),
        (0.0, -1.0, 0.0),
        (0.0, 1.0, 1.0),
    ];
    let pure_v = [
        (0.0, 0.0, 0.0),
        (-1.0, 0.0, 0.0),
        (1.0, 0.0, 1.0),
        (0.0, -1.0, 0.0),
        (0.0, 1.0, 0.0),
    ];
    let ch_off = center_rgb(&r.render(&make_five_tile_frame(pure_h, false)).unwrap())[0];
    let ch_on = center_rgb(&r.render(&make_five_tile_frame(pure_h, true)).unwrap())[0];
    let cv_on = center_rgb(&r.render(&make_five_tile_frame(pure_v, true)).unwrap())[0];
    assert_eq!(ch_off, 0, "pure edge center with AA off must be black");
    // Expected: avg = 0.25, blend = 0.375 -> linear = 0.09375 -> sRGB ~ 86.
    assert!(
        (83..=89).contains(&ch_on),
        "pure horizontal edge must retain full directional AA smoothing (got {ch_on})"
    );
    assert_eq!(
        ch_on, cv_on,
        "pure horizontal and vertical edges must produce identical smoothing: h={ch_on} v={cv_on}"
    );

    // 5. P1-1 regression: near-zero-curvature equal-sum chromatic cross (L=0, R=white 64.0,
    //    U=D=isoluminant green with lu+ld ≈ ll+lr ≈ 1.0) stepping center across luma 0.5 in
    //    1/2048 steps must remain continuous across all RGB channels (previously jumped +28 levels).
    let mut f_chroma = make_five_tile_frame(lr_bright, true);
    f_chroma.instances[1].material.emissive = [0.0, 0.0, 0.0]; // left: black (ll = 0)
    f_chroma.instances[2].material.emissive = [64.0, 64.0, 64.0]; // right: white (lr ≈ 0.9846)
    // Green whose Reinhard output is ~0.6992 -> luma ≈ 0.7152 * 0.6992 ≈ 0.500 (lu+ld ≈ 1.0).
    let green_e = 0.699_218_75_f32 / (1.0 - 0.699_218_75_f32);
    f_chroma.instances[3].material.emissive = [0.0, green_e, 0.0]; // down
    f_chroma.instances[4].material.emissive = [0.0, green_e, 0.0]; // up
    let mut prev_chroma: Option<[u8; 3]> = None;
    for k in 2010..=2060u32 {
        // Sweep center gray emissive across Reinhard = 0.4923..0.5015 (e = 0.97..1.006).
        let e = k as f32 / 2048.0;
        f_chroma.instances[0].material.emissive = [e; 3];
        let rgb = center_rgb(&r.render(&f_chroma).unwrap());
        if let Some(p) = prev_chroma {
            for ch in 0..3 {
                assert!(
                    rgb[ch].abs_diff(p[ch]) <= 1,
                    "chromatic cross jumped by {} on channel {ch} at k={k} ({p:?} -> {rgb:?})",
                    rgb[ch].abs_diff(p[ch])
                );
            }
        }
        prev_chroma = Some(rgb);
    }

    // 6. P2-1 regression: non-trivial 2:1 asymmetric edge (dir_diff = -1/3 < -0.25) retains
    //    100% pure directional smoothing (no horizontal bleed from L/R).
    //    Choose Reinhard lumas: lc = 0.0, ll = 0.0, lr = 0.25 (e = 1/3) -> vert_edge = 0.25;
    //    lu = 0.0, ld = 0.5 (e = 1.0) -> horiz_edge = 0.50; ratio = 2:1, dir_diff = -1/3 <= -0.25.
    let asym_2_to_1 = [
        (0.0, 0.0, 0.0),
        (-1.0, 0.0, 0.0),
        (1.0, 0.0, 1.0 / 3.0),
        (0.0, -1.0, 0.0),
        (0.0, 1.0, 1.0),
    ];
    let c_asym = center_rgb(&r.render(&make_five_tile_frame(asym_2_to_1, true)).unwrap())[0];
    assert_eq!(
        c_asym, ch_on,
        "2:1 asymmetric edge must saturate to pure directional avg_ud (got {c_asym}, pure_h={ch_on})"
    );
}

#[test]
fn ssgi_near_uniform_fast_path_respects_rgb_spread_and_bounds_discontinuity() {
    // Issue #241 regression: `eval_ssgi_at`'s fast path must gate on per-channel RGB spread
    // rather than scalar peak magnitude alone, eliminating the ~0.25 mixed-hue step across
    // adjacent binary16 inputs while preserving the uniform-surface fast path and bounding
    // any fast-path boundary delta by `<= 0.2 * min(w_sum, 1.0) * rgb_spread`.
    const CEIL: f32 = 4.0;
    const TRIM_ALPHA: f32 = 0.20;

    fn compress(raw: [f32; 3]) -> [f32; 3] {
        let peak = dmath::max(raw[0], dmath::max(raw[1], raw[2]));
        let denom = 1.0 + peak / CEIL;
        [raw[0] / denom, raw[1] / denom, raw[2] / denom]
    }

    fn eval_reduction(taps: &[([f32; 3], f32)]) -> (bool, [f32; 3], [f32; 3]) {
        let mut flat = [0.0f32; 3];
        let mut lo_mag = CEIL;
        let mut lo_rgb = [CEIL; 3];
        let mut hi_rgb = [0.0f32; 3];
        let mut w_sum = 0.0f32;
        let mut comp = Vec::with_capacity(taps.len());
        for &(raw, w) in taps {
            let c = compress(raw);
            let mg = dmath::max(c[0], dmath::max(c[1], c[2]));
            for ch in 0..3 {
                flat[ch] += c[ch] * w;
            }
            if w > 0.0 {
                lo_mag = dmath::min(lo_mag, mg);
                for ch in 0..3 {
                    lo_rgb[ch] = dmath::min(lo_rgb[ch], c[ch]);
                    hi_rgb[ch] = dmath::max(hi_rgb[ch], c[ch]);
                }
            }
            w_sum += w;
            comp.push((c, mg, w));
        }
        let mut hi = dmath::max(hi_rgb[0], dmath::max(hi_rgb[1], hi_rgb[2]));
        let rgb_spread = dmath::max(
            hi_rgb[0] - lo_rgb[0],
            dmath::max(hi_rgb[1] - lo_rgb[1], hi_rgb[2] - lo_rgb[2]),
        );
        let fast_hit = rgb_spread <= dmath::max(hi * 0.02, 1e-4);
        let fast_out = [
            flat[0] / dmath::max(w_sum, 1.0),
            flat[1] / dmath::max(w_sum, 1.0),
            flat[2] / dmath::max(w_sum, 1.0),
        ];

        // Full 8-step trimmed path matching `post_fx.wgsl::eval_ssgi_at`.
        let trim_budget = TRIM_ALPHA * w_sum;
        let mut lo = lo_mag;
        for _ in 0..8 {
            let mid = 0.5 * (lo + hi);
            let above_w: f32 = comp
                .iter()
                .filter(|&&(_, mg, _)| mg > mid)
                .map(|&(_, _, w)| w)
                .sum();
            if above_w > trim_budget {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let tau = 0.5 * (lo + hi);
        let band = dmath::max((hi - lo) * 2.0, 1e-6);
        let v_hi = tau + band;
        let v_lo = tau - band;
        let drop_w: f32 = comp
            .iter()
            .filter(|&&(_, mg, _)| mg > v_hi)
            .map(|&(_, _, w)| w)
            .sum();
        let tie_w: f32 = comp
            .iter()
            .filter(|&&(_, mg, _)| mg <= v_hi && mg >= v_lo)
            .map(|&(_, _, w)| w)
            .sum();
        let keep_scale =
            1.0 - dmath::clamp((trim_budget - drop_w) / dmath::max(tie_w, 1e-6), 0.0, 1.0);
        let mut bounce = [0.0f32; 3];
        let mut keep_w = 0.0f32;
        for &(c, mg, w) in &comp {
            let kw = if mg >= v_lo {
                if mg > v_hi { 0.0 } else { w * keep_scale }
            } else {
                w
            };
            keep_w += kw;
            for ch in 0..3 {
                bounce[ch] += c[ch] * kw;
            }
        }
        let denom = if w_sum < 1.0 {
            dmath::max(keep_w, 1.0 - TRIM_ALPHA)
        } else {
            keep_w
        };
        let d = dmath::max(denom, 1e-4);
        let trim_out = [bounce[0] / d, bounce[1] / d, bounce[2] / d];
        (
            fast_hit,
            if fast_hit { fast_out } else { trim_out },
            trim_out,
        )
    }

    // 1. Exact Issue #241 mixed-hue binary16 threshold pair: neither takes the fast path,
    //    and output stays continuous across the adjacent f16 step.
    let g_lo = 3934.0_f32 / 1024.0; // exact binary16 3.841796875
    let g_hi = 3936.0_f32 / 1024.0; // exact next binary16 3.84375
    let (hit_lo, out_lo, _) = eval_reduction(&[([4.0, 0.0, 0.0], 0.5), ([0.0, g_lo, 0.0], 0.5)]);
    let (hit_hi, out_hi, _) = eval_reduction(&[([4.0, 0.0, 0.0], 0.5), ([0.0, g_hi, 0.0], 0.5)]);
    assert!(
        !hit_lo && !hit_hi,
        "mixed-hue taps must bypass the uniform fast path (hit_lo={hit_lo}, hit_hi={hit_hi})"
    );
    assert!((out_lo[0] - 0.75).abs() < 1e-4 && (out_lo[1] - 1.224_782).abs() < 1e-3);
    assert!((out_hi[0] - 0.75).abs() < 1e-4 && (out_hi[1] - 1.225_1).abs() < 1e-3);
    let mixed_step = (0..3)
        .map(|ch| (out_hi[ch] - out_lo[ch]).abs())
        .fold(0.0f32, dmath::max);
    assert!(
        mixed_step < 0.001,
        "adjacent binary16 mixed-hue pair must not jump (delta={mixed_step}, lo={out_lo:?}, hi={out_hi:?})"
    );

    // 2. Equal-color control: still takes the uniform fast path and obeys `<= 0.004 * hi`.
    let (hit_eq, out_eq, trim_eq) =
        eval_reduction(&[([4.0, 0.0, 0.0], 0.5), ([g_hi, 0.0, 0.0], 0.5)]);
    assert!(hit_eq, "same-hue within 2% spread must keep the fast path");
    for ch in 0..3 {
        assert!(
            (out_eq[ch] - trim_eq[ch]).abs() <= 0.004 * 2.0 + 1e-4,
            "equal-color fast-path delta exceeded proven 0.4% bound on ch={ch}: fast={out_eq:?} trim={trim_eq:?}"
        );
    }

    // 3. Partial-weight (`W = 0.5 < 1.0`) control right inside the 2% threshold:
    //    `|fast - trim| <= 0.2 * min(W, 1.0) * rgb_spread`.
    let (hit_pw, out_pw, trim_pw) =
        eval_reduction(&[([4.0, 0.0, 0.0], 0.1), ([g_hi, 0.0, 0.0], 0.4)]);
    assert!(hit_pw, "partial-weight same-hue pair must keep fast path");
    let expected_spread = compress([4.0, 0.0, 0.0])[0] - compress([g_hi, 0.0, 0.0])[0];
    let pw_bound = 0.2 * 0.5 * expected_spread + 1e-5;
    for ch in 0..3 {
        assert!(
            (out_pw[ch] - trim_pw[ch]).abs() <= pw_bound,
            "W<1 fast-path delta exceeded bound {pw_bound}: fast={out_pw:?} trim={trim_pw:?}"
        );
    }

    // 4. Live GPU regression through the half-res SSGI gather (shared `eval_ssgi_at`
    //    also used by the inline orphan fallback): two coplanar halves meeting at x = 0
    //    with emissive (4, 0, 0) vs (0, g, 0) at adjacent binary16 inputs g_lo = 3.841796875
    //    and g_hi = 3.84375. Under the old scalar-only shortcut, pixels straddling the seam
    //    jumped sharply as green crossed the 2% scalar-peak threshold.
    let (w, h) = (96u32, 64u32);
    let mut r = test_renderer(w, h);
    let render_split = |r: &mut Renderer, left: [f32; 3], right: [f32; 3], ssgi: bool| {
        let frame = Frame {
            camera: Camera {
                eye: Vec3::Z * 0.55,
                target: Vec3::ZERO,
                up: Vec3::Y,
                fov_y_deg: 40.0,
                near: 0.01,
                far: 100.0,
            },
            sun: DirectionalLight {
                intensity: 0.0,
                ..DirectionalLight::default()
            },
            environment: Environment {
                fog_density: 0.0,
                ambient_intensity: 0.0,
                ..Environment::default()
            },
            post_fx: PostFxConfig {
                hdr_pipeline: true,
                tonemap: TonemapMode::Reinhard,
                ssgi: SsgiConfig {
                    enabled: ssgi,
                    radius_px: 14.0,
                    intensity: 1.0,
                    depth_falloff: 2.0,
                },
                ..PostFxConfig::default()
            },
            instances: vec![
                Instance::new(
                    1,
                    "left_half",
                    Primitive::cube(0.5, 1.0, 0.001),
                    Vec3::new(-0.5, 0.0, 0.0),
                    Material {
                        albedo: [0.0, 0.0, 0.0, 1.0],
                        emissive: left,
                        ..Material::default()
                    },
                )
                .with_cast_shadow(false),
                Instance::new(
                    2,
                    "right_half",
                    Primitive::cube(0.5, 1.0, 0.001),
                    Vec3::new(0.5, 0.0, 0.0),
                    Material {
                        albedo: [0.0, 0.0, 0.0, 1.0],
                        emissive: right,
                        ..Material::default()
                    },
                )
                .with_cast_shadow(false),
            ],
            ..Frame::default()
        };
        r.render(&frame).unwrap()
    };

    let mixed_off = render_split(&mut r, [4.0, 0.0, 0.0], [0.0, g_lo, 0.0], false);
    let mixed_lo = render_split(&mut r, [4.0, 0.0, 0.0], [0.0, g_lo, 0.0], true);
    let mixed_hi = render_split(&mut r, [4.0, 0.0, 0.0], [0.0, g_hi, 0.0], true);

    // Non-vacuous check: SSGI actually bleeds red/green across the vertical seam at x = w/2.
    let mut seam_bleed = 0u8;
    let mut max_mixed_delta = 0u8;
    for y in 12..(h - 12) {
        for x in (w / 2 - 12)..(w / 2 + 12) {
            let p_off = mixed_off.pixel(x, y).unwrap();
            let p_lo = mixed_lo.pixel(x, y).unwrap();
            let p_hi = mixed_hi.pixel(x, y).unwrap();
            for ch in 0..3 {
                seam_bleed = seam_bleed.max(p_lo[ch].abs_diff(p_off[ch]));
                max_mixed_delta = max_mixed_delta.max(p_hi[ch].abs_diff(p_lo[ch]));
            }
        }
    }
    assert!(
        seam_bleed >= 20,
        "test must produce visible mixed-hue SSGI bounce across the seam (seam_bleed={seam_bleed})"
    );
    assert!(
        max_mixed_delta <= 1,
        "adjacent binary16 mixed-hue SSGI seam jumped by {max_mixed_delta} sRGB levels (expected <= 1)"
    );

    // Equal-color GPU control: also stays smooth across the same binary16 threshold.
    let eq_lo = render_split(&mut r, [4.0, 0.0, 0.0], [g_lo, 0.0, 0.0], true);
    let eq_hi = render_split(&mut r, [4.0, 0.0, 0.0], [g_hi, 0.0, 0.0], true);
    let mut max_eq_delta = 0u8;
    for y in 12..(h - 12) {
        for x in (w / 2 - 12)..(w / 2 + 12) {
            let p_lo = eq_lo.pixel(x, y).unwrap();
            let p_hi = eq_hi.pixel(x, y).unwrap();
            for ch in 0..3 {
                max_eq_delta = max_eq_delta.max(p_hi[ch].abs_diff(p_lo[ch]));
            }
        }
    }
    assert!(
        max_eq_delta <= 2,
        "equal-color SSGI seam jumped by {max_eq_delta} sRGB levels (expected <= 2)"
    );
}
