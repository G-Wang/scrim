use super::*;
use crate::ir::{
    Camera, DirectionalLight, Environment, Frame, Instance, Material, PostFxConfig, Primitive,
    SkinInfluenceData, SkinPaletteData, TextureData,
};
use crate::mesh::{SkinInfluence, build_cube};
use crate::multiview::{
    InstanceSelection, MultiviewCapture, MultiviewConfig, ViewCamera, ViewSpec,
};
use scrim_core::glam::{Mat4, Vec3};

fn transparent_test_renderer(width: u32, height: u32) -> Renderer {
    let backend = if cfg!(target_os = "macos") {
        BackendPref::Auto
    } else {
        BackendPref::Software
    };
    Renderer::new(RenderConfig {
        width,
        height,
        shadow_size: 256,
        backend,
    })
    .expect("headless renderer init")
}

fn transparent_base_frame() -> Frame {
    Frame {
        camera: Camera {
            eye: Vec3::new(0.0, 0.0, 6.0),
            target: Vec3::ZERO,
            up: Vec3::Y,
            fov_y_deg: 45.0,
            near: 0.1,
            far: 50.0,
        },
        environment: Environment {
            sky_top: [0.3, 0.5, 0.9],
            sky_horizon: [0.6, 0.75, 0.95],
            ground_color: [0.2, 0.25, 0.3],
            ambient_intensity: 0.4,
            fog_color: [0.0, 0.0, 0.0],
            fog_density: 0.0,
            transparent_background: true,
        },
        sun: DirectionalLight {
            direction: Vec3::new(-0.3, -0.5, -0.8).normalize(),
            color: [1.0, 1.0, 1.0],
            intensity: 2.2,
            casts_shadow: false,
            shadow_bounds: None,
            shadow_bias: None,
            shadow_cascade: None,
            light_filter: None,
        },
        ..Frame::default()
    }
}

fn readback_host_target(
    renderer: &Renderer,
    tex: &wgpu::Texture,
    width: u32,
    height: u32,
) -> Vec<u8> {
    let unpadded = width * 4;
    let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    let padded = unpadded.div_ceil(align) * align;
    let buf = renderer.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("transparent-bg-test-readback"),
        size: u64::from(padded) * u64::from(height),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut enc = renderer
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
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
    renderer.queue.submit([enc.finish()]);
    let slice = buf.slice(..);
    let (tx, rx) = mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |r| {
        let _ = tx.send(r);
    });
    renderer
        .device
        .poll(wgpu::PollType::wait_indefinitely())
        .expect("poll");
    rx.recv().expect("recv").expect("map");
    let mapped = slice.get_mapped_range().expect("mapped range");
    let mut out = Vec::with_capacity((unpadded * height) as usize);
    for row in 0..height as usize {
        let off = row * (padded as usize);
        out.extend_from_slice(&mapped[off..off + (unpadded as usize)]);
    }
    drop(mapped);
    buf.unmap();
    out
}

fn make_target_renderer(format: wgpu::TextureFormat, width: u32, height: u32) -> Renderer {
    let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
    desc.backends = wgpu::Backends::PRIMARY;
    let instance = wgpu::Instance::new(desc);
    let backend = if cfg!(target_os = "macos") {
        BackendPref::Auto
    } else {
        BackendPref::Software
    };
    let adapter = request_adapter(&instance, backend).expect("adapter");
    let summary = AdapterSummary::from(adapter.get_info());
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("transparent-bg-host-device"),
        required_features: wgpu::Features::empty(),
        required_limits: required_limits(&adapter.limits()),
        ..wgpu::DeviceDescriptor::default()
    }))
    .expect("device");
    Renderer::from_device(
        device,
        queue,
        summary,
        format,
        RenderConfig {
            width,
            height,
            shadow_size: 256,
            backend,
        },
    )
    .expect("from_device")
}

#[test]
fn transparent_bg_ir_validation_serde_hash_inspect_and_telemetry() {
    let default_env = Environment::default();
    assert!(!default_env.transparent_background);

    // Backward-compatible serde: omitting `transparent_background` defaults to `false`
    // and serializing default omits the field.
    let serialized = serde_json::to_value(&default_env).expect("serialize default env");
    assert!(
        serialized.get("transparent_background").is_none(),
        "default transparent_background must be omitted from JSON: {serialized}"
    );
    let legacy_json = r#"{
        "sky_top":[0.1,0.2,0.3],
        "sky_horizon":[0.4,0.5,0.6],
        "ground_color":[0.1,0.1,0.1],
        "ambient_intensity":0.3,
        "fog_color":[0.2,0.2,0.2],
        "fog_density":0.01
    }"#;
    let parsed: Environment = serde_json::from_str(legacy_json).expect("legacy env parse");
    assert!(!parsed.transparent_background);

    let enabled_env = default_env.clone().with_transparent_background(true);
    assert!(enabled_env.transparent_background);
    let round_trip: Environment =
        serde_json::from_str(&serde_json::to_string(&enabled_env).unwrap()).unwrap();
    assert_eq!(round_trip, enabled_env);

    // Gated IR hash & inspect JSON.
    let opaque_frame = Frame::default();
    let mut transparent_frame = Frame::default();
    transparent_frame.environment = transparent_frame
        .environment
        .with_transparent_background(true);
    let opaque_hash = opaque_frame.ir_hash().expect("opaque hash");
    let transparent_hash = transparent_frame.ir_hash().expect("transparent hash");
    assert_ne!(opaque_hash, transparent_hash);

    let insp_opaque = opaque_frame
        .to_inspect_json(64, 64)
        .expect("inspect opaque");
    assert_eq!(insp_opaque["environment"]["transparent_background"], false);
    let insp_trans = transparent_frame
        .to_inspect_json(64, 64)
        .expect("inspect transparent");
    assert_eq!(insp_trans["environment"]["transparent_background"], true);

    // Reject transparent_background + hdr_pipeline in Frame::validate(), ir_hash(), and Renderer::render().
    let mut invalid = transparent_frame.clone();
    invalid.post_fx = PostFxConfig {
        hdr_pipeline: true,
        ..PostFxConfig::default()
    };
    let err = invalid.validate().unwrap_err();
    assert_eq!(err.code, "E-RENDER");
    assert!(
        err.message.contains("transparent_background") && err.message.contains("hdr_pipeline"),
        "unexpected error: {err}"
    );
    assert_eq!(invalid.ir_hash().unwrap_err().code, "E-RENDER");

    let mut renderer = transparent_test_renderer(32, 32);
    assert_eq!(renderer.render(&invalid).unwrap_err().code, "E-RENDER");

    // Telemetry accurately mirrors transparent_background and never claims both HDR + transparent.
    let tel_opaque = renderer.frame_rendering_telemetry(&opaque_frame);
    assert!(!tel_opaque.transparent_background);
    let tel_trans = renderer.frame_rendering_telemetry(&transparent_frame);
    assert!(tel_trans.transparent_background);
    assert!(!tel_trans.hdr_active);
    let tel_invalid = renderer.frame_rendering_telemetry(&invalid);
    assert!(!tel_invalid.transparent_background);
}

#[test]
fn transparent_bg_empty_opaque_cutout_layered_translucent_skinned_and_recovery() {
    let mut renderer = transparent_test_renderer(64, 64);

    // 1. Empty transparent frame: every pixel is exact (0, 0, 0, 0), lazy pipeline stays None.
    let empty = transparent_base_frame();
    let empty_img = renderer.render(&empty).expect("render empty transparent");
    assert!(
        empty_img.rgba().iter().all(|&b| b == 0),
        "empty transparent frame must be all (0, 0, 0, 0)"
    );
    assert!(
        renderer.transparent_translucent_pipeline.is_none(),
        "opaque/empty transparent frame must not lazily compile transparent translucent pipeline"
    );

    // 2. Opaque cube on transparent background (also check hemisphere ambient with sun = 0).
    let mut opaque_cube_frame = transparent_base_frame();
    opaque_cube_frame.sun.intensity = 0.0;
    opaque_cube_frame.instances.push(Instance::new(
        1,
        "actor_cube",
        Primitive::cube(1.2, 1.2, 1.2),
        Vec3::ZERO,
        Material::matte(0.8, 0.3, 0.2, 0.7),
    ));
    let cube_img = renderer
        .render(&opaque_cube_frame)
        .expect("render opaque cube transparent");
    assert_eq!(
        cube_img.pixel(2, 2).unwrap(),
        [0, 0, 0, 0],
        "corner outside opaque cube must stay transparent"
    );
    let center = cube_img.pixel(32, 32).unwrap();
    assert_eq!(center[3], 255, "opaque silhouette must have alpha 255");
    assert!(
        center[0] > 20,
        "hemisphere ambient must still light opaque cube on transparent background: {center:?}"
    );
    assert!(renderer.transparent_translucent_pipeline.is_none());

    // 3. Alpha-cutout texture on transparent background: hole stays (0,0,0,0), solid ring has alpha 255.
    let mut cutout_rgba = vec![0u8; 16 * 16 * 4];
    for y in 0..16usize {
        for x in 0..16usize {
            let in_hole = (5..11).contains(&x) && (5..11).contains(&y);
            let off = (y * 16 + x) * 4;
            if in_hole {
                cutout_rgba[off..off + 4].copy_from_slice(&[255, 255, 255, 0]);
            } else {
                cutout_rgba[off..off + 4].copy_from_slice(&[220, 180, 60, 255]);
            }
        }
    }
    let cutout_tex = TextureData::from_rgba_srgb(16, 16, cutout_rgba).unwrap();
    let mut cutout_frame = transparent_base_frame();
    cutout_frame.textures.insert(1, cutout_tex);
    cutout_frame.instances.push(Instance::new(
        2,
        "cutout_card",
        Primitive::cube(1.8, 1.8, 0.05),
        Vec3::ZERO,
        Material::matte(1.0, 1.0, 1.0, 0.8)
            .with_base_color_texture(1, [1.0, 1.0], [0.0, 0.0])
            .with_alpha_cutoff(0.5),
    ));
    let cutout_img = renderer.render(&cutout_frame).expect("render cutout");
    assert_eq!(
        cutout_img.pixel(2, 2).unwrap(),
        [0, 0, 0, 0],
        "background corner around cutout must stay transparent"
    );
    assert_eq!(
        cutout_img.pixel(32, 32).unwrap(),
        [0, 0, 0, 0],
        "discarded alpha-cutout hole must stay (0, 0, 0, 0)"
    );
    let ring = cutout_img.pixel(16, 32).unwrap();
    assert_eq!(
        ring[3], 255,
        "opaque cutout border must write alpha 255: {ring:?}"
    );
    assert!(ring[0] > 40, "cutout border must be shaded: {ring:?}");

    // 4. Layered translucent glass (static): premultiplied OVER coverage accumulation.
    let mut single_glass = transparent_base_frame();
    let mut glass_mat = Material::matte(0.9, 0.3, 0.2, 0.6);
    glass_mat.albedo[3] = 0.5;
    single_glass.instances.push(Instance::new(
        3,
        "glass_back",
        Primitive::cube(1.5, 1.5, 0.05),
        Vec3::new(0.0, 0.0, -0.2),
        glass_mat,
    ));
    let glass1_img = renderer
        .render(&single_glass)
        .expect("render single translucent");
    assert!(renderer.transparent_translucent_pipeline.is_some());
    assert_eq!(glass1_img.pixel(2, 2).unwrap(), [0, 0, 0, 0]);
    let p1 = glass1_img.pixel(32, 32).unwrap();
    assert!(
        (120..=136).contains(&p1[3]),
        "single 0.5-alpha glass must write alpha ~128, got {p1:?}"
    );
    assert!(
        p1[0] > 10 && p1[0] <= p1[3] + 1 && p1[1] <= p1[3] + 1 && p1[2] <= p1[3] + 1,
        "single translucent output must be premultiplied (rgb <= alpha): {p1:?}"
    );

    let mut double_glass = single_glass.clone();
    let mut glass_front_mat = Material::matte(0.2, 0.8, 0.9, 0.6);
    glass_front_mat.albedo[3] = 0.5;
    double_glass.instances.push(Instance::new(
        4,
        "glass_front",
        Primitive::cube(1.5, 1.5, 0.05),
        Vec3::new(0.0, 0.0, 0.2),
        glass_front_mat,
    ));
    let glass2_img = renderer
        .render(&double_glass)
        .expect("render layered translucent");
    assert_eq!(glass2_img.pixel(2, 2).unwrap(), [0, 0, 0, 0]);
    let p2 = glass2_img.pixel(32, 32).unwrap();
    assert!(
        (182..=200).contains(&p2[3]) && p2[3] > p1[3] + 40,
        "two 0.5-alpha layers must compose to alpha ~191 (0.75): p1={p1:?}, p2={p2:?}"
    );
    assert!(
        p2[0] <= p2[3] + 1 && p2[1] <= p2[3] + 1 && p2[2] <= p2[3] + 1,
        "layered translucent output must remain premultiplied: {p2:?}"
    );
    assert!(
        p1[0] > p1[2]
            && p2[2] > p2[0]
            && p2[2] > p1[2] + 50
            && (f32::from(p2[0]) / f32::from(p2[3])) < (f32::from(p1[0]) / f32::from(p1[3])),
        "front cyan glass must shift balance from red-dominant to blue-dominant: p1={p1:?}, p2={p2:?}"
    );

    // Textured translucent (`has_alpha == true`, `alpha_cutoff: None`), zero-alpha (`albedo[3] == 0`),
    // and translucent pane behind/over a discarded cutout hole.
    let alpha_tex = TextureData::from_rgba_srgb(4, 4, [240u8, 200, 80, 128].repeat(16)).unwrap();
    let mut tex_trans_frame = transparent_base_frame();
    tex_trans_frame.textures.insert(9, alpha_tex);
    tex_trans_frame.instances.push(Instance::new(
        10,
        "textured_glass",
        Primitive::cube(1.4, 1.4, 0.05),
        Vec3::ZERO,
        Material::matte(1.0, 1.0, 1.0, 0.6).with_base_color_texture(9, [1.0, 1.0], [0.0, 0.0]),
    ));
    let tex_trans_img = renderer
        .render(&tex_trans_frame)
        .expect("render textured translucent");
    let pt = tex_trans_img.pixel(32, 32).unwrap();
    assert!(
        (120..=136).contains(&pt[3]) && pt[0] > 10 && pt[0] <= pt[3] + 1,
        "textured translucent must accumulate premultiplied coverage ~128: {pt:?}"
    );

    let mut zero_alpha_frame = transparent_base_frame();
    let mut zero_mat = Material::matte(1.0, 0.5, 0.2, 0.6);
    zero_mat.albedo[3] = 0.0;
    zero_alpha_frame.instances.push(Instance::new(
        11,
        "invisible_pane",
        Primitive::cube(1.4, 1.4, 0.05),
        Vec3::ZERO,
        zero_mat,
    ));
    let zero_img = renderer
        .render(&zero_alpha_frame)
        .expect("render zero-alpha translucent");
    assert!(
        zero_img.rgba().iter().all(|&b| b == 0),
        "albedo[3] == 0.0 over transparent background must leave target (0, 0, 0, 0)"
    );

    let mut glass_through_hole = cutout_frame.clone();
    glass_through_hole.instances.push(Instance::new(
        12,
        "glass_behind_hole",
        Primitive::cube(1.6, 1.6, 0.05),
        Vec3::new(0.0, 0.0, -0.3),
        glass_mat,
    ));
    let hole_glass_img = renderer
        .render(&glass_through_hole)
        .expect("render glass behind cutout hole");
    let ph = hole_glass_img.pixel(32, 32).unwrap();
    assert!(
        (120..=136).contains(&ph[3]),
        "translucent pane visible through discarded cutout hole must write alpha ~128: {ph:?}"
    );
    assert_eq!(
        hole_glass_img.pixel(16, 32).unwrap()[3],
        255,
        "solid cutout border in front of translucent pane must stay alpha 255"
    );

    // Translucent pane in front of an opaque cube yields alpha 255 in the overlap.
    let mut glass_over_opaque = single_glass.clone();
    glass_over_opaque.instances.push(Instance::new(
        5,
        "opaque_behind",
        Primitive::cube(0.7, 0.7, 0.2),
        Vec3::new(0.0, 0.0, -0.8),
        Material::matte(0.2, 0.7, 0.2, 0.8),
    ));
    let over_img = renderer
        .render(&glass_over_opaque)
        .expect("render glass over opaque");
    assert_eq!(over_img.pixel(2, 2).unwrap(), [0, 0, 0, 0]);
    assert_eq!(
        over_img.pixel(32, 32).unwrap()[3],
        255,
        "translucent over opaque must keep alpha 255"
    );

    // 5. Skinned translucent custom mesh over transparent background.
    let mesh = build_cube(Vec3::new(1.4, 1.4, 0.05));
    let inf = SkinInfluenceData::new(vec![SkinInfluence::rigid(0); mesh.vertices.len()]).unwrap();
    let pal = SkinPaletteData::new(vec![Mat4::IDENTITY.to_cols_array()]).unwrap();
    let mut skinned_trans = transparent_base_frame();
    skinned_trans.custom_meshes.insert("veil".into(), mesh);
    skinned_trans.skin_influences.insert("veil".into(), inf);
    skinned_trans.skin_palettes.insert(1, pal);
    let mut veil_mat = Material::matte(0.9, 0.6, 0.2, 0.6);
    veil_mat.albedo[3] = 0.5;
    skinned_trans.instances.push(
        Instance::new(
            6,
            "skinned_veil",
            Primitive::Custom("veil".into()),
            Vec3::ZERO,
            veil_mat,
        )
        .with_skin_palette(1),
    );
    let skinned_img = renderer
        .render(&skinned_trans)
        .expect("render skinned translucent");
    assert!(
        renderer
            .skin
            .as_ref()
            .expect("skin state")
            .transparent_translucent_pipeline
            .is_some()
    );
    assert_eq!(skinned_img.pixel(2, 2).unwrap(), [0, 0, 0, 0]);
    let ps = skinned_img.pixel(32, 32).unwrap();
    assert!(
        (120..=136).contains(&ps[3]),
        "skinned translucent 0.5-alpha pane must write alpha ~128, got {ps:?}"
    );
    assert!(
        ps[0] > 10 && ps[0] <= ps[3] + 1 && ps[1] <= ps[3] + 1 && ps[2] <= ps[3] + 1,
        "skinned translucent output must be premultiplied: {ps:?}"
    );

    // 6. Subsequent opaque frame on the SAME renderer matches a fresh baseline byte-for-byte.
    let mut opaque_after = double_glass;
    opaque_after.environment.transparent_background = false;
    opaque_after.instances.push(Instance::new(
        7,
        "solid",
        Primitive::cube(0.6, 0.6, 0.6),
        Vec3::new(-1.0, 0.0, -0.5),
        Material::matte(0.3, 0.5, 0.8, 0.5),
    ));
    let reused_opaque = renderer
        .render(&opaque_after)
        .expect("render opaque after transparent");
    let mut fresh_renderer = transparent_test_renderer(64, 64);
    let baseline_opaque = fresh_renderer
        .render(&opaque_after)
        .expect("render fresh baseline opaque");
    assert_eq!(
        reused_opaque.rgba(),
        baseline_opaque.rgba(),
        "transparent rendering must leave zero leaked state for subsequent opaque frames"
    );
    assert!(
        reused_opaque
            .rgba()
            .as_chunks::<4>()
            .0
            .iter()
            .all(|px| px[3] == 255),
        "opaque frame after transparent frame must restore alpha = 255 everywhere"
    );
}

#[test]
fn transparent_bg_parity_across_render_to_view_and_multiview() {
    let mut frame = transparent_base_frame();
    frame.instances.push(Instance::new(
        1,
        "solid_left",
        Primitive::cube(0.7, 0.7, 0.7),
        Vec3::new(-1.2, 0.0, 0.0),
        Material::matte(0.85, 0.25, 0.2, 0.6),
    ));
    let mut glass = Material::matte(0.2, 0.7, 0.9, 0.5);
    glass.albedo[3] = 0.5;
    frame.instances.push(Instance::new(
        2,
        "glass_right",
        Primitive::cube(0.7, 0.7, 0.1),
        Vec3::new(1.2, 0.0, 0.0),
        glass,
    ));

    // 1. render() vs render_to_view() exact byte parity on Rgba8Unorm, plus Bgra8Unorm & Rgba8UnormSrgb checks.
    for format in [
        wgpu::TextureFormat::Rgba8Unorm,
        wgpu::TextureFormat::Bgra8Unorm,
        wgpu::TextureFormat::Rgba8UnormSrgb,
    ] {
        let mut renderer = make_target_renderer(format, 64, 64);
        let tex = renderer.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("transparent-host-target"),
            size: wgpu::Extent3d {
                width: 64,
                height: 64,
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
        renderer
            .render_to_view(&frame, &view, 64, 64)
            .expect("render_to_view transparent");
        let host_bytes = readback_host_target(&renderer, &tex, 64, 64);

        let px = |x: usize, y: usize| -> [u8; 4] {
            let off = (y * 64 + x) * 4;
            host_bytes[off..off + 4].try_into().unwrap()
        };
        assert_eq!(px(2, 2), [0, 0, 0, 0], "{format:?}: corner must stay clear");
        assert_eq!(
            px(18, 32)[3],
            255,
            "{format:?}: opaque left cube must have alpha 255"
        );
        let right = px(46, 32);
        assert!(
            (120..=136).contains(&right[3]),
            "{format:?}: translucent right pane must have alpha ~128, got {right:?}"
        );

        if format == wgpu::TextureFormat::Rgba8Unorm {
            let direct = renderer.render(&frame).expect("direct render");
            assert_eq!(
                host_bytes.as_slice(),
                direct.rgba(),
                "Rgba8Unorm render_to_view must match render() byte-for-byte"
            );
        }
    }

    // 2. MultiviewCapture parity (full view + isolated translucent view).
    let mut renderer = transparent_test_renderer(64, 64);
    let direct = renderer.render(&frame).expect("direct render");

    let mut full_capture = MultiviewCapture::new(MultiviewConfig {
        selection: InstanceSelection::Ids(vec![1, 2]),
        isolate: false,
        views: vec![ViewSpec {
            name: "full".into(),
            camera: ViewCamera::Absolute(frame.camera.clone()),
        }],
        max_ticks: 2,
        width: 64,
        height: 64,
        cols: 1,
        pad: 2,
    })
    .expect("multiview full init");
    full_capture
        .capture_frame(&mut renderer, &frame)
        .expect("multiview full capture");
    let full_out = full_capture.finish().expect("multiview full finish");
    assert_eq!(
        full_out.images[0].rgba(),
        direct.rgba(),
        "MultiviewCapture full transparent view must match render() byte-for-byte"
    );

    let mut iso_capture = MultiviewCapture::new(MultiviewConfig {
        selection: InstanceSelection::Ids(vec![2]),
        isolate: true,
        views: vec![ViewSpec {
            name: "glass_only".into(),
            camera: ViewCamera::Absolute(frame.camera.clone()),
        }],
        max_ticks: 2,
        width: 64,
        height: 64,
        cols: 1,
        pad: 2,
    })
    .expect("multiview isolated init");
    iso_capture
        .capture_frame(&mut renderer, &frame)
        .expect("multiview isolated capture");
    let iso_out = iso_capture.finish().expect("multiview isolated finish");
    assert_eq!(
        iso_out.images[0].pixel(18, 32).unwrap(),
        [0, 0, 0, 0],
        "isolated multiview must leave hidden solid cube region completely transparent"
    );
    let isolated_glass = iso_out.images[0].pixel(46, 32).unwrap();
    assert!(
        (120..=136).contains(&isolated_glass[3]),
        "isolated multiview translucent pane must preserve premultiplied alpha: {isolated_glass:?}"
    );
}
