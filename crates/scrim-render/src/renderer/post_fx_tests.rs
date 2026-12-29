use super::*;
use crate::ir::{
    BloomConfig, Camera, DirectionalLight, Environment, Frame, Instance, Material, OutlineConfig,
    PostFxConfig, Primitive, TonemapMode,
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

pub(super) fn host_device(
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
        label: Some("post-fx-test-device"),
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

pub(super) fn make_target(
    device: &wgpu::Device,
    format: wgpu::TextureFormat,
    width: u32,
    height: u32,
) -> (wgpu::Texture, wgpu::TextureView) {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("post-fx-host-target"),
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

pub(super) fn readback_texture(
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
        label: Some("post-fx-host-readback"),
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
    queue.submit([enc.finish()]);
    let slice = buf.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    rx.recv().unwrap().unwrap();
    let mapped = slice.get_mapped_range().unwrap();
    let mut rgba = Vec::with_capacity((unpadded * height) as usize);
    for y in 0..height as usize {
        let start = y * padded as usize;
        rgba.extend_from_slice(&mapped[start..start + unpadded as usize]);
    }
    drop(mapped);
    buf.unmap();
    if format.remove_srgb_suffix() == wgpu::TextureFormat::Bgra8Unorm {
        for px in rgba.as_chunks_mut::<4>().0 {
            px.swap(0, 2);
        }
    }
    RenderedImage::new(width, height, rgba).unwrap()
}

fn max_channel_diff(a: &RenderedImage, b: &RenderedImage) -> u8 {
    assert_eq!((a.width(), a.height()), (b.width(), b.height()));
    a.rgba()
        .iter()
        .zip(b.rgba())
        .map(|(&x, &y)| x.abs_diff(y))
        .max()
        .unwrap_or(0)
}

fn pixel(img: &RenderedImage, x: u32, y: u32) -> [u8; 4] {
    let i = ((y * img.width() + x) * 4) as usize;
    let px = img.rgba();
    [px[i], px[i + 1], px[i + 2], px[i + 3]]
}

fn dark_studio_frame(instances: Vec<Instance>) -> Frame {
    Frame {
        camera: Camera {
            eye: Vec3::new(0.0, 0.0, 5.0),
            target: Vec3::ZERO,
            up: Vec3::Y,
            fov_y_deg: 45.0,
            near: 0.1,
            far: 100.0,
        },
        environment: Environment {
            sky_top: [0.0, 0.0, 0.0],
            sky_horizon: [0.0, 0.0, 0.0],
            ground_color: [0.0, 0.0, 0.0],
            ambient_intensity: 0.0,
            fog_color: [0.0, 0.0, 0.0],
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
        ..Frame::default()
    }
}

#[test]
fn hdr_disabled_is_lazy_and_matches_default_hdr_aces_and_rejects_unsupported_cleanly() {
    let mut r = test_renderer(64, 64);
    assert!(
        r.hdr_supported(),
        "Lavapipe/WebGPU must support Rgba16Float HDR"
    );

    let mut frame = Frame {
        camera: Camera {
            eye: Vec3::new(0.0, 1.5, 4.5),
            target: Vec3::new(0.0, 0.5, 0.0),
            up: Vec3::Y,
            fov_y_deg: 45.0,
            near: 0.1,
            far: 100.0,
        },
        instances: vec![
            Instance::new(
                1,
                "floor",
                Primitive::plane(8.0, 8.0),
                Vec3::ZERO,
                Material::matte(0.4, 0.45, 0.5, 0.8),
            ),
            Instance::new(
                2,
                "box",
                Primitive::cube(0.6, 0.6, 0.6),
                Vec3::new(0.0, 0.6, 0.0),
                Material::matte(0.8, 0.25, 0.2, 0.5),
            ),
        ],
        ..Frame::default()
    };

    let legacy = r.render(&frame).expect("legacy render");
    assert!(
        r.hdr.is_none(),
        "HDR state must not allocate when hdr_pipeline is false"
    );

    // Simulate an unsupported device and ensure E-RENDER fails before any allocation or pass.
    r.hdr_caps.supported = false;
    r.hdr_caps.reason = "simulated unsupported Rgba16Float";
    frame.post_fx.hdr_pipeline = true;
    let views_before = r.passes.views;
    let err = r
        .render(&frame)
        .expect_err("unsupported HDR must fail cleanly with E-RENDER");
    assert_eq!(err.code, "E-RENDER");
    assert!(err.message.contains("simulated unsupported Rgba16Float"));
    assert!(r.hdr.is_none());
    assert_eq!(r.passes.views, views_before);

    // Re-enable HDR capability and verify HDR ACES (exposure=1, no bloom/outline/depth_fog)
    // closely matches the single-pass legacy ACES output while keeping bloom_mips unallocated.
    r.hdr_caps.supported = true;
    r.hdr_caps.reason = "";
    let hdr_img = r.render(&frame).expect("HDR render");
    let hdr_state = r.hdr.as_ref().expect("HDR state lazily initialized");
    assert!(
        hdr_state.bloom_mip_sizes().is_empty(),
        "bloom mips must stay unallocated when bloom is disabled"
    );
    let max_diff = max_channel_diff(&legacy, &hdr_img);
    assert!(
        max_diff <= 4,
        "HDR default ACES should match legacy single-pass ACES within f16 rounding, got max_diff={max_diff}"
    );
}

#[test]
fn hdr_bloom_preserves_emissive_energy_and_respects_threshold_and_zero_intensity() {
    let mut r = test_renderer(64, 64);

    let make_scene = |emissive: f32, bloom: BloomConfig| {
        let mut mat = Material::matte(0.0, 0.0, 0.0, 1.0);
        mat.emissive = [emissive, emissive, emissive];
        let mut frame = dark_studio_frame(vec![Instance::new(
            1,
            "emitter",
            Primitive::cube(0.35, 0.35, 0.35),
            Vec3::ZERO,
            mat,
        )]);
        frame.post_fx = PostFxConfig {
            hdr_pipeline: true,
            bloom,
            ..Default::default()
        };
        frame
    };

    // Sub-threshold (0.9 < threshold 1.2, soft_knee = 0.0) must not create any bloom halo.
    let sub_bloom = BloomConfig {
        enabled: true,
        threshold: 1.2,
        soft_knee: 0.0,
        intensity: 1.0,
        mip_levels: 4,
        ..BloomConfig::default()
    };
    let sub_img = r.render(&make_scene(0.9, sub_bloom)).unwrap();
    let bright_img = r.render(&make_scene(8.0, sub_bloom)).unwrap();

    // Sample a halo ring clearly outside the small central cube (which spans roughly x,y in 25..39).
    let halo_points = [(18, 32), (46, 32), (32, 18), (32, 46)];
    for (x, y) in halo_points {
        let sub_px = pixel(&sub_img, x, y);
        let bright_px = pixel(&bright_img, x, y);
        assert_eq!(
            sub_px[0], 0,
            "sub-threshold cube must not bloom at ({x},{y}), got {sub_px:?}"
        );
        assert!(
            bright_px[0] >= 12,
            "emissive=8.0 cube must cast a visible HDR bloom halo at ({x},{y}), got {bright_px:?}"
        );
    }

    // Setting bloom.intensity = 0.0 must release bloom_mips and eliminate the halo.
    let zero_intensity = BloomConfig {
        intensity: 0.0,
        ..sub_bloom
    };
    let zero_img = r.render(&make_scene(8.0, zero_intensity)).unwrap();
    assert!(
        r.hdr.as_ref().unwrap().bloom_mip_sizes().is_empty(),
        "bloom mips must be released when bloom.intensity == 0.0"
    );
    for (x, y) in halo_points {
        assert_eq!(
            pixel(&zero_img, x, y)[0],
            0,
            "zero-intensity bloom must not emit halo at ({x},{y})"
        );
    }
}

#[test]
fn hdr_tonemap_modes_are_distinct_and_exposure_is_monotonic() {
    let mut r = test_renderer(64, 64);

    let mut vivid = Material::matte(0.0, 0.0, 0.0, 1.0);
    vivid.emissive = [6.0, 1.5, 0.2];
    let mut mid = Material::matte(0.0, 0.0, 0.0, 1.0);
    mid.emissive = [0.6, 0.45, 0.3];

    let mut frame = dark_studio_frame(vec![
        Instance::new(
            1,
            "vivid",
            Primitive::cube(0.7, 0.7, 0.7),
            Vec3::new(-0.9, 0.0, 0.0),
            vivid,
        ),
        Instance::new(
            2,
            "mid",
            Primitive::cube(0.7, 0.7, 0.7),
            Vec3::new(0.9, 0.0, 0.0),
            mid,
        ),
    ]);
    frame.post_fx.hdr_pipeline = true;

    frame.post_fx.tonemap = TonemapMode::Aces;
    let aces = r.render(&frame).unwrap();
    frame.post_fx.tonemap = TonemapMode::Reinhard;
    let reinhard = r.render(&frame).unwrap();
    frame.post_fx.tonemap = TonemapMode::AgX;
    let agx = r.render(&frame).unwrap();

    assert!(
        max_channel_diff(&aces, &reinhard) >= 10,
        "ACES and Reinhard must visibly differ"
    );
    assert!(
        max_channel_diff(&aces, &agx) >= 10,
        "ACES and AgX must visibly differ"
    );
    assert!(
        max_channel_diff(&reinhard, &agx) >= 10,
        "Reinhard and AgX must visibly differ"
    );

    // Verify bright highlight pixel stays bright and smoothly desaturated toward white on AgX.
    let agx_vivid = pixel(&agx, 20, 32);
    assert!(
        agx_vivid[0] > 180 && agx_vivid[2] > 50 && agx_vivid[3] == 255,
        "AgX vivid highlight must lift blue toward white (desaturating smoothly), got {agx_vivid:?}"
    );

    // Neutral linear gray must stay achromatic under AgX (validates inset/outset balance).
    let mut neutral = Material::matte(0.0, 0.0, 0.0, 1.0);
    neutral.emissive = [0.5, 0.5, 0.5];
    let mut gray_frame = dark_studio_frame(vec![Instance::new(
        1,
        "gray",
        Primitive::cube(1.2, 1.2, 1.2),
        Vec3::ZERO,
        neutral,
    )]);
    gray_frame.post_fx.hdr_pipeline = true;
    gray_frame.post_fx.tonemap = TonemapMode::AgX;
    let gray_px = pixel(&r.render(&gray_frame).unwrap(), 32, 32);
    let max_ch = gray_px[0].max(gray_px[1]).max(gray_px[2]);
    let min_ch = gray_px[0].min(gray_px[1]).min(gray_px[2]);
    assert!(
        max_ch - min_ch <= 2 && gray_px[0] > 120 && gray_px[3] == 255,
        "AgX neutral gray must stay achromatic, got {gray_px:?}"
    );

    // Exposure monotonicity on mid-tone scene across all 3 tonemap curves.
    for mode in [TonemapMode::Aces, TonemapMode::Reinhard, TonemapMode::AgX] {
        let mut f = dark_studio_frame(vec![Instance::new(
            1,
            "mid",
            Primitive::cube(1.2, 1.2, 1.2),
            Vec3::ZERO,
            mid,
        )]);
        f.post_fx.hdr_pipeline = true;
        f.post_fx.tonemap = mode;

        f.post_fx.exposure = 0.25;
        let low = r.render(&f).unwrap().metrics().mean_luma;
        f.post_fx.exposure = 1.0;
        let base = r.render(&f).unwrap().metrics().mean_luma;
        f.post_fx.exposure = 3.0;
        let high = r.render(&f).unwrap().metrics().mean_luma;

        assert!(
            low < base && base < high,
            "{mode:?} exposure must be strictly monotonic: low={low} base={base} high={high}"
        );
    }
}

#[test]
fn hdr_depth_fog_attenuates_far_geometry_without_fogging_sky() {
    let mut r = test_renderer(96, 64);

    let mut dark_mat = Material::matte(0.0, 0.0, 0.0, 1.0);
    dark_mat.emissive = [0.15, 0.15, 0.15];

    let frame = Frame {
        camera: Camera {
            eye: Vec3::new(0.0, 0.0, 5.0),
            target: Vec3::new(0.0, 0.0, 0.0),
            up: Vec3::Y,
            fov_y_deg: 50.0,
            near: 0.1,
            far: 100.0,
        },
        environment: Environment {
            sky_top: [0.85, 0.05, 0.05],
            sky_horizon: [0.85, 0.05, 0.05],
            ground_color: [0.85, 0.05, 0.05],
            ambient_intensity: 0.0,
            fog_color: [0.05, 0.9, 0.1],
            fog_density: 0.06,
            transparent_background: false,
        },
        sun: DirectionalLight {
            intensity: 0.0,
            casts_shadow: false,
            ..Default::default()
        },
        instances: vec![
            // Near cube on the left (distance ~3 m)
            Instance::new(
                1,
                "near_box",
                Primitive::cube(0.55, 0.55, 0.55),
                Vec3::new(-1.0, -0.2, 2.0),
                dark_mat,
            ),
            // Far cube on the right (distance ~23 m, off-center so Euclidean != planar Z)
            Instance::new(
                2,
                "far_box",
                Primitive::cube(4.0, 4.0, 1.0),
                Vec3::new(6.5, -1.5, -18.0),
                dark_mat,
            ),
        ],
        post_fx: PostFxConfig {
            hdr_pipeline: true,
            depth_fog: true,
            ..Default::default()
        },
        ..Frame::default()
    };

    let img = r.render(&frame).unwrap();
    // Top sky pixel must remain red (sky cleared depth == 1.0 excluded by `d_center < 1.0`).
    let sky_px = pixel(&img, 48, 4);
    assert!(
        sky_px[0] > 160 && sky_px[1] < 80,
        "sky must remain red and unaffected by depth_fog, got {sky_px:?}"
    );
    // Near cube (left) vs far cube (right): far cube must be much greener due to fog.
    let near_px = pixel(&img, 24, 36);
    let far_px = pixel(&img, 72, 36);
    assert!(
        far_px[1] > near_px[1] + 45 && far_px[0] + 20 < near_px[0],
        "far cube must accumulate much stronger green depth_fog than near cube: near={near_px:?}, far={far_px:?}"
    );

    // Reconstructed Euclidean ray-distance depth_fog must match inline world-space fog on
    // opaque geometry (including off-center corners where planar view-Z diverges from Euclidean).
    let mut inline_fog = frame;
    inline_fog.post_fx.depth_fog = false;
    let inline_img = r.render(&inline_fog).unwrap();
    let fog_diff = max_channel_diff(&img, &inline_img);
    assert!(
        fog_diff <= 4,
        "post-pass Euclidean depth_fog must match inline world-distance fog on opaque scenes, got max_diff={fog_diff}"
    );

    // Wide-range frustum regression (near=0.01, far=10_000.0): geometry at z=5_000 m has
    // NDC depth ~0.999999 > 0.999998 and must still receive accurate depth_fog while sky does not.
    let huge_frustum = Frame {
        camera: Camera {
            eye: Vec3::ZERO,
            target: Vec3::new(0.0, 0.0, -1.0),
            up: Vec3::Y,
            fov_y_deg: 50.0,
            near: 0.01,
            far: 10_000.0,
        },
        environment: Environment {
            sky_top: [0.85, 0.05, 0.05],
            sky_horizon: [0.85, 0.05, 0.05],
            ground_color: [0.85, 0.05, 0.05],
            ambient_intensity: 0.0,
            fog_color: [0.05, 0.9, 0.1],
            fog_density: 0.0005,
            transparent_background: false,
        },
        sun: DirectionalLight {
            intensity: 0.0,
            casts_shadow: false,
            ..Default::default()
        },
        instances: vec![Instance::new(
            1,
            "distant_slab",
            Primitive::cube(1200.0, 900.0, 50.0),
            Vec3::new(0.0, -700.0, -5_000.0),
            dark_mat,
        )],
        post_fx: PostFxConfig {
            hdr_pipeline: true,
            depth_fog: true,
            ..Default::default()
        },
        ..Frame::default()
    };
    let huge_depth = r.render(&huge_frustum).unwrap();
    let mut huge_inline = huge_frustum;
    huge_inline.post_fx.depth_fog = false;
    let huge_inline_img = r.render(&huge_inline).unwrap();

    let huge_sky = pixel(&huge_depth, 48, 4);
    let huge_slab = pixel(&huge_depth, 48, 52);
    assert!(
        huge_sky[0] > 160 && huge_sky[1] < 80,
        "wide-frustum sky must stay unfogged, got {huge_sky:?}"
    );
    assert!(
        huge_slab[1] > 180 && huge_slab[0] < 100,
        "slab at z=5000m (near=0.01, far=10000) must receive strong green depth_fog, got {huge_slab:?}"
    );
    let huge_diff = max_channel_diff(&huge_depth, &huge_inline_img);
    assert!(
        huge_diff <= 4,
        "wide-frustum depth_fog must match inline fog without premature sky-threshold cutoff, got max_diff={huge_diff}"
    );
}

#[test]
fn hdr_depth_outline_marks_silhouette_and_keeps_flat_interior_and_borders_clean() {
    let mut r = test_renderer(64, 64);

    let mut white = Material::matte(0.0, 0.0, 0.0, 1.0);
    white.emissive = [0.85, 0.85, 0.85];

    let mut frame = Frame {
        camera: Camera {
            eye: Vec3::new(0.0, 0.0, 5.0),
            target: Vec3::ZERO,
            up: Vec3::Y,
            fov_y_deg: 45.0,
            near: 0.1,
            far: 100.0,
        },
        environment: Environment {
            sky_top: [0.85, 0.85, 0.85],
            sky_horizon: [0.85, 0.85, 0.85],
            ground_color: [0.85, 0.85, 0.85],
            ambient_intensity: 0.0,
            fog_color: [0.0, 0.0, 0.0],
            fog_density: 0.0,
            transparent_background: false,
        },
        sun: DirectionalLight {
            intensity: 0.0,
            casts_shadow: false,
            ..Default::default()
        },
        instances: vec![Instance::new(
            1,
            "cube",
            Primitive::cube(0.8, 0.8, 0.8),
            Vec3::ZERO,
            white,
        )],
        post_fx: PostFxConfig {
            hdr_pipeline: true,
            ..Default::default()
        },
        ..Frame::default()
    };

    let no_outline = r.render(&frame).unwrap();
    frame.post_fx.outline = OutlineConfig {
        enabled: true,
        color: [0.0, 0.0, 0.0],
        strength: 1.0,
        depth_threshold: 0.08,
    };
    let outlined = r.render(&frame).unwrap();

    // Image borders must stay bright sky (zero false border outlines).
    for (x, y) in [(0, 0), (63, 0), (0, 63), (63, 63), (32, 0), (0, 32)] {
        let px = pixel(&outlined, x, y);
        assert!(
            px[0] > 170,
            "border ({x},{y}) must not be outlined, got {px:?}"
        );
    }
    // Flat front-face interior center must remain bright (no false interior creases).
    let center = pixel(&outlined, 32, 32);
    assert!(
        center[0] > 170,
        "cube center must stay bright, got {center:?}"
    );

    // Scanning along row y=32 from left border to center must hit dark silhouette pixels.
    let (edge_x, min_edge_luma) = (4..30)
        .map(|x| (x, pixel(&outlined, x, 32)[0]))
        .min_by_key(|&(_, v)| v)
        .unwrap();
    let min_no_outline_luma = (4..30).map(|x| pixel(&no_outline, x, 32)[0]).min().unwrap();
    assert!(
        min_edge_luma < 40 && min_no_outline_luma > 160,
        "silhouette must darken sharply with outline on (min_edge={min_edge_luma}, without={min_no_outline_luma})"
    );

    // Non-black outline color must tint the silhouette edge cleanly.
    frame.post_fx.outline.color = [0.0, 0.9, 0.15];
    let green_outlined = r.render(&frame).unwrap();
    let green_edge = pixel(&green_outlined, edge_x, 32);
    assert!(
        green_edge[1] > 150 && green_edge[0] < 60 && green_edge[3] == 255,
        "colored outline must tint silhouette edge green at ({edge_x},32), got {green_edge:?}"
    );
}

#[test]
fn hdr_render_to_view_and_multiview_match_across_unorm_and_srgb_targets() {
    let mut emit = Material::matte(0.3, 0.5, 0.8, 0.5);
    emit.emissive = [3.5, 1.2, 0.3];

    let frame = Frame {
        camera: Camera {
            eye: Vec3::new(0.0, 1.5, 5.0),
            target: Vec3::new(0.0, 0.3, 0.0),
            up: Vec3::Y,
            fov_y_deg: 45.0,
            near: 0.1,
            far: 100.0,
        },
        environment: Environment {
            fog_color: [0.2, 0.3, 0.45],
            fog_density: 0.04,
            ..Default::default()
        },
        instances: vec![
            Instance::new(
                1,
                "floor",
                Primitive::plane(8.0, 8.0),
                Vec3::ZERO,
                Material::matte(0.35, 0.38, 0.4, 0.8),
            ),
            Instance::new(
                2,
                "beacon",
                Primitive::cube(0.6, 0.6, 0.6),
                Vec3::new(0.0, 0.6, 0.0),
                emit,
            ),
        ],
        post_fx: PostFxConfig {
            hdr_pipeline: true,
            tonemap: TonemapMode::AgX,
            exposure: 1.15,
            depth_fog: true,
            bloom: BloomConfig {
                enabled: true,
                threshold: 1.0,
                soft_knee: 0.5,
                intensity: 0.45,
                mip_levels: 4,
                ..BloomConfig::default()
            },
            outline: OutlineConfig {
                enabled: true,
                color: [0.05, 0.05, 0.08],
                strength: 0.75,
                depth_threshold: 0.08,
            },
            ..PostFxConfig::default()
        },
        ..Frame::default()
    };

    let (w, h) = (64, 48);
    let mut baseline_r = test_renderer(w, h);
    let capture_unorm = baseline_r.render(&frame).unwrap();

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

        let self_diff = max_channel_diff(&via_view, &via_render);
        assert!(
            self_diff <= 1,
            "{fmt:?} render_to_view vs render must match, got max_diff={self_diff}"
        );
        let cross_fmt_diff = max_channel_diff(&capture_unorm, &via_view);
        assert!(
            cross_fmt_diff <= 2,
            "{fmt:?} must single-encode sRGB matching Rgba8Unorm, got max_diff={cross_fmt_diff}"
        );
    }

    // MultiviewCapture parity with 2 heterogeneous cameras (distinct eye, near, far, fov_y_deg)
    // under depth_fog: true, proving PostFxUniforms updates per camera view cleanly.
    let side_cam = Camera {
        eye: Vec3::new(6.0, 2.2, 0.5),
        target: Vec3::new(0.0, 0.4, 0.0),
        up: Vec3::Y,
        fov_y_deg: 65.0,
        near: 0.5,
        far: 40.0,
    };
    let mut mv = MultiviewCapture::new(MultiviewConfig {
        selection: InstanceSelection::Ids(vec![2]),
        isolate: false,
        views: vec![
            ViewSpec {
                name: "front".into(),
                camera: ViewCamera::Absolute(frame.camera.clone()),
            },
            ViewSpec {
                name: "side_wide".into(),
                camera: ViewCamera::Absolute(side_cam.clone()),
            },
        ],
        max_ticks: 1,
        width: w,
        height: h,
        cols: 2,
        pad: 2,
    })
    .unwrap();
    mv.capture_frame(&mut baseline_r, &frame).unwrap();
    let out = mv.finish().unwrap();
    assert_eq!(out.images.len(), 2);
    assert!(
        max_channel_diff(&out.images[0], &capture_unorm) <= 1,
        "MultiviewCapture front view must match standalone HDR render"
    );
    let mut side_frame = frame.clone();
    side_frame.camera = side_cam;
    let side_standalone = baseline_r.render(&side_frame).unwrap();
    assert!(
        max_channel_diff(&out.images[1], &side_standalone) <= 1,
        "MultiviewCapture heterogeneous side view must match standalone HDR render"
    );
}

#[test]
fn hdr_odd_resizes_tiny_targets_and_extreme_emissive_stay_finite() {
    let (dev, q, mut r) = host_device(wgpu::TextureFormat::Rgba8Unorm, 81, 57);

    let mut nuclear = Material::matte(0.0, 0.0, 0.0, 1.0);
    nuclear.emissive = [100_000.0, 0.0, 0.0]; // > f16 max (65504.0)

    let mut frame = dark_studio_frame(vec![Instance::new(
        1,
        "nuclear",
        Primitive::cube(0.55, 0.55, 0.55),
        Vec3::ZERO,
        nuclear,
    )]);
    frame.post_fx = PostFxConfig {
        hdr_pipeline: true,
        tonemap: TonemapMode::AgX,
        exposure: 2.0,
        depth_fog: true,
        bloom: BloomConfig {
            enabled: true,
            threshold: 0.5,
            soft_knee: 0.5,
            intensity: 4.0,
            mip_levels: 5,
            ..BloomConfig::default()
        },
        outline: OutlineConfig {
            enabled: true,
            color: [0.0, 0.0, 0.0],
            strength: 0.5,
            depth_threshold: 0.08,
        },
        ..PostFxConfig::default()
    };

    // Dynamic NPOT + tiny target resize cycle: 81x57 -> 3x5 -> 1x1 -> 81x57.
    for &(w, h, ref expected_mips) in &[
        (
            81u32,
            57u32,
            vec![(40, 28), (20, 14), (10, 7), (5, 3), (2, 1)],
        ),
        (3, 5, vec![(1, 2), (1, 1)]),
        (1, 1, vec![(1, 1)]),
        (81, 57, vec![(40, 28), (20, 14), (10, 7), (5, 3), (2, 1)]),
    ] {
        let (tex, view) = make_target(&dev, wgpu::TextureFormat::Rgba8Unorm, w, h);
        r.render_to_view(&frame, &view, w, h).unwrap();
        let hdr = r.hdr.as_ref().unwrap();
        assert_eq!(hdr.target_size(), (w, h));
        assert_eq!(&hdr.bloom_mip_sizes(), expected_mips);
        let img = readback_texture(&dev, &q, &tex, w, h, wgpu::TextureFormat::Rgba8Unorm);
        assert!(
            img.rgba().as_chunks::<4>().0.iter().all(|px| px[3] == 255),
            "every pixel at {w}x{h} must preserve opaque alpha=255"
        );
        let center = pixel(&img, w / 2, h / 2);
        assert!(
            center[0] > 200,
            "extreme emissive at {w}x{h} must stay bright and finite without f16 NaN collapse, got {center:?}"
        );
    }

    // Verify Aces, Reinhard, and AgX all keep center + surrounding bloom halo finite and alpha=255.
    for mode in [TonemapMode::Aces, TonemapMode::Reinhard, TonemapMode::AgX] {
        frame.post_fx.tonemap = mode;
        let img = r.render(&frame).unwrap();
        assert!(
            img.rgba().as_chunks::<4>().0.iter().all(|px| px[3] == 255),
            "{mode:?} must preserve alpha=255 everywhere"
        );
        let center = pixel(&img, 40, 28);
        let halo_left = pixel(&img, 18, 28);
        let halo_right = pixel(&img, 62, 28);
        assert!(
            center[0] > 200 && halo_left[0] > 30 && halo_right[0] > 30,
            "{mode:?} center and bloom halo must stay bright/finite under emissive=100000: center={center:?} halo_l={halo_left:?} halo_r={halo_right:?}"
        );
    }
}

#[test]
fn hdr_nonfiltering_fallback_alternating_sizes_and_rejected_frame_preserve_live_hdr() {
    let (dev, _q, mut r) = host_device(wgpu::TextureFormat::Rgba8Unorm, 64, 64);
    // Force NonFiltering / Nearest HDR sampler fallback before lazy HdrState creation.
    r.hdr_caps.filterable_hdr = false;

    let mut emitter = Material::matte(0.0, 0.0, 0.0, 1.0);
    emitter.emissive = [8.0, 6.0, 2.0];
    let mut frame = dark_studio_frame(vec![Instance::new(
        1,
        "emitter",
        Primitive::cube(0.4, 0.4, 0.4),
        Vec3::ZERO,
        emitter,
    )]);
    frame.post_fx = PostFxConfig {
        hdr_pipeline: true,
        bloom: BloomConfig {
            enabled: true,
            threshold: 1.0,
            soft_knee: 0.5,
            intensity: 0.9,
            mip_levels: 4,
            ..BloomConfig::default()
        },
        ..Default::default()
    };

    let nearest_img = r.render(&frame).unwrap();
    assert!(
        nearest_img
            .rgba()
            .as_chunks::<4>()
            .0
            .iter()
            .all(|px| px[3] == 255)
    );
    assert!(
        pixel(&nearest_img, 18, 32)[0] >= 10,
        "NonFiltering HDR fallback must still produce a visible bloom halo"
    );

    // Alternate render_to_view(96x48) -> render(64x64) -> legacy HDR off -> HDR on.
    let (_tex_wide, view_wide) = make_target(&dev, wgpu::TextureFormat::Rgba8Unorm, 96, 48);
    r.render_to_view(&frame, &view_wide, 96, 48).unwrap();
    assert_eq!(r.hdr.as_ref().unwrap().target_size(), (96, 48));

    let back_to_64 = r.render(&frame).unwrap();
    assert_eq!(r.hdr.as_ref().unwrap().target_size(), (64, 64));
    assert_eq!(max_channel_diff(&nearest_img, &back_to_64), 0);

    let mut legacy = frame.clone();
    legacy.post_fx.hdr_pipeline = false;
    let _legacy_img = r.render(&legacy).unwrap();
    assert_eq!(r.hdr.as_ref().unwrap().target_size(), (64, 64));
    let mips_before = r.hdr.as_ref().unwrap().bloom_mip_sizes();
    assert!(!mips_before.is_empty());

    // A rejected frame at a different size must leave live self.hdr size & bloom mips untouched.
    let (_tex_bad, view_bad) = make_target(&dev, wgpu::TextureFormat::Rgba8Unorm, 32, 32);
    let mut bad = frame.clone();
    bad.instances[0].mesh = Primitive::Custom("missing_mesh".into());
    let err = r
        .render_to_view(&bad, &view_bad, 32, 32)
        .expect_err("missing custom mesh must fail with E-RENDER");
    assert_eq!(err.code, "E-RENDER");
    assert_eq!(r.hdr.as_ref().unwrap().target_size(), (64, 64));
    assert_eq!(r.hdr.as_ref().unwrap().bloom_mip_sizes(), mips_before);

    // Subsequent valid HDR frame after toggling off and rejecting still renders identically.
    let recovered = r.render(&frame).unwrap();
    assert_eq!(max_channel_diff(&nearest_img, &recovered), 0);
}

#[test]
fn hdr_translucent_instances_preserve_inline_fog_emissive_bloom_and_opaque_alpha() {
    let mut r = test_renderer(64, 64);

    let mut glass = Material::matte(0.1, 0.2, 0.8, 0.2);
    glass.albedo[3] = 0.5;
    glass.emissive = [12.0, 0.0, 0.0];

    let mut frame = Frame {
        camera: Camera {
            eye: Vec3::new(0.0, 0.0, 6.0),
            target: Vec3::ZERO,
            up: Vec3::Y,
            fov_y_deg: 45.0,
            near: 0.1,
            far: 100.0,
        },
        environment: Environment {
            sky_top: [0.0, 0.0, 0.0],
            sky_horizon: [0.0, 0.0, 0.0],
            ground_color: [0.0, 0.0, 0.0],
            ambient_intensity: 0.0,
            fog_color: [0.05, 0.9, 0.1],
            fog_density: 0.25,
            transparent_background: false,
        },
        sun: DirectionalLight {
            intensity: 0.0,
            casts_shadow: false,
            ..Default::default()
        },
        instances: vec![Instance::new(
            1,
            "glass_pane",
            Primitive::cube(0.45, 0.45, 0.1),
            Vec3::ZERO,
            glass,
        )],
        post_fx: PostFxConfig {
            hdr_pipeline: true,
            depth_fog: false,
            bloom: BloomConfig {
                enabled: true,
                threshold: 1.0,
                soft_knee: 0.5,
                intensity: 0.8,
                mip_levels: 4,
                ..BloomConfig::default()
            },
            ..Default::default()
        },
        ..Frame::default()
    };

    // With depth_fog: false, translucent glass still gets inline green fog in linear HDR,
    // emits HDR bloom halo into dark sky, and preserves opaque alpha=255 everywhere.
    let inline_img = r.render(&frame).unwrap();
    assert!(
        inline_img
            .rgba()
            .as_chunks::<4>()
            .0
            .iter()
            .all(|px| px[3] == 255)
    );
    let center_inline = pixel(&inline_img, 32, 32);
    let halo_inline = pixel(&inline_img, 18, 32);
    assert!(
        center_inline[1] > 100 && halo_inline[0] >= 10,
        "translucent HDR glass with depth_fog=false must keep inline green fog and emit bloom halo: center={center_inline:?}, halo={halo_inline:?}"
    );

    // With depth_fog: true, glass skips inline fog (since translucent doesn't write depth,
    // sky depth == 1.0 stays unfogged behind it), so center green drops sharply vs depth_fog=false.
    frame.post_fx.depth_fog = true;
    let depth_img = r.render(&frame).unwrap();
    assert!(
        depth_img
            .rgba()
            .as_chunks::<4>()
            .0
            .iter()
            .all(|px| px[3] == 255)
    );
    let center_depth = pixel(&depth_img, 32, 32);
    assert!(
        center_inline[1] > center_depth[1] + 40,
        "depth_fog=false must preserve inline fog on translucent glass vs depth_fog=true: inline={center_inline:?}, depth={center_depth:?}"
    );
}

#[test]
fn hdr_jimenez_bloom_impulse_spread_smoothness_and_determinism() {
    let mut r = test_renderer(64, 64);

    // Tiny ~1-2 px HDR specular impulse at screen center on a black studio backdrop.
    // Camera at z=5, fov_y=45 deg => full height ~4.14 m => 1 px ~0.065 m => cube(0.045) is ~1-2 px.
    let mut glint = Material::matte(0.0, 0.0, 0.0, 1.0);
    glint.emissive = [48.0, 32.0, 16.0];
    let make_impulse_frame = |spread: f32| {
        let mut frame = dark_studio_frame(vec![Instance::new(
            1,
            "impulse_glint",
            Primitive::cube(0.045, 0.045, 0.045),
            Vec3::ZERO,
            glint,
        )]);
        frame.post_fx = PostFxConfig {
            hdr_pipeline: true,
            bloom: BloomConfig {
                enabled: true,
                threshold: 1.0,
                soft_knee: 0.5,
                intensity: 1.2,
                mip_levels: 4,
                spread,
            },
            ..PostFxConfig::default()
        };
        frame
    };

    // Confirm the unbloomed impulse covers only a tiny 1-2 px core around center (32, 32).
    let mut raw_frame = make_impulse_frame(1.0);
    raw_frame.post_fx.bloom.enabled = false;
    let raw_img = r.render(&raw_frame).unwrap();
    let lit_raw_pixels = raw_img
        .rgba()
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|px| px[0] > 0)
        .count();
    assert!(
        (1..=4).contains(&lit_raw_pixels),
        "impulse emitter must span 1..=4 raw pixels, got {lit_raw_pixels}"
    );

    // Default spread=1.0: bit-exact deterministic across repeated renders.
    let f_default = make_impulse_frame(1.0);
    let img_a = r.render(&f_default).unwrap();
    let img_b = r.render(&f_default).unwrap();
    assert_eq!(
        max_channel_diff(&img_a, &img_b),
        0,
        "Jimenez 13-tap + 3x3 tent bloom must be bit-exact deterministic"
    );

    // Smooth monotonic radial falloff along +X from the impulse core (no stair-step inversions).
    let ring_radii = [3u32, 6, 10, 15, 22];
    let ring_r: Vec<u8> = ring_radii
        .iter()
        .map(|&dx| pixel(&img_a, 32 + dx, 32)[0])
        .collect();
    assert!(
        ring_r[0] >= 40 && ring_r[2] >= 10,
        "1-2 px HDR impulse must produce a smooth multi-ring Jimenez halo, got ring_r={ring_r:?}"
    );
    for w in ring_r.windows(2) {
        assert!(
            w[0] >= w[1],
            "radial halo profile must decay monotonically without aliasing spikes: ring_r={ring_r:?}"
        );
    }

    // 4-way radial symmetry around the exact 64x64 viewport center (31.5, 31.5) at r ~= 7.5 px.
    let sym = [
        pixel(&img_a, 24, 31)[0],
        pixel(&img_a, 39, 31)[0],
        pixel(&img_a, 31, 24)[0],
        pixel(&img_a, 31, 39)[0],
    ];
    let sym_min = *sym.iter().min().unwrap();
    let sym_max = *sym.iter().max().unwrap();
    assert!(
        sym_max - sym_min <= 2 && sym_min >= 12,
        "Jimenez bloom halo must be radially symmetric around center: sym={sym:?}"
    );

    // Tunable coarse-mip spread: wider spread=2.5 pushes visibly more energy into the outer ring
    // than tight spread=0.5 while staying strictly finite and opaque.
    let img_tight = r.render(&make_impulse_frame(0.5)).unwrap();
    let img_wide = r.render(&make_impulse_frame(2.5)).unwrap();
    let outer_tight: u32 = [(14, 31), (49, 31), (31, 14), (31, 49)]
        .into_iter()
        .map(|(x, y)| u32::from(pixel(&img_tight, x, y)[0]))
        .sum();
    let outer_wide: u32 = [(14, 31), (49, 31), (31, 14), (31, 49)]
        .into_iter()
        .map(|(x, y)| u32::from(pixel(&img_wide, x, y)[0]))
        .sum();
    assert!(
        outer_wide > outer_tight + 16,
        "wider bloom.spread=2.5 must expand outer halo vs spread=0.5: tight={outer_tight} wide={outer_wide}"
    );
}

#[test]
fn hdr_dof_small_coc_3x3_fallback_monotonic_and_bleed_guarded() {
    use crate::ir::{DofConfig, SpatialAaConfig};

    let (w, h) = (96, 72);
    let mut r = test_renderer(w, h);

    // High-contrast dark backdrop at z = 0 with bright white vertical bars at the same depth
    // (view_z = 10.0 from camera at z = 10.0, ~240 LSB step contrast so 0.5 px smoothing stays
    // well above 8-bit quantization), plus an in-focus bright green foreground cube at z = 6.0
    // (view_z = 4.0) to test the near-field bleed guard inside the small-CoC 3x3 regime.
    let mut instances = vec![
        Instance::new(
            1,
            "dark_bg",
            Primitive::cube(12.0, 12.0, 0.1),
            Vec3::new(0.0, 0.0, -0.1),
            Material::emissive(0.2, 0.2, 0.2, 1.0),
        ),
        Instance::new(
            2,
            "fg_green_sharp",
            Primitive::cube(1.1, 1.1, 0.2),
            Vec3::new(-1.1, 0.0, 6.0),
            Material::emissive(0.0, 1.0, 0.0, 3.0),
        ),
    ];
    for (idx, x_pos) in [0.9_f32, 1.9, 2.9, 3.9].into_iter().enumerate() {
        instances.push(Instance::new(
            10 + idx as u64,
            format!("bar_{idx}"),
            Primitive::cube(0.22, 6.0, 0.05),
            Vec3::new(x_pos, 0.0, 0.0),
            Material::emissive(0.85, 0.85, 0.85, 1.0),
        ));
    }
    let base_frame = |max_blur_px: f32, dof_enabled: bool, aa_enabled: bool| Frame {
        camera: Camera {
            eye: Vec3::new(0.0, 0.0, 10.0),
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
            ambient_intensity: 0.1,
            fog_color: [0.0; 3],
            fog_density: 0.0,
            transparent_background: false,
        },
        sun: DirectionalLight {
            direction: Vec3::new(0.0, -0.2, -1.0),
            color: [1.0, 1.0, 1.0],
            intensity: 0.5,
            casts_shadow: false,
            shadow_bounds: None,
            shadow_bias: None,
            shadow_cascade: None,
            light_filter: None,
        },
        instances: instances.clone(),
        post_fx: PostFxConfig {
            hdr_pipeline: true,
            dof: DofConfig {
                enabled: dof_enabled,
                // fg_green_sharp sits at view_z=4.0 (sharp: coc=0.0);
                // background bars sit at view_z=10.0 (coc = (10-4)/6 = 1.0 => blur_r == max_blur_px).
                focus_dist: 4.0,
                focus_range: 6.0,
                max_blur_px,
            },
            spatial_aa: SpatialAaConfig {
                enabled: aa_enabled,
                strength: 1.0,
                edge_threshold: 0.05,
            },
            ..PostFxConfig::default()
        },
        ..Frame::default()
    };

    // Measure L2 horizontal edge energy on the right half of the checkerboard (away from fg cube):
    // L1 total variation is invariant to gentle step smoothing, whereas L2 edge energy decays
    // strictly monotonically for every positive smoothing radius.
    let right_grad_l2 = |img: &RenderedImage| -> f64 {
        let mut s = 0.0;
        for y in 12..60u32 {
            for x in 56..86u32 {
                let a = pixel(img, x, y);
                let b = pixel(img, x + 1, y);
                let d = f64::from(a[0]) - f64::from(b[0]);
                s += d * d;
            }
        }
        s
    };

    let img_sharp = r.render(&base_frame(0.0, false, false)).unwrap();
    // At blur_r = 0.10 <= 0.15 px, DoF stays exact sharp.
    let img_sub_thresh = r.render(&base_frame(0.10, true, false)).unwrap();
    assert_eq!(
        max_channel_diff(&img_sharp, &img_sub_thresh),
        0,
        "blur_r <= 0.15 px must remain bit-identically sharp"
    );

    // Smooth monotonic softening across the small-CoC 3x3 band (0.5 -> 0.9 -> 1.4 px)
    // and into the 12-tap Vogel disk (>= 1.6 -> 2.4 px).
    let g0 = right_grad_l2(&img_sharp);
    let img_05 = r.render(&base_frame(0.5, true, false)).unwrap();
    let img_09 = r.render(&base_frame(0.9, true, false)).unwrap();
    let img_14 = r.render(&base_frame(1.4, true, false)).unwrap();
    let img_24 = r.render(&base_frame(2.4, true, false)).unwrap();
    let (g05, g09, g14, g24) = (
        right_grad_l2(&img_05),
        right_grad_l2(&img_09),
        right_grad_l2(&img_14),
        right_grad_l2(&img_24),
    );
    assert!(
        g0 > g05 && g05 > g09 && g09 > g14 && g14 > g24,
        "DoF edge contrast must decay monotonically across small-CoC 3x3 and Vogel handoff: \
         g0={g0:.1} g05={g05:.1} g09={g09:.1} g14={g14:.1} g24={g24:.1}"
    );

    // Near-field bleed guard inside small-CoC 3x3 band (blur_r = 0.9 px):
    // pixels on the background immediately outside the sharp bright green cube must not gain green halo.
    let mut green_bleed_max = 0i32;
    for y in 20..52u32 {
        for x in 10..52u32 {
            let p_sharp = pixel(&img_sharp, x, y);
            let p_blur = pixel(&img_09, x, y);
            // Identify pure neutral background pixels (not inside the green foreground cube).
            if i32::from(p_sharp[1]) - i32::from(p_sharp[0]) < 15 {
                let shift = (i32::from(p_blur[1]) - i32::from(p_blur[0]))
                    - (i32::from(p_sharp[1]) - i32::from(p_sharp[0]));
                green_bleed_max = green_bleed_max.max(shift);
            }
        }
    }
    assert!(
        green_bleed_max <= 4,
        "small-CoC 3x3 DoF must block sharp green foreground bleed into background, got max_shift={green_bleed_max}"
    );

    // spatial_aa must skip pixels already blurred by small-CoC 3x3 DoF (blur_r = 0.4 px > 0.15 px).
    let img_04_no_aa = r.render(&base_frame(0.4, true, false)).unwrap();
    let img_04_with_aa = r.render(&base_frame(0.4, true, true)).unwrap();
    let mut bg_aa_diff = 0u8;
    for y in 12..60u32 {
        for x in 56..86u32 {
            let a = pixel(&img_04_no_aa, x, y);
            let b = pixel(&img_04_with_aa, x, y);
            for c in 0..3 {
                bg_aa_diff = bg_aa_diff.max(a[c].abs_diff(b[c]));
            }
        }
    }
    assert_eq!(
        bg_aa_diff, 0,
        "spatial_aa must skip pixels softened by small-CoC 3x3 DoF (blur_r=0.4 px)"
    );
}

#[test]
fn hdr_does_not_raise_webgpu_required_limits() {
    assert_eq!(
        wgpu::TextureFormat::Rgba16Float.target_pixel_byte_cost(),
        Some(8)
    );
    assert_eq!(
        wgpu::TextureFormat::Rgba16Float.required_features(),
        wgpu::Features::empty()
    );
    let required = required_limits(&wgpu::Limits::downlevel_defaults());
    assert_eq!(required.max_color_attachments, 1);
    assert_eq!(required.max_color_attachment_bytes_per_sample, 8);
}
