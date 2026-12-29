use super::*;
use crate::ir::{
    BloomConfig, Camera, DirectionalLight, Environment, Frame, Instance, Material, PostFxConfig,
    Primitive, SkinInfluenceData, SkinPaletteData, TextureData, TonemapMode,
};
use crate::mesh::{MAX_SKIN_BONES, MeshData, SkinInfluence, Vertex, skin_vertices_into};
use crate::multiview::{
    InstanceSelection, MultiviewCapture, MultiviewConfig, ViewCamera, ViewSpec,
};
use scrim_core::glam::{Mat4, Vec3};

fn test_renderer(width: u32, height: u32) -> Renderer {
    Renderer::new(RenderConfig {
        width,
        height,
        shadow_size: 256,
        backend: BackendPref::Auto,
    })
    .expect("renderer init")
}

// Keep all the palette fixtures at the same downlevel ceilings. A test
// restricting just one limit must not require unrelated color/storage slots.
fn skin_test_limits() -> wgpu::Limits {
    required_limits(&wgpu::Limits::downlevel_defaults())
}

#[test]
fn skin_fixtures_fit_a_two_attachment_adapter() {
    let mut available = wgpu::Limits::downlevel_defaults();
    available.max_color_attachments = 2;
    available.max_storage_buffers_per_shader_stage = 3;
    assert!(skin_test_limits().check_limits(&available));
    available.max_color_attachments = 0;
    assert!(!skin_test_limits().check_limits(&available));
}

fn restricted_downlevel_renderer(
    width: u32,
    height: u32,
    max_storage_binding: Option<u64>,
) -> (wgpu::Device, wgpu::Queue, Renderer) {
    let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
    desc.backends = wgpu::Backends::PRIMARY;
    let instance = wgpu::Instance::new(desc);
    let adapter = request_adapter(&instance, BackendPref::Auto).expect("adapter");
    let summary = AdapterSummary::from(adapter.get_info());
    // Pin exact WebGPU downlevel_defaults() ceilings (max_bind_groups=4,
    // max_uniform_buffer_binding_size=16_384, max_storage_buffers_in_vertex_stage=1).
    let mut limits = skin_test_limits();
    if let Some(cap) = max_storage_binding {
        limits.max_storage_buffer_binding_size = cap;
    }
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("skin-downlevel-test-device"),
        required_features: wgpu::Features::empty(),
        required_limits: limits,
        ..wgpu::DeviceDescriptor::default()
    }))
    .expect("restricted downlevel device");
    let renderer = Renderer::from_device(
        device.clone(),
        queue.clone(),
        summary,
        wgpu::TextureFormat::Rgba8Unorm,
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

fn make_host_target(
    device: &wgpu::Device,
    width: u32,
    height: u32,
) -> (wgpu::Texture, wgpu::TextureView) {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("skin-host-target"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
    (tex, view)
}

fn readback_host_target(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    tex: &wgpu::Texture,
    width: u32,
    height: u32,
) -> RenderedImage {
    let unpadded = width * 4;
    let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    let padded = unpadded.div_ceil(align) * align;
    let buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("skin-host-readback"),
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
    RenderedImage::new(width, height, rgba).unwrap()
}

/// Builds a closed-tube sleeve along +Y (`y ∈ [0, 2]`, radius `0.35`) with smooth
/// 2-bone weights transitioning around the elbow at `y = 1.0`.
fn build_sleeve_mesh(joint_a: u16, joint_b: u16) -> (MeshData, Vec<SkinInfluence>) {
    let rings = 12usize;
    let sides = 16usize;
    let radius = 0.35f32;
    let mut vertices = Vec::with_capacity((rings + 1) * (sides + 1));
    let mut influences = Vec::with_capacity((rings + 1) * (sides + 1));
    for r in 0..=rings {
        let v = r as f32 / rings as f32;
        let y = v * 2.0;
        let w_b = dmath::clamp((y - 0.5) / 1.0, 0.0, 1.0);
        let w_a = 1.0 - w_b;
        let inf = SkinInfluence::from_two(joint_a, w_a, joint_b, w_b).unwrap();
        for s in 0..=sides {
            let u = s as f32 / sides as f32;
            let angle = u * 2.0 * std::f32::consts::PI;
            let (sin_a, cos_a) = dmath::sin_cos(angle);
            let pos = [radius * cos_a, y, radius * sin_a];
            let norm = [cos_a, 0.0, sin_a];
            vertices.push(Vertex::new(pos, norm, [u, v]));
            influences.push(inf);
        }
    }
    let stride = (sides + 1) as u32;
    let mut indices = Vec::with_capacity(rings * sides * 6);
    for r in 0..rings as u32 {
        for s in 0..sides as u32 {
            let a = r * stride + s;
            let b = a + 1;
            let c = (r + 1) * stride + s;
            let d = c + 1;
            indices.extend_from_slice(&[a, b, d, a, d, c]);
        }
    }
    (MeshData { vertices, indices }, influences)
}

fn bent_scaled_palette() -> Vec<[f32; 16]> {
    // Bone 0: non-uniform scale; Bone 1: 90-deg elbow bend around Z at y=1.0
    // with non-uniform scale to exercise exact cofactor normal skinning.
    let m0 = Mat4::from_scale(Vec3::new(1.25, 0.95, 0.85));
    let pivot = Vec3::new(0.0, 1.0, 0.0);
    let m1 = Mat4::from_translation(pivot)
        * Mat4::from_quat(scrim_math::spatial::quat_from_rotation_z(
            -std::f32::consts::FRAC_PI_2,
        ))
        * Mat4::from_scale(Vec3::new(1.35, 0.75, 1.15))
        * Mat4::from_translation(-pivot);
    vec![m0.to_cols_array(), m1.to_cols_array()]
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

fn diff_pixel_count(a: &RenderedImage, b: &RenderedImage, thresh: u8) -> usize {
    a.rgba()
        .as_chunks::<4>()
        .0
        .iter()
        .zip(b.rgba().as_chunks::<4>().0.iter())
        .filter(|(p, q)| {
            p[0].abs_diff(q[0]) > thresh
                || p[1].abs_diff(q[1]) > thresh
                || p[2].abs_diff(q[2]) > thresh
        })
        .count()
}

fn build_sleeve_scene(
    mesh: MeshData,
    influences: Option<Vec<SkinInfluence>>,
    palette: Option<Vec<[f32; 16]>>,
    material: Material,
    post_fx: PostFxConfig,
) -> Frame {
    let mut frame = Frame {
        camera: Camera {
            eye: Vec3::new(1.2, 2.2, 4.2),
            target: Vec3::new(0.4, 0.9, 0.0),
            up: Vec3::Y,
            fov_y_deg: 46.0,
            near: 0.1,
            far: 50.0,
        },
        sun: DirectionalLight {
            direction: Vec3::new(-0.6, -1.0, -0.4).normalize(),
            color: [1.0, 0.96, 0.9],
            intensity: 3.0,
            casts_shadow: true,
            shadow_bounds: None,
            shadow_bias: None,
            shadow_cascade: None,
            light_filter: None,
        },
        environment: Environment::default(),
        post_fx,
        ..Default::default()
    };
    frame.custom_meshes.insert("sleeve".into(), mesh);
    let mut inst = Instance::new(
        1,
        "sleeve_inst",
        Primitive::Custom("sleeve".into()),
        Vec3::new(0.0, 0.2, 0.0),
        material,
    );
    if let (Some(inf), Some(pal)) = (influences, palette) {
        frame
            .skin_influences
            .insert("sleeve".into(), SkinInfluenceData::new(inf).unwrap());
        frame
            .skin_palettes
            .insert(7, SkinPaletteData::new(pal).unwrap());
        inst = inst.with_skin_palette(7);
    }
    frame.instances.push(inst);
    // Ground plane receiving the deformed shadow.
    frame.instances.push(Instance::new(
        2,
        "ground",
        Primitive::plane(4.0, 4.0),
        Vec3::ZERO,
        Material::matte(0.75, 0.75, 0.72, 0.85),
    ));
    frame
}

#[test]
fn gpu_vs_cpu_skinning_pixel_parity_surface_and_shadow() {
    let (bind_mesh, influences) = build_sleeve_mesh(0, 1);
    let palette = bent_scaled_palette();

    // CPU-skinned reference mesh.
    let mut cpu_verts = bind_mesh.vertices.clone();
    skin_vertices_into(&bind_mesh.vertices, &influences, &palette, &mut cpu_verts).unwrap();
    let cpu_mesh = MeshData {
        vertices: cpu_verts,
        indices: bind_mesh.indices.clone(),
    };

    let mat = Material {
        albedo: [0.82, 0.36, 0.24, 1.0],
        metallic: 0.15,
        roughness: 0.42,
        ..Material::default()
    };
    let cpu_frame = build_sleeve_scene(cpu_mesh, None, None, mat, PostFxConfig::default());
    let gpu_frame = build_sleeve_scene(
        bind_mesh.clone(),
        Some(influences),
        Some(palette),
        mat,
        PostFxConfig::default(),
    );
    let bind_frame = build_sleeve_scene(bind_mesh, None, None, mat, PostFxConfig::default());

    let (device, queue, mut renderer) = restricted_downlevel_renderer(160, 120, None);
    let img_cpu = renderer.render(&cpu_frame).unwrap();
    let img_gpu = renderer.render(&gpu_frame).unwrap();
    let img_bind = renderer.render(&bind_frame).unwrap();

    // Verify GPU pose actually moved noticeably from bind pose.
    assert!(
        diff_pixel_count(&img_gpu, &img_bind, 10) > 200,
        "expected bent sleeve + shadow to differ substantially from unposed bind mesh"
    );
    // Verify GPU skinning matches CPU skin_vertices_into within <= 2 LSB across surface + shadow.
    let diff = max_channel_diff(&img_cpu, &img_gpu);
    assert!(
        diff <= 2,
        "CPU vs GPU skinning max_channel_diff={diff} exceeds tolerance 2"
    );

    // Also verify render_to_view() produces exact parity.
    let (tex, view) = make_host_target(&device, 160, 120);
    renderer
        .render_to_view(&gpu_frame, &view, 160, 120)
        .unwrap();
    let img_view = readback_host_target(&device, &queue, &tex, 160, 120);
    assert_eq!(
        max_channel_diff(&img_gpu, &img_view),
        0,
        "render_to_view must match render() bit-for-bit on Rgba8Unorm"
    );
}

#[test]
fn gpu_skinned_alpha_cutout_shadow_matches_cpu() {
    // Rigged horizontal quad above a white floor with a 4x4 checkerboard alpha texture.
    let bind_mesh = MeshData {
        vertices: vec![
            Vertex::new([-0.8, 1.2, -0.8], [0.0, 1.0, 0.0], [0.0, 0.0]),
            Vertex::new([0.8, 1.2, -0.8], [0.0, 1.0, 0.0], [1.0, 0.0]),
            Vertex::new([0.8, 1.2, 0.8], [0.0, 1.0, 0.0], [1.0, 1.0]),
            Vertex::new([-0.8, 1.2, 0.8], [0.0, 1.0, 0.0], [0.0, 1.0]),
        ],
        indices: vec![0, 2, 1, 0, 3, 2],
    };
    let influences = vec![SkinInfluence::rigid(0); 4];
    let palette = vec![
        (Mat4::from_translation(Vec3::new(0.6, 0.0, 0.0))
            * Mat4::from_quat(scrim_math::spatial::quat_from_rotation_y(0.45)))
        .to_cols_array(),
    ];
    let mut cpu_verts = bind_mesh.vertices.clone();
    skin_vertices_into(&bind_mesh.vertices, &influences, &palette, &mut cpu_verts).unwrap();
    let cpu_mesh = MeshData {
        vertices: cpu_verts,
        indices: bind_mesh.indices.clone(),
    };

    // 4x4 checkerboard texture with opaque / fully transparent cells.
    let mut rgba = Vec::with_capacity(4 * 4 * 4);
    for y in 0..4 {
        for x in 0..4 {
            let opaque = (x + y) % 2 == 0;
            rgba.extend_from_slice(if opaque {
                &[210, 80, 60, 255]
            } else {
                &[210, 80, 60, 0]
            });
        }
    }
    let tex_data = TextureData::from_rgba_srgb(4, 4, rgba).unwrap();
    let cutout_mat = Material {
        base_color_texture: Some(1),
        alpha_cutoff: Some(0.5),
        ..Material::default()
    };

    let build = |mesh: MeshData, skinned: bool| {
        let mut f = Frame {
            camera: Camera {
                eye: Vec3::new(0.4, 3.8, 3.2),
                target: Vec3::new(0.4, 0.2, 0.0),
                up: Vec3::Y,
                fov_y_deg: 50.0,
                near: 0.1,
                far: 40.0,
            },
            sun: DirectionalLight {
                direction: Vec3::new(0.0, -1.0, -0.15).normalize(),
                color: [1.0, 1.0, 1.0],
                intensity: 3.2,
                casts_shadow: true,
                shadow_bounds: None,
                shadow_bias: None,
                shadow_cascade: None,
                light_filter: None,
            },
            ..Default::default()
        };
        f.textures.insert(1, tex_data.clone());
        f.custom_meshes.insert("canopy".into(), mesh);
        let mut inst = Instance::new(
            1,
            "canopy",
            Primitive::Custom("canopy".into()),
            Vec3::ZERO,
            cutout_mat,
        );
        if skinned {
            f.skin_influences.insert(
                "canopy".into(),
                SkinInfluenceData::new(influences.clone()).unwrap(),
            );
            f.skin_palettes
                .insert(1, SkinPaletteData::new(palette.clone()).unwrap());
            inst = inst.with_skin_palette(1);
        }
        f.instances.push(inst);
        f.instances.push(Instance::new(
            2,
            "floor",
            Primitive::plane(4.0, 4.0),
            Vec3::ZERO,
            Material::matte(0.85, 0.85, 0.85, 0.9),
        ));
        f
    };

    let mut renderer = test_renderer(128, 128);
    let img_cpu = renderer.render(&build(cpu_mesh, false)).unwrap();
    let img_gpu = renderer.render(&build(bind_mesh, true)).unwrap();
    let diff = max_channel_diff(&img_cpu, &img_gpu);
    assert!(
        diff <= 2,
        "alpha-cutout skinned shadow CPU vs GPU max_channel_diff={diff} exceeds tolerance 2"
    );
}

#[test]
fn gpu_skinned_hdr_bloom_translucent_and_multiview() {
    let (bind_mesh, influences) = build_sleeve_mesh(0, 1);
    let palette = bent_scaled_palette();
    let mut cpu_verts = bind_mesh.vertices.clone();
    skin_vertices_into(&bind_mesh.vertices, &influences, &palette, &mut cpu_verts).unwrap();
    let cpu_mesh = MeshData {
        vertices: cpu_verts,
        indices: bind_mesh.indices.clone(),
    };

    let mut renderer = test_renderer(128, 96);
    if !renderer.hdr_supported() {
        return;
    }

    let hdr_cfg = PostFxConfig {
        hdr_pipeline: true,
        tonemap: TonemapMode::Aces,
        bloom: BloomConfig {
            enabled: true,
            threshold: 0.9,
            intensity: 0.35,
            ..BloomConfig::default()
        },
        ..PostFxConfig::default()
    };

    let build_hdr = |mesh: MeshData, skinned: bool| {
        let mut f = Frame {
            camera: Camera {
                eye: Vec3::new(1.4, 2.0, 4.4),
                target: Vec3::new(0.4, 0.9, 0.0),
                up: Vec3::Y,
                fov_y_deg: 46.0,
                near: 0.1,
                far: 50.0,
            },
            post_fx: hdr_cfg,
            ..Default::default()
        };
        f.custom_meshes.insert("sleeve".into(), mesh);
        if skinned {
            f.skin_influences.insert(
                "sleeve".into(),
                SkinInfluenceData::new(influences.clone()).unwrap(),
            );
            f.skin_palettes
                .insert(3, SkinPaletteData::new(palette.clone()).unwrap());
        }
        // 1) Emissive opaque skinned sleeve
        let mut opaque_inst = Instance::new(
            10,
            "emissive_sleeve",
            Primitive::Custom("sleeve".into()),
            Vec3::new(-0.5, 0.2, 0.0),
            Material {
                albedo: [0.3, 0.6, 1.0, 1.0],
                emissive: [2.2, 1.1, 0.4],
                ..Material::default()
            },
        );
        // 2) Translucent skinned sleeve in front
        let mut trans_inst = Instance::new(
            11,
            "glass_sleeve",
            Primitive::Custom("sleeve".into()),
            Vec3::new(0.5, 0.2, 0.8),
            Material {
                albedo: [0.2, 0.9, 0.6, 0.45],
                roughness: 0.2,
                ..Material::default()
            },
        );
        if skinned {
            opaque_inst = opaque_inst.with_skin_palette(3);
            trans_inst = trans_inst.with_skin_palette(3);
        }
        f.instances.push(opaque_inst);
        f.instances.push(trans_inst);
        f.instances.push(Instance::new(
            12,
            "ground",
            Primitive::plane(4.0, 4.0),
            Vec3::ZERO,
            Material::matte(0.5, 0.5, 0.55, 0.85),
        ));
        f
    };

    let cpu_frame = build_hdr(cpu_mesh, false);
    let gpu_frame = build_hdr(bind_mesh, true);
    let img_cpu = renderer.render(&cpu_frame).unwrap();
    let img_gpu = renderer.render(&gpu_frame).unwrap();
    let diff = max_channel_diff(&img_cpu, &img_gpu);
    assert!(
        diff <= 2,
        "HDR + bloom + translucent CPU vs GPU max_channel_diff={diff} exceeds tolerance 2"
    );

    // 2-camera MultiviewCapture executes shadow pass once and skin palette upload once.
    renderer.passes = PassCounts::default();
    let mv_cfg = MultiviewConfig {
        selection: InstanceSelection::IdRange(10..=12),
        isolate: false,
        views: vec![
            ViewSpec {
                name: "front".into(),
                camera: ViewCamera::Absolute(gpu_frame.camera.clone()),
            },
            ViewSpec {
                name: "side".into(),
                camera: ViewCamera::Absolute(Camera {
                    eye: Vec3::new(4.2, 2.0, 0.4),
                    target: Vec3::new(0.0, 0.9, 0.0),
                    up: Vec3::Y,
                    fov_y_deg: 46.0,
                    near: 0.1,
                    far: 50.0,
                }),
            },
        ],
        max_ticks: 2,
        width: 128,
        height: 96,
        cols: 2,
        pad: 2,
    };
    let mut capture = MultiviewCapture::new(mv_cfg).unwrap();
    capture.capture_frame(&mut renderer, &gpu_frame).unwrap();
    let out = capture.finish().unwrap();
    assert_eq!(out.images.len(), 2);
    assert_eq!(renderer.passes.shadows, 1);
    assert_eq!(renderer.passes.skin_uploads, 1);
    assert_eq!(renderer.passes.views, 2);
}

#[test]
fn contiguous_instancing_coalesces_runs_without_reordering() {
    let mut renderer = test_renderer(96, 96);

    // 1) 8 contiguous identical cubes -> 1 shadow draw, 1 main draw.
    let mut f_same = Frame::default();
    for i in 0..8u64 {
        f_same.instances.push(Instance::new(
            i + 1,
            format!("c{i}"),
            Primitive::cube(0.25, 0.25, 0.25),
            Vec3::new((i as f32 - 3.5) * 0.8, 0.5, 0.0),
            Material::matte(0.2 + 0.08 * i as f32, 0.5, 0.6, 0.7),
        ));
    }
    renderer.passes = PassCounts::default();
    renderer.render(&f_same).unwrap();
    assert_eq!(renderer.passes.shadow_draws, 1);
    assert_eq!(renderer.passes.main_draws, 1);

    // 2) Interleaved material textures [A, B, A, B] break main runs (4 draws, zero reordering)
    //    while solid shadows still coalesce into 1 draw.
    let tex_a = TextureData::from_rgba_srgb(2, 2, [255, 0, 0, 255].repeat(4)).unwrap();
    let tex_b = TextureData::from_rgba_srgb(2, 2, [0, 255, 0, 255].repeat(4)).unwrap();
    let mut f_interleaved = Frame::default();
    f_interleaved.textures.insert(1, tex_a);
    f_interleaved.textures.insert(2, tex_b);
    for i in 0..4u64 {
        let mat = Material {
            base_color_texture: Some(if i % 2 == 0 { 1 } else { 2 }),
            ..Material::default()
        };
        f_interleaved.instances.push(Instance::new(
            i + 1,
            format!("t{i}"),
            Primitive::cube(0.25, 0.25, 0.25),
            Vec3::new((i as f32 - 1.5) * 1.1, 0.5, 0.0),
            mat,
        ));
    }
    renderer.passes = PassCounts::default();
    renderer.render(&f_interleaved).unwrap();
    assert_eq!(renderer.passes.shadow_draws, 1);
    assert_eq!(renderer.passes.main_draws, 4);

    // 3) 4 contiguous skinned instances sharing 1 palette -> 1 shadow draw, 1 main draw;
    //    2 with palette 1 + 2 with palette 2 -> 2 shadow draws, 2 main draws.
    let (sleeve, inf) = build_sleeve_mesh(0, 1);
    let pal1 = bent_scaled_palette();
    let pal2 = vec![
        Mat4::IDENTITY.to_cols_array(),
        Mat4::from_translation(Vec3::new(0.0, 0.4, 0.0)).to_cols_array(),
    ];
    let mut f_skin_one = Frame::default();
    f_skin_one
        .custom_meshes
        .insert("sleeve".into(), sleeve.clone());
    f_skin_one.skin_influences.insert(
        "sleeve".into(),
        SkinInfluenceData::new(inf.clone()).unwrap(),
    );
    f_skin_one
        .skin_palettes
        .insert(1, SkinPaletteData::new(pal1.clone()).unwrap());
    f_skin_one
        .skin_palettes
        .insert(2, SkinPaletteData::new(pal2).unwrap());
    for i in 0..4u64 {
        f_skin_one.instances.push(
            Instance::new(
                i + 1,
                format!("s{i}"),
                Primitive::Custom("sleeve".into()),
                Vec3::new((i as f32 - 1.5) * 1.5, 0.0, 0.0),
                Material::matte(0.7, 0.4, 0.3, 0.6),
            )
            .with_skin_palette(1),
        );
    }
    renderer.passes = PassCounts::default();
    renderer.render(&f_skin_one).unwrap();
    assert_eq!(renderer.passes.skin_uploads, 1);
    assert_eq!(renderer.passes.shadow_draws, 1);
    assert_eq!(renderer.passes.main_draws, 1);

    let mut f_skin_two = f_skin_one;
    f_skin_two.instances[2].skin_palette = Some(2);
    f_skin_two.instances[3].skin_palette = Some(2);
    renderer.passes = PassCounts::default();
    renderer.render(&f_skin_two).unwrap();
    assert_eq!(renderer.passes.skin_uploads, 1);
    assert_eq!(renderer.passes.shadow_draws, 2);
    assert_eq!(renderer.passes.main_draws, 2);
}

#[test]
fn downlevel_256_bones_multi_palette_and_atomic_rejection() {
    // 1) Full 256-bone rig (referencing bone 0 and bone 255) + 3 packed palettes in one UBO
    //    on an exact downlevel_defaults() device (`max_uniform_buffer_binding_size = 16_384`).
    let (bind_mesh, influences_256) = build_sleeve_mesh(0, (MAX_SKIN_BONES - 1) as u16);
    let two_bone = bent_scaled_palette();
    let mut pal_256 = vec![Mat4::IDENTITY.to_cols_array(); MAX_SKIN_BONES];
    pal_256[0] = two_bone[0];
    pal_256[MAX_SKIN_BONES - 1] = two_bone[1];

    let mut cpu_verts = bind_mesh.vertices.clone();
    skin_vertices_into(
        &bind_mesh.vertices,
        &influences_256,
        &pal_256,
        &mut cpu_verts,
    )
    .unwrap();
    let cpu_mesh = MeshData {
        vertices: cpu_verts,
        indices: bind_mesh.indices.clone(),
    };

    let (_, _, mut renderer) = restricted_downlevel_renderer(128, 96, None);
    let mat = Material::matte(0.4, 0.7, 0.85, 0.5);
    let cpu_frame = build_sleeve_scene(cpu_mesh, None, None, mat, PostFxConfig::default());
    let gpu_frame = build_sleeve_scene(
        bind_mesh,
        Some(influences_256),
        Some(pal_256),
        mat,
        PostFxConfig::default(),
    );
    let img_cpu = renderer.render(&cpu_frame).unwrap();
    let img_gpu = renderer.render(&gpu_frame).unwrap();
    let diff = max_channel_diff(&img_cpu, &img_gpu);
    assert!(
        diff <= 2,
        "256-bone downlevel skinning CPU vs GPU max_channel_diff={diff} exceeds tolerance 2"
    );

    // Render frame referencing ALL 3 palettes simultaneously so total_bytes > 16_384
    // while the dynamic UBO binding window stays pinned to exactly 16_384 bytes.
    let mut multi_pal = gpu_frame.clone();
    multi_pal.skin_palettes.insert(
        1,
        SkinPaletteData::new(vec![Mat4::IDENTITY.to_cols_array(); MAX_SKIN_BONES]).unwrap(),
    );
    multi_pal.skin_palettes.insert(
        2,
        SkinPaletteData::new(vec![Mat4::IDENTITY.to_cols_array(); MAX_SKIN_BONES]).unwrap(),
    );
    multi_pal.instances.push(
        Instance::new(
            10,
            "pal1_ref",
            Primitive::Custom("sleeve".into()),
            Vec3::new(-2.0, 0.2, 0.0),
            Material::matte(0.8, 0.8, 0.2, 0.6),
        )
        .with_skin_palette(1),
    );
    multi_pal.instances.push(
        Instance::new(
            11,
            "pal2_ref",
            Primitive::Custom("sleeve".into()),
            Vec3::new(2.0, 0.2, 0.0),
            Material::matte(0.2, 0.8, 0.8, 0.6),
        )
        .with_skin_palette(2),
    );
    renderer.render(&multi_pal).unwrap();

    // 2) Atomic rejection: cap max_storage_buffer_binding_size to 2 instances so submitting
    //    the 4-instance skinned frame fails BEFORE mutating caches or creating skin pipelines.
    let cap_2_instances = (size_of::<InstanceGpu>() * 2) as u64;
    let (_, _, mut tight_renderer) = restricted_downlevel_renderer(64, 64, Some(cap_2_instances));
    let mut warm = Frame::default();
    warm.instances.push(Instance::new(
        1,
        "cube",
        Primitive::cube(0.5, 0.5, 0.5),
        Vec3::ZERO,
        Material::default(),
    ));
    tight_renderer.render(&warm).unwrap();
    let cached_before = tight_renderer.cached_primitive_count();
    let uploads_before = tight_renderer.passes.skin_uploads;

    let err = tight_renderer.render(&multi_pal).unwrap_err();
    assert_eq!(err.code, "E-RENDER");
    assert!(
        tight_renderer.skin.is_none(),
        "rejected skinned frame must not lazily initialize SkinState"
    );
    assert_eq!(
        tight_renderer.cached_primitive_count(),
        cached_before,
        "rejected frame must not mutate primitive_cache"
    );
    assert_eq!(
        tight_renderer.passes.skin_uploads, uploads_before,
        "rejected frame must not increment skin_uploads"
    );

    // 3) Direct SkinUploadPlan::build device-limit check: a device capped to max_buffer_size=20_000
    //    cleanly rejects packing 3 × 16 KiB palettes (49_152 bytes) with E-RENDER.
    let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
    desc.backends = wgpu::Backends::PRIMARY;
    let inst = wgpu::Instance::new(desc);
    let adapter = request_adapter(&inst, BackendPref::Auto).expect("adapter");
    let mut tiny_limits = skin_test_limits();
    tiny_limits.max_buffer_size = 20_000;
    let (tiny_dev, _) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("skin-tiny-buf-device"),
        required_features: wgpu::Features::empty(),
        required_limits: tiny_limits,
        ..wgpu::DeviceDescriptor::default()
    }))
    .expect("tiny_dev");
    let plan_err = skin::SkinUploadPlan::build(&tiny_dev, &multi_pal, &multi_pal.instances)
        .err()
        .expect("3 palettes must exceed 20_000 max_buffer_size");
    assert_eq!(plan_err.code, "E-RENDER");
    assert!(plan_err.message.contains("max_buffer_size"), "{plan_err}");

    // 4) Exercise every remaining SkinUploadPlan::build device-limit rejection guard
    //    (max_uniform_buffer_binding_size, max_bind_groups, max_dynamic_uniform_buffers,
    //     max_uniform_buffers_per_shader_stage, max_vertex_buffers, max_vertex_attributes).
    type LimitCase = (&'static str, fn(&mut wgpu::Limits));
    let limit_cases: [LimitCase; 6] = [
        ("max_uniform_buffer_binding_size", |l| {
            l.max_uniform_buffer_binding_size = 8_192;
        }),
        ("max_bind_groups", |l| {
            l.max_bind_groups = 3;
        }),
        ("max_dynamic_uniform_buffers_per_pipeline_layout", |l| {
            l.max_dynamic_uniform_buffers_per_pipeline_layout = 0;
        }),
        ("max_uniform_buffers_per_shader_stage", |l| {
            l.max_uniform_buffers_per_shader_stage = 1;
        }),
        ("max_vertex_buffers", |l| {
            l.max_vertex_buffers = 1;
        }),
        ("max_vertex_attributes", |l| {
            l.max_vertex_attributes = 4;
        }),
    ];
    let mut tested_limits = 0usize;
    for (name, tweak) in limit_cases {
        let mut lim = skin_test_limits();
        tweak(&mut lim);
        if let Ok((dev, _)) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some(name),
            required_features: wgpu::Features::empty(),
            required_limits: lim,
            ..wgpu::DeviceDescriptor::default()
        })) {
            tested_limits += 1;
            let err = skin::SkinUploadPlan::build(&dev, &multi_pal, &multi_pal.instances)
                .err()
                .unwrap_or_else(|| panic!("expected SkinUploadPlan::build to reject {name}"));
            assert_eq!(err.code, "E-RENDER", "{name}: {err}");
            assert!(
                err.message.contains(name),
                "expected error for {name} to mention field name, got: {}",
                err.message
            );
        }
    }
    assert_eq!(
        tested_limits, 6,
        "expected all 6 lowered-limit devices to construct and be rejected by SkinUploadPlan::build"
    );
}

#[test]
fn masked_shadow_and_translucent_run_coalescing_preserve_order() {
    let mut renderer = test_renderer(96, 96);
    let tex_a = TextureData::from_rgba_srgb(2, 2, [220, 60, 40, 255].repeat(4)).unwrap();
    let tex_b = TextureData::from_rgba_srgb(2, 2, [40, 220, 60, 255].repeat(4)).unwrap();

    // 1) Alpha-masked shadow coalescing: 4 contiguous masked cubes with same texture -> 1 shadow, 1 main;
    //    alternating [A, B, A, B] -> 4 shadow, 4 main (never reordered).
    let mut f_masked_same = Frame::default();
    f_masked_same.textures.insert(1, tex_a.clone());
    f_masked_same.textures.insert(2, tex_b.clone());
    for i in 0..4u64 {
        let mat = Material {
            base_color_texture: Some(1),
            alpha_cutoff: Some(0.5),
            ..Material::default()
        };
        f_masked_same.instances.push(Instance::new(
            i + 1,
            format!("m{i}"),
            Primitive::cube(0.25, 0.25, 0.25),
            Vec3::new((i as f32 - 1.5) * 0.9, 0.5, 0.0),
            mat,
        ));
    }
    renderer.passes = PassCounts::default();
    renderer.render(&f_masked_same).unwrap();
    assert_eq!(renderer.passes.shadow_draws, 1);
    assert_eq!(renderer.passes.main_draws, 1);

    let mut f_masked_alt = f_masked_same;
    for (i, inst) in f_masked_alt.instances.iter_mut().enumerate() {
        inst.material.base_color_texture = Some(if i % 2 == 0 { 1 } else { 2 });
    }
    renderer.passes = PassCounts::default();
    renderer.render(&f_masked_alt).unwrap();
    assert_eq!(renderer.passes.shadow_draws, 4);
    assert_eq!(renderer.passes.main_draws, 4);

    // 2) Translucent run coalescing:
    //    (a) 4 contiguous equal-distance translucent cubes -> sorted order stays [0, 1, 2, 3] -> 1 draw.
    //    (b) 4 translucent cubes closer-to-farther along Z -> back-to-front sort reverses order
    //        to [3, 2, 1, 0], so `next.idx != end` breaks runs into 4 draws preserving exact order.
    let trans_mat = Material {
        albedo: [0.3, 0.7, 0.9, 0.45],
        ..Material::default()
    };
    let mut f_trans_eq = Frame {
        camera: Camera {
            eye: Vec3::new(0.0, 0.5, 8.0),
            target: Vec3::new(0.0, 0.5, 0.0),
            up: Vec3::Y,
            fov_y_deg: 50.0,
            near: 0.1,
            far: 40.0,
        },
        ..Default::default()
    };
    for i in 0..4u64 {
        // Identical position guarantees bit-equal squared distance so tie-break preserves [0..4].
        f_trans_eq.instances.push(Instance::new(
            i + 1,
            format!("teq{i}"),
            Primitive::cube(0.25, 0.25, 0.25),
            Vec3::new(0.0, 0.5, 0.0),
            trans_mat,
        ));
    }
    renderer.passes = PassCounts::default();
    renderer.render(&f_trans_eq).unwrap();
    assert_eq!(renderer.passes.shadow_draws, 0);
    assert_eq!(renderer.passes.main_draws, 1);

    let mut f_trans_rev = f_trans_eq;
    for (i, inst) in f_trans_rev.instances.iter_mut().enumerate() {
        // idx 0 is closest (z = 3), idx 3 is farthest (z = 0) -> sorted order is [3, 2, 1, 0].
        inst.position = Vec3::new(0.0, 0.5, 3.0 - i as f32);
    }
    renderer.passes = PassCounts::default();
    renderer.render(&f_trans_rev).unwrap();
    assert_eq!(renderer.passes.main_draws, 4);
}

#[test]
fn mixed_static_and_skinned_instances_sharing_custom_mesh_and_isolated_multiview() {
    let (bind_mesh, influences) = build_sleeve_mesh(0, 1);
    let pal1 = bent_scaled_palette();
    let pal2 = vec![
        Mat4::from_translation(Vec3::new(0.0, 0.3, 0.0)).to_cols_array(),
        (Mat4::from_translation(Vec3::new(0.0, 1.3, 0.0))
            * Mat4::from_quat(scrim_math::spatial::quat_from_rotation_z(0.6))
            * Mat4::from_translation(Vec3::new(0.0, -1.0, 0.0)))
        .to_cols_array(),
    ];

    let mut cpu_verts1 = bind_mesh.vertices.clone();
    skin_vertices_into(&bind_mesh.vertices, &influences, &pal1, &mut cpu_verts1).unwrap();
    let cpu_mesh1 = MeshData {
        vertices: cpu_verts1,
        indices: bind_mesh.indices.clone(),
    };

    let cam = Camera {
        eye: Vec3::new(0.0, 2.0, 6.2),
        target: Vec3::new(0.0, 0.9, 0.0),
        up: Vec3::Y,
        fov_y_deg: 48.0,
        near: 0.1,
        far: 50.0,
    };
    let mat_a = Material::matte(0.8, 0.35, 0.25, 0.45);
    let mat_b = Material::matte(0.25, 0.7, 0.85, 0.4);

    // 1) Mixed [static("sleeve"), skinned("sleeve", pal=1), static("sleeve")] sharing ONE custom mesh!
    let mut gpu_mixed = Frame {
        camera: cam.clone(),
        ..Default::default()
    };
    gpu_mixed
        .custom_meshes
        .insert("sleeve".into(), bind_mesh.clone());
    gpu_mixed.skin_influences.insert(
        "sleeve".into(),
        SkinInfluenceData::new(influences.clone()).unwrap(),
    );
    gpu_mixed
        .skin_palettes
        .insert(1, SkinPaletteData::new(pal1.clone()).unwrap());
    gpu_mixed.instances.push(Instance::new(
        1,
        "left_static",
        Primitive::Custom("sleeve".into()),
        Vec3::new(-1.8, 0.1, 0.0),
        mat_a,
    ));
    gpu_mixed.instances.push(
        Instance::new(
            2,
            "mid_skinned",
            Primitive::Custom("sleeve".into()),
            Vec3::new(0.0, 0.1, 0.0),
            mat_b,
        )
        .with_skin_palette(1),
    );
    gpu_mixed.instances.push(Instance::new(
        3,
        "right_static",
        Primitive::Custom("sleeve".into()),
        Vec3::new(1.8, 0.1, 0.0),
        mat_a,
    ));
    gpu_mixed.instances.push(Instance::new(
        4,
        "ground",
        Primitive::plane(6.0, 6.0),
        Vec3::ZERO,
        Material::matte(0.7, 0.7, 0.7, 0.85),
    ));

    // CPU reference with bind mesh for left/right and cpu_mesh1 for middle.
    let mut cpu_mixed = Frame {
        camera: cam.clone(),
        ..Default::default()
    };
    cpu_mixed
        .custom_meshes
        .insert("sleeve_bind".into(), bind_mesh.clone());
    cpu_mixed
        .custom_meshes
        .insert("sleeve_cpu1".into(), cpu_mesh1);
    cpu_mixed.instances.push(Instance::new(
        1,
        "left_static",
        Primitive::Custom("sleeve_bind".into()),
        Vec3::new(-1.8, 0.1, 0.0),
        mat_a,
    ));
    cpu_mixed.instances.push(Instance::new(
        2,
        "mid_skinned",
        Primitive::Custom("sleeve_cpu1".into()),
        Vec3::new(0.0, 0.1, 0.0),
        mat_b,
    ));
    cpu_mixed.instances.push(Instance::new(
        3,
        "right_static",
        Primitive::Custom("sleeve_bind".into()),
        Vec3::new(1.8, 0.1, 0.0),
        mat_a,
    ));
    cpu_mixed.instances.push(Instance::new(
        4,
        "ground",
        Primitive::plane(6.0, 6.0),
        Vec3::ZERO,
        Material::matte(0.7, 0.7, 0.7, 0.85),
    ));

    let mut renderer = test_renderer(160, 120);
    let img_gpu = renderer.render(&gpu_mixed).unwrap();
    let img_cpu = renderer.render(&cpu_mixed).unwrap();
    let diff = max_channel_diff(&img_gpu, &img_cpu);
    assert!(
        diff <= 2,
        "mixed static+skinned shared custom mesh CPU vs GPU max_channel_diff={diff} exceeds tolerance 2"
    );

    // 2) MultiviewCapture with `isolate: true` selecting only instance 10 (palette 1) out of
    //    two skinned instances (palettes 1 & 2) must match standalone render of instance 10 bit-for-bit!
    let mut two_rigs = Frame {
        camera: cam.clone(),
        ..Default::default()
    };
    two_rigs
        .custom_meshes
        .insert("sleeve".into(), bind_mesh.clone());
    two_rigs.skin_influences.insert(
        "sleeve".into(),
        SkinInfluenceData::new(influences.clone()).unwrap(),
    );
    two_rigs
        .skin_palettes
        .insert(1, SkinPaletteData::new(pal1.clone()).unwrap());
    two_rigs
        .skin_palettes
        .insert(2, SkinPaletteData::new(pal2).unwrap());
    two_rigs.instances.push(
        Instance::new(
            10,
            "rig_one",
            Primitive::Custom("sleeve".into()),
            Vec3::new(-0.8, 0.1, 0.0),
            mat_a,
        )
        .with_skin_palette(1),
    );
    two_rigs.instances.push(
        Instance::new(
            20,
            "rig_two",
            Primitive::Custom("sleeve".into()),
            Vec3::new(0.8, 0.1, 0.0),
            mat_b,
        )
        .with_skin_palette(2),
    );

    // Standalone frame containing only instance 10 (and only palette 1).
    let mut standalone = Frame {
        camera: cam.clone(),
        ..Default::default()
    };
    standalone.custom_meshes.insert("sleeve".into(), bind_mesh);
    standalone
        .skin_influences
        .insert("sleeve".into(), SkinInfluenceData::new(influences).unwrap());
    standalone
        .skin_palettes
        .insert(1, SkinPaletteData::new(pal1).unwrap());
    standalone.instances.push(two_rigs.instances[0].clone());

    let img_standalone = renderer.render(&standalone).unwrap();
    renderer.passes = PassCounts::default();
    let mv_cfg = MultiviewConfig {
        selection: InstanceSelection::Ids(vec![10]),
        isolate: true,
        views: vec![ViewSpec {
            name: "iso".into(),
            camera: ViewCamera::Absolute(cam),
        }],
        max_ticks: 1,
        width: 160,
        height: 120,
        cols: 1,
        pad: 0,
    };
    let mut cap = MultiviewCapture::new(mv_cfg).unwrap();
    cap.capture_frame(&mut renderer, &two_rigs).unwrap();
    let out = cap.finish().unwrap();
    assert_eq!(out.images.len(), 1);
    assert_eq!(renderer.passes.skin_uploads, 1);
    assert_eq!(
        max_channel_diff(&out.images[0], &img_standalone),
        0,
        "isolated MultiviewCapture of skinned instance must match standalone render bit-for-bit"
    );
}

#[test]
fn prepared_frame_shares_pose_bounds_across_all_consumers() {
    let (mesh, influences) = build_sleeve_mesh(0, 1);
    let mut frame = build_sleeve_scene(
        mesh,
        Some(influences),
        Some(bent_scaled_palette()),
        Material::default(),
        PostFxConfig::default(),
    );
    frame.skin_palettes.insert(
        8,
        SkinPaletteData::new(vec![Mat4::IDENTITY.to_cols_array(); 2]).unwrap(),
    );
    // 6 copies of one mesh, two palettes plus the bind pose. Do not
    // confuse the bounds of the two palettes, their transforms or IDs.
    frame.instances[0].position.x = -1.;
    for (i, key) in [Some(8), None, Some(7), Some(8), None]
        .into_iter()
        .enumerate()
    {
        let mut inst = frame.instances[0].clone();
        inst.id = 3 + i as u64;
        inst.skin_palette = key;
        inst.position.x += (i + 1) as f32 * 0.5;
        frame.instances.push(inst);
    }

    let (device, queue, mut renderer) = restricted_downlevel_renderer(160, 120, None);
    let expected = renderer.render(&frame).unwrap();
    let (tex, view) = make_host_target(&device, 160, 120);
    let hash = frame.ir_hash().unwrap();
    let bounds = frame.scene_aabb().unwrap();
    let projected = frame.project_instances(160, 120).unwrap();
    let inspect = frame.to_inspect_json(160, 120).unwrap();
    for (instance, projection) in frame.instances.iter().zip(&projected) {
        assert_eq!(
            projection.world_aabb,
            frame.instance_world_aabb(instance).unwrap()
        );
    }
    let stream = &frame.skin_influences["sleeve"];
    let mut walks = 0;
    let (prepared, image) = stream.count_walks(&mut walks, || {
        let prepared = PreparedFrame::prepare(&frame).unwrap();
        assert!(std::ptr::eq(prepared.frame(), &frame));
        assert_eq!(prepared.ir_hash(), hash);
        assert_eq!(prepared.scene_aabb().unwrap(), bounds);
        assert_eq!(prepared.project_instances(160, 120).unwrap(), projected);
        assert_eq!(prepared.to_inspect_json(160, 120).unwrap(), inspect);
        let image = renderer.render_prepared(&prepared).unwrap();
        assert_eq!(max_channel_diff(&expected, &image), 0);
        renderer
            .render_to_view_prepared(&prepared, &view, 160, 120)
            .unwrap();
        let live = readback_host_target(&device, &queue, &tex, 160, 120);
        assert_eq!(max_channel_diff(&expected, &live), 0);
        assert!(
            renderer
                .render_to_view_prepared(&prepared, &view, 161, 120)
                .is_err()
        );
        (prepared, image)
    });
    assert_eq!(walks, 2);

    let mut capture = MultiviewCapture::new(MultiviewConfig {
        selection: InstanceSelection::Ids(vec![1, 3]),
        isolate: true,
        views: ["left", "right"]
            .into_iter()
            .map(|label| ViewSpec {
                name: label.into(),
                camera: ViewCamera::Absolute(Camera {
                    eye: Vec3::new(if label == "left" { -1.2 } else { 1.2 }, 2.2, 4.2),
                    ..frame.camera.clone()
                }),
            })
            .collect(),
        max_ticks: 1,
        width: 160,
        height: 120,
        cols: 2,
        pad: 0,
    })
    .unwrap();
    let mut walks = 0;
    stream.count_walks(&mut walks, || {
        capture.capture_frame(&mut renderer, &frame).unwrap()
    });
    assert_eq!(walks, 2);
    assert_eq!(capture.finish().unwrap().images.len(), 2);

    // A second frame reuses names, IDs, mesh bytes and the renderer. Only
    // one palette's matrices change. Repeating preparation must see them.
    let mut next = frame.clone();
    next.skin_palettes
        .insert(7, frame.skin_palettes[&8].clone());
    let after = PreparedFrame::prepare(&next).unwrap();
    let again = after.project_instances(160, 120).unwrap();
    assert_ne!(after.ir_hash(), prepared.ir_hash());
    for (i, inst) in next.instances.iter().enumerate() {
        assert_eq!(
            again[i].world_aabb != projected[i].world_aabb,
            inst.skin_palette == Some(7)
        );
    }
    let changed = renderer.render_prepared(&after).unwrap();
    assert!(diff_pixel_count(&image, &changed, 10) > 50);
    assert_eq!(
        max_channel_diff(&image, &renderer.render_prepared(&prepared).unwrap()),
        0
    );
}
