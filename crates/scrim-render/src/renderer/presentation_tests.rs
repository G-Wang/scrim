//! Exercise a presenter's GPU path on headless CI with no surface or display.
use super::*;
use crate::ir::{Instance, Material};
use wgpu::TextureFormat::{Bgra8Unorm, Bgra8UnormSrgb, Depth32Float, Rgba8Unorm, Rgba8UnormSrgb};

#[test]
fn host_targets_resize_without_changing_capture_or_cache() {
    let cfg = RenderConfig {
        width: 80,
        height: 56,
        shadow_size: MIN_SHADOW_SIZE,
        backend: if cfg!(target_os = "macos") {
            BackendPref::Auto
        } else {
            BackendPref::Software
        },
    };
    let mut base = Renderer::new(cfg).unwrap();
    let mut frame = Frame::default();
    frame.instances.push(Instance::new(
        1,
        "red cube",
        Primitive::Cube {
            half_extents: Vec3::splat(2.0),
        },
        Vec3::Y,
        Material::matte_srgb(0.94, 0.24, 0.1, 0.8),
    ));
    let baseline = base.render(&frame).unwrap();
    let mut other = Renderer::new(cfg).unwrap();
    expect_render_error(
        Renderer::from_device(
            base.device.clone(),
            other.queue.clone(),
            base.adapter_summary.clone(),
            Rgba8Unorm,
            cfg,
        ),
        "another device",
    );
    expect_render_error(
        other.render_to_view(&frame, &base.color_view, cfg.width, cfg.height),
        "another device",
    );
    let mut wrong_info = base.adapter_summary.clone();
    wrong_info.name.push('!');
    expect_render_error(
        Renderer::from_device(
            base.device.clone(),
            base.queue.clone(),
            wrong_info,
            Rgba8Unorm,
            cfg,
        ),
        "adapter summary",
    );
    let create = |format| {
        Renderer::from_device(
            base.device.clone(),
            base.queue.clone(),
            base.adapter_summary.clone(),
            format,
            cfg,
        )
    };
    expect_render_error(create(Depth32Float), "Bgra8UnormSrgb");

    for format in [Rgba8Unorm, Bgra8Unorm, Rgba8UnormSrgb, Bgra8UnormSrgb] {
        let mut renderer = create(format).unwrap();
        let view = |width, height, format, usage| {
            base.device
                .create_texture(&wgpu::TextureDescriptor {
                    label: None,
                    size: wgpu::Extent3d {
                        width,
                        height,
                        depth_or_array_layers: 1,
                    },
                    dimension: wgpu::TextureDimension::D2,
                    mip_level_count: 1,
                    sample_count: 1,
                    format,
                    usage,
                    view_formats: &[],
                    texture_binding_view_dimension: None,
                })
                .create_view(&Default::default())
        };
        let usage = wgpu::TextureUsages::RENDER_ATTACHMENT;
        let target = view(96, 32, format, usage | wgpu::TextureUsages::COPY_SRC);
        let transient = view(
            96,
            32,
            format,
            usage | wgpu::TextureUsages::TRANSIENT_ATTACHMENT,
        );
        expect_render_error(
            renderer.render_to_view(&frame, &transient, 96, 32),
            "TRANSIENT_ATTACHMENT",
        );
        if format == Rgba8Unorm {
            for (dimension, layers, mips, reason) in [
                (wgpu::TextureDimension::D3, 1, 1, "D3"),
                (wgpu::TextureDimension::D2, 2, 1, "2 layer"),
                (wgpu::TextureDimension::D2, 1, 2, "2 mip"),
            ] {
                let wrong = base
                    .device
                    .create_texture(&wgpu::TextureDescriptor {
                        label: None,
                        size: wgpu::Extent3d {
                            width: 96,
                            height: 32,
                            depth_or_array_layers: layers,
                        },
                        dimension,
                        mip_level_count: mips,
                        sample_count: 1,
                        format,
                        usage,
                        view_formats: &[],
                        texture_binding_view_dimension: None,
                    })
                    .create_view(&Default::default());
                expect_render_error(renderer.render_to_view(&frame, &wrong, 96, 32), reason);
            }
        }
        for (width, height) in [
            (0, 32),
            (96, 0),
            (96, 33),
            (95, 32),
            (MAX_DIMENSION + 1, 32),
        ] {
            assert_eq!(
                renderer
                    .render_to_view(&frame, &target, width, height)
                    .unwrap_err()
                    .code,
                "E-RENDER"
            );
        }
        let wrong = view(96, 32, Depth32Float, usage);
        expect_render_error(
            renderer.render_to_view(&frame, &wrong, 96, 32),
            "Depth32Float",
        );
        let wrong = view(96, 32, format, wgpu::TextureUsages::TEXTURE_BINDING);
        expect_render_error(
            renderer.render_to_view(&frame, &wrong, 96, 32),
            "TEXTURE_BINDING",
        );

        renderer.render_to_view(&frame, &target, 96, 32).unwrap();
        // Read from the caller's texture in the test alone. The comparison target
        // has this view's aspect ratio, distinct from the presenter's capture size.
        let mut check = Renderer::from_device(
            base.device.clone(),
            base.queue.clone(),
            base.adapter_summary.clone(),
            format,
            RenderConfig {
                width: 96,
                height: 32,
                ..cfg
            },
        )
        .unwrap();
        let actual = check
            .readback(
                base.device.create_command_encoder(&Default::default()),
                target.texture(),
            )
            .unwrap();
        let expected = check.render(&frame).unwrap();
        assert_eq!(actual.rgba(), expected.rgba());
        let depth = renderer.depth_view.clone();
        assert_eq!(depth.texture().width(), 96);
        assert_eq!(renderer.cached_primitive_count(), 1);
        let vb = renderer.primitive_cache.values().next().unwrap().vb.clone();
        renderer.render_to_view(&frame, &target, 96, 32).unwrap();
        assert_eq!(renderer.depth_view, depth);
        let portrait = view(32, 96, format, usage);
        renderer.render_to_view(&frame, &portrait, 32, 96).unwrap();
        assert_ne!(renderer.depth_view, depth);
        assert_eq!(renderer.depth_view.texture().height(), 96);
        let capture = renderer.render(&frame).unwrap();
        assert_eq!(renderer.config(), cfg);
        assert_eq!(renderer.primitive_cache.values().next().unwrap().vb, vb);
        assert_eq!(renderer.depth_view.texture().height(), cfg.height);
        let diff = baseline.diff(&capture).unwrap();
        // The hardware sRGB conversion can round differently from WGSL.
        if format.has_srgb_suffix() {
            assert!(diff.max_channel_diff <= 2, "{format:?}: {diff:?}");
        } else {
            assert!(diff.exact_match, "{format:?}: {diff:?}");
        }
        let mut glass = frame.clone();
        glass.instances[0].material.albedo[3] = 0.45;
        renderer.render_to_view(&glass, &target, 96, 32).unwrap();
        let actual = check
            .readback(
                base.device.create_command_encoder(&Default::default()),
                target.texture(),
            )
            .unwrap();
        let expected = check.render(&glass).unwrap();
        assert_eq!(actual.rgba(), expected.rgba());
        assert_ne!(
            actual.rgba(),
            check.render(&Frame::default()).unwrap().rgba()
        );
        let blended = renderer.render(&glass).unwrap();
        assert_ne!(capture.rgba(), blended.rgba());
        assert!(
            blended
                .rgba()
                .as_chunks::<4>()
                .0
                .iter()
                .all(|p| p[3] == 255)
        );
    }
}

fn expect_render_error<T>(result: Result<T, Error>, detail: &str) -> String {
    let Err(error) = result else {
        panic!("expected an error mentioning {detail}")
    };
    assert_eq!(error.code, "E-RENDER");
    assert!(error.message.contains(detail), "{error:?} missing {detail}");
    error.message
}

#[test]
fn caller_device_limits_and_rejected_resize_preserve_resources() {
    let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
    desc.backends = wgpu::Backends::PRIMARY;
    let instance = wgpu::Instance::new(desc);
    let choose = || {
        request_adapter(
            &instance,
            if cfg!(target_os = "macos") {
                BackendPref::Auto
            } else {
                BackendPref::Software
            },
        )
        .unwrap()
    };
    let adapter = choose();
    let cfg = RenderConfig {
        width: 64,
        height: 48,
        shadow_size: MIN_SHADOW_SIZE,
        // The host already chose the device. An opposite preference must not trigger discovery.
        backend: if adapter.get_info().device_type == wgpu::DeviceType::Cpu {
            BackendPref::Hardware
        } else {
            BackendPref::Software
        },
    };
    let mut limits = required_limits(&adapter.limits());
    limits.max_texture_dimension_2d = 512;
    limits.max_storage_buffer_binding_size = size_of::<InstanceGpu>() as u64;
    let device = |adapter: wgpu::Adapter, limits| {
        pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            required_limits: limits,
            ..Default::default()
        }))
        .unwrap()
    };
    let (d, q) = device(
        adapter,
        wgpu::Limits {
            max_storage_buffers_per_shader_stage: 0,
            max_storage_buffers_in_vertex_stage: 0,
            max_storage_buffers_in_fragment_stage: 0,
            max_color_attachments: 0,
            max_color_attachment_bytes_per_sample: 7,
            ..limits.clone()
        },
    );
    let summary = AdapterSummary::from(d.adapter_info());
    let msg = expect_render_error(
        Renderer::from_device(d, q, summary, Rgba8Unorm, cfg),
        "max_color_attachments",
    );
    for field in [
        "max_color_attachment_bytes_per_sample",
        "max_storage_buffers_per_shader_stage",
    ] {
        assert!(msg.contains(field), "{msg}");
    }
    let (d, q) = device(choose(), limits);
    let summary = AdapterSummary::from(d.adapter_info());
    expect_render_error(
        Renderer::from_device(
            d.clone(),
            q.clone(),
            summary.clone(),
            Rgba8Unorm,
            RenderConfig {
                shadow_size: 1024,
                ..cfg
            },
        ),
        "max_texture_dimension_2d=512",
    );
    let mut r = Renderer::from_device(d.clone(), q, summary, Rgba8Unorm, cfg).unwrap();
    let mut frame = Frame::default();
    frame.instances.push(Instance::new(
        1,
        "cube",
        Primitive::Cube {
            half_extents: Vec3::ONE,
        },
        Vec3::Y,
        Material::default(),
    ));
    let baseline = r.render(&frame).unwrap();
    let depth = r.depth_view.clone();
    let vb = r.primitive_cache.values().next().unwrap().vb.clone();
    let resize = d
        .create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d {
                width: 96,
                height: 32,
                depth_or_array_layers: 1,
            },
            dimension: wgpu::TextureDimension::D2,
            mip_level_count: 1,
            sample_count: 1,
            format: Rgba8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
            texture_binding_view_dimension: None,
        })
        .create_view(&Default::default());
    for (w, h) in [(513, 32), (96, 513)] {
        expect_render_error(
            r.render_to_view(&frame, &resize, w, h),
            "max_texture_dimension_2d=512",
        );
    }
    let mut overflow = frame.clone();
    overflow.instances.push(Instance::new(
        2,
        "second",
        Primitive::Cube {
            half_extents: Vec3::splat(1.5),
        },
        Vec3::X,
        Material::default(),
    ));
    expect_render_error(
        r.render_to_view(&overflow, &resize, 96, 32),
        "max_storage_buffer_binding_size",
    );
    assert_eq!(r.depth_view, depth);
    assert_eq!(r.cached_primitive_count(), 1);
    assert_eq!(r.primitive_cache.values().next().unwrap().vb, vb);
    r.render_to_view(&frame, &resize, 96, 32).unwrap();
    assert_ne!(r.depth_view, depth);
    let mut check = Renderer::from_device(
        d.clone(),
        r.queue.clone(),
        r.adapter_summary.clone(),
        Rgba8Unorm,
        RenderConfig {
            width: 96,
            height: 32,
            ..cfg
        },
    )
    .unwrap();
    let actual = check
        .readback(
            d.create_command_encoder(&Default::default()),
            resize.texture(),
        )
        .unwrap();
    assert_eq!(actual.rgba(), check.render(&frame).unwrap().rgba());
    assert_ne!(
        actual.rgba(),
        check.render(&Frame::default()).unwrap().rgba()
    );
    assert_eq!(r.render(&frame).unwrap().rgba(), baseline.rgba());
}
