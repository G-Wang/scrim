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

#[test]
fn pacer_queue_enforces_cap_odd_counts_drain_unavailable_and_error_atomicity() {
    for bad in [0usize, MAX_IN_FLIGHT_FRAMES + 1, usize::MAX] {
        assert_eq!(PacerQueue::<u64>::new(bad).unwrap_err().code, "E-RENDER");
        assert_eq!(FramePacer::new(bad).unwrap_err().code, "E-RENDER");
    }
    assert!(FramePacer::new(MAX_IN_FLIGHT_FRAMES).is_ok());

    // Cap = 2 across odd (1, 3, 5) and even (2, 4) frame counts:
    // peak in-flight during submit is strictly <= 2, waits target only the older
    // frame (never draining both together), and drain waits only on the newest remaining.
    for total_frames in [1u64, 2, 3, 4, 5] {
        let mut pacer = PacerQueue::new(2).unwrap();
        let mut waited = Vec::new();
        for f in 0..total_frames {
            pacer
                .pace_with(Some(f), |idx| {
                    waited.push(idx);
                    Ok(())
                })
                .unwrap();
            assert!(
                pacer.in_flight() < pacer.max_in_flight(),
                "total={total_frames} f={f}: in_flight={}",
                pacer.in_flight()
            );
        }
        // Before drain, exactly 1 frame remains in flight (the last submitted frame).
        assert_eq!(pacer.in_flight(), 1);
        let expected_before_drain: Vec<u64> = (0..total_frames - 1).collect();
        assert_eq!(waited, expected_before_drain);
        pacer
            .drain_with(|idx| {
                waited.push(idx);
                Ok(())
            })
            .unwrap();
        assert_eq!(pacer.in_flight(), 0);
        let expected_all: Vec<u64> = (0..total_frames).collect();
        assert_eq!(waited, expected_all);
        // Second drain is a clean no-op.
        pacer
            .drain_with(|_| panic!("second drain must not wait"))
            .unwrap();
    }

    // Cap = 1 waits synchronously on every frame; drain is a no-op.
    let mut cap1 = PacerQueue::new(1).unwrap();
    let mut w1 = Vec::new();
    for f in 0..3u64 {
        cap1.pace_with(Some(f), |idx| {
            w1.push(idx);
            Ok(())
        })
        .unwrap();
        assert_eq!(cap1.in_flight(), 0);
    }
    assert_eq!(w1, vec![0, 1, 2]);
    cap1.drain_with(|_| panic!("cap=1 already drained"))
        .unwrap();

    // Cap = 3 over 4 frames: waits on F0 at F2, F1 at F3, then drain waits only on F3 (latest).
    let mut cap3 = PacerQueue::new(3).unwrap();
    let mut w3 = Vec::new();
    for f in 0..4u64 {
        cap3.pace_with(Some(f), |idx| {
            w3.push(idx);
            Ok(())
        })
        .unwrap();
    }
    assert_eq!(w3, vec![0, 1]);
    assert_eq!(cap3.in_flight(), 2);
    cap3.drain_with(|idx| {
        w3.push(idx);
        Ok(())
    })
    .unwrap();
    assert_eq!(w3, vec![0, 1, 3]);
    assert_eq!(cap3.in_flight(), 0);

    // Unavailable submission index (None, e.g. WebGPU): zero waits, zero leaked state, clean drain.
    let mut webgpu = PacerQueue::<u64>::new(2).unwrap();
    for _ in 0..5 {
        webgpu
            .pace_with(None, |_| panic!("None submission must not block"))
            .unwrap();
        assert_eq!(webgpu.in_flight(), 0);
    }
    webgpu
        .drain_with(|_| panic!("None submissions leave nothing to drain"))
        .unwrap();

    // Poll error during pace preserves uncompleted tokens: retrying pace waits on oldest first,
    // and drain clears remaining tokens cleanly.
    let mut err_pacer = PacerQueue::new(2).unwrap();
    err_pacer.pace_with(Some(10u64), |_| Ok(())).unwrap();
    let err = err_pacer
        .pace_with(Some(11u64), |_| Err(render_err("transient poll error")))
        .unwrap_err();
    assert_eq!(err.code, "E-RENDER");
    assert_eq!(err_pacer.in_flight(), 2);
    let mut retried = Vec::new();
    err_pacer
        .pace_with(Some(12u64), |idx| {
            retried.push(idx);
            Ok(())
        })
        .unwrap();
    assert_eq!(retried, vec![10, 11]);
    assert_eq!(err_pacer.in_flight(), 1);
    err_pacer
        .drain_with(|idx| {
            retried.push(idx);
            Ok(())
        })
        .unwrap();
    assert_eq!(retried, vec![10, 11, 12]);
    assert_eq!(err_pacer.in_flight(), 0);
}

#[test]
fn render_to_view_paced_bounds_in_flight_and_never_leaks_on_error() {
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
    let mut renderer = Renderer::new(cfg).unwrap();
    let device = renderer.device.clone();
    let target_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("paced-target"),
        size: wgpu::Extent3d {
            width: cfg.width,
            height: cfg.height,
            depth_or_array_layers: 1,
        },
        dimension: wgpu::TextureDimension::D2,
        mip_level_count: 1,
        sample_count: 1,
        format: renderer.target_format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let target_view = target_tex.create_view(&Default::default());

    let mut frame = Frame::default();
    frame.instances.push(Instance::new(
        1,
        "cube",
        Primitive::Cube {
            half_extents: Vec3::splat(0.75),
        },
        Vec3::Y,
        Material::matte_srgb(0.2, 0.7, 0.9, 0.4),
    ));

    // Odd frame count (5) with 2-frame pacing cap.
    let mut pacer = FramePacer::new(2).unwrap();
    let mut last_frame = frame.clone();
    for step in 0..5u64 {
        let mut f = frame.clone();
        f.tick = step;
        f.instances[0].position.x = (step as f32) * 0.25;
        let sub = renderer
            .render_to_view_paced(&f, &target_view, cfg.width, cfg.height)
            .unwrap();
        assert!(
            sub.is_some(),
            "native backend should expose a submission index"
        );
        pacer.pace(&device, sub).unwrap();
        assert_eq!(pacer.in_flight(), 1);
        last_frame = f;
    }

    // Failure before submit (invalid IR and invalid target dimensions) must return Err
    // without touching the queue or leaking a previous submission index.
    let mut bad_frame = last_frame.clone();
    bad_frame.camera.fov_y_deg = 0.0;
    assert_eq!(
        renderer
            .render_to_view_paced(&bad_frame, &target_view, cfg.width, cfg.height)
            .unwrap_err()
            .code,
        "E-RENDER"
    );
    assert_eq!(
        renderer
            .render_to_view_paced(&last_frame, &target_view, cfg.width + 1, cfg.height)
            .unwrap_err()
            .code,
        "E-RENDER"
    );
    assert_eq!(pacer.in_flight(), 1);

    // Final drain waits on the last valid frame cleanly and target pixels match render().
    pacer.drain(&device).unwrap();
    assert_eq!(pacer.in_flight(), 0);

    let enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    let paced_img = renderer.readback(enc, &target_tex).unwrap();
    let ref_img = renderer.render(&last_frame).unwrap();
    assert_eq!(paced_img.rgba(), ref_img.rgba());

    // Native wgpu-core edge case: if the host texture is destroyed while its view stays alive,
    // `Queue::submit` rejects the work and returns `None`. Both `render_to_view_paced` and
    // `render_to_view_prepared_paced` must surface `E-RENDER` (never `Ok(None)` and never
    // leaking a prior submission index), while the validation error scope captures the cause.
    let prepared = PreparedFrame::prepare(&last_frame).unwrap();
    let ok_sub = renderer
        .render_to_view_prepared_paced(&prepared, &target_view, cfg.width, cfg.height)
        .unwrap();
    assert!(ok_sub.is_some());
    pacer.pace(&device, ok_sub).unwrap();
    pacer.drain(&device).unwrap();

    target_tex.destroy();

    let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let err = renderer
        .render_to_view_paced(&last_frame, &target_view, cfg.width, cfg.height)
        .unwrap_err();
    assert_eq!(err.code, "E-RENDER");
    assert!(
        err.message.contains("submission"),
        "unexpected error message: {}",
        err.message
    );
    let scope_err = pollster::block_on(scope.pop());
    assert!(
        matches!(scope_err, Some(wgpu::Error::Validation { .. })),
        "expected wgpu validation error for destroyed target, got {scope_err:?}"
    );

    let prep_scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let prep_err = renderer
        .render_to_view_prepared_paced(&prepared, &target_view, cfg.width, cfg.height)
        .unwrap_err();
    assert_eq!(prep_err.code, "E-RENDER");
    let prep_scope_err = pollster::block_on(prep_scope.pop());
    assert!(
        matches!(prep_scope_err, Some(wgpu::Error::Validation { .. })),
        "expected wgpu validation error on prepared draw, got {prep_scope_err:?}"
    );

    // Renderer recovers cleanly on a fresh valid host texture.
    let fresh_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("paced-target-recovery"),
        size: wgpu::Extent3d {
            width: cfg.width,
            height: cfg.height,
            depth_or_array_layers: 1,
        },
        dimension: wgpu::TextureDimension::D2,
        mip_level_count: 1,
        sample_count: 1,
        format: renderer.target_format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let fresh_view = fresh_tex.create_view(&Default::default());
    let recovery_sub = renderer
        .render_to_view_prepared_paced(&prepared, &fresh_view, cfg.width, cfg.height)
        .unwrap();
    assert!(recovery_sub.is_some());
    pacer.pace(&device, recovery_sub).unwrap();
    pacer.drain(&device).unwrap();
    let enc2 = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    let recovered_img = renderer.readback(enc2, &fresh_tex).unwrap();
    assert_eq!(recovered_img.rgba(), ref_img.rgba());
}

// Keep the buffer from a successful read so a failed second submit could
// otherwise look like a valid image of the previous frame.
#[cfg(not(target_family = "wasm"))]
#[test]
fn readback_rejects_failed_submission_without_reusing_pixels_or_advancing_stats() {
    let mut r = Renderer::new_with_gpu_timestamps(RenderConfig {
        width: 64,
        height: 48,
        shadow_size: MIN_SHADOW_SIZE,
        backend: if cfg!(target_os = "macos") {
            BackendPref::Auto
        } else {
            BackendPref::Software
        },
    })
    .unwrap();
    r.set_timing_enabled(true);
    let mut frame = Frame::default();
    let previous = r.render(&frame).unwrap();
    let stats = r.last_render_stats().unwrap().clone();
    let timing = r.last_frame_timing().unwrap().clone();

    // A destroyed attachment with a live view is rejected on submission.
    // The validation scope lets the caller observe the normal Result path.
    let scope = r.device.push_error_scope(wgpu::ErrorFilter::Validation);
    r.color_tex.destroy();
    frame.tick += 1;
    frame.instances.push(Instance::new(
        1,
        "second frame",
        Primitive::Cube {
            half_extents: Vec3::splat(2.0),
        },
        Vec3::Y,
        Material::matte_srgb(0.94, 0.24, 0.1, 0.8),
    ));
    let attempt = r.render(&frame);
    let validation = pollster::block_on(scope.pop());
    assert!(
        matches!(validation, Some(wgpu::Error::Validation { .. })),
        "{validation:?}"
    );
    match attempt {
        Ok(img) => panic!(
            "failed readback returned pixels (same as previous = {})",
            img.rgba() == previous.rgba()
        ),
        Err(e) => {
            assert_eq!(e.code, "E-RENDER");
            assert!(e.message.contains("submission"), "{}", e.message);
        }
    }
    assert_eq!(r.last_render_stats(), Some(&stats));
    assert_eq!(r.last_frame_timing(), Some(&timing));
    // A rejected frame must not surface later as a completed GPU sample.
    // A previously submitted frame may still complete during either poll.
    for _ in 0..2 {
        r.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        for report in r.poll_gpu_timings() {
            assert_eq!(report.frame_seq, Some(timing.frame_seq));
        }
    }
}
