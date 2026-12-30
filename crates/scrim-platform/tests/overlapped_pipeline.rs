#![forbid(unsafe_code)]
#![cfg(any(feature = "window", feature = "ui"))]

use scrim_core::glam::Vec3;
use scrim_core::{App, Config, Error, Sim};
use scrim_platform::{
    OVERLAP_FRAME_SLOTS, OffscreenTarget, OverlapConfig, OverlapPacingPolicy,
    OverlappedFrameMetrics, OverlappedRenderPipeline, OverlappedTarget, SnapshotOverlayContext,
    required_limits, wgpu,
};
use scrim_render::{
    AdapterSummary, BackendPref, Camera, Frame, Instance, Material, OwnedPreparedFrame, PointLight,
    Primitive, RenderConfig, Renderer,
};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, mpsc};
use std::time::{Duration, Instant};

fn request_headless_device(label: &str) -> (wgpu::Device, wgpu::Queue, AdapterSummary) {
    let mut instance_desc = wgpu::InstanceDescriptor::new_without_display_handle();
    instance_desc.backends = wgpu::Backends::VULKAN | wgpu::Backends::METAL | wgpu::Backends::DX12;
    let instance = wgpu::Instance::new(instance_desc);
    let try_req = |fallback: bool| {
        pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::LowPower,
            compatible_surface: None,
            force_fallback_adapter: fallback,
            apply_limit_buckets: false,
        }))
    };
    let adapter = if cfg!(target_os = "macos") {
        try_req(false).or_else(|_| try_req(true))
    } else {
        try_req(true).or_else(|_| try_req(false))
    }
    .expect("headless GPU or Lavapipe adapter for overlapped_pipeline integration tests");
    let limits = required_limits(&adapter.limits());
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some(label),
        required_features: wgpu::Features::empty(),
        required_limits: limits,
        ..wgpu::DeviceDescriptor::default()
    }))
    .expect("headless device");
    let summary = AdapterSummary::from(device.adapter_info());
    (device, queue, summary)
}

fn make_offscreen_target(
    device: &wgpu::Device,
    format: wgpu::TextureFormat,
    width: u32,
    height: u32,
    label: &str,
) -> OffscreenTarget {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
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
    OffscreenTarget {
        texture,
        format,
        width,
        height,
    }
}

fn readback_rgba8(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    tex: &wgpu::Texture,
    width: u32,
    height: u32,
) -> Vec<u8> {
    let unpadded_bpr = width * 4;
    let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    let padded_bpr = unpadded_bpr.div_ceil(align) * align;
    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("overlapped-test-readback"),
        size: u64::from(padded_bpr) * u64::from(height),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("overlapped-test-copy"),
    });
    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture: tex,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &staging,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(padded_bpr),
                rows_per_image: Some(height),
            },
        },
        wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
    );
    queue.submit(std::iter::once(encoder.finish()));

    let slice = staging.slice(..);
    let (tx, rx) = mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .expect("poll readback");
    rx.recv().unwrap().expect("map readback");

    let mapped = slice.get_mapped_range().unwrap();
    let mut out = Vec::with_capacity((unpadded_bpr * height) as usize);
    for row in 0..height {
        let start = (row * padded_bpr) as usize;
        out.extend_from_slice(&mapped[start..start + unpadded_bpr as usize]);
    }
    drop(mapped);
    staging.unmap();
    out
}

#[derive(Clone, Copy, Debug)]
struct HudBadgeSnapshot {
    tick: u64,
    color_rgba: [f64; 4],
}

/// Populates a dense lit grid + per-tick moving/recoloring hero cube into a recycled
/// `&mut Frame` slot and captures a matching immutable HUD badge snapshot.
fn populate_test_scene(sim: &Sim, frame: &mut Frame) -> Result<HudBadgeSnapshot, Error> {
    frame.reset_from_sim(sim)?;
    let tick = sim.tick();
    frame.camera = Camera {
        eye: Vec3::new(0.0, 5.5, 9.0),
        target: Vec3::new(0.0, 0.5, 0.0),
        fov_y_deg: 48.0,
        ..Camera::default()
    };
    frame.point_lights.push(PointLight {
        position: Vec3::new(-3.0, 4.0, 3.0),
        color: [1.0, 0.92, 0.85],
        intensity: 8.0,
        range: 16.0,
        casts_shadow: false,
    });
    // Dense 5x5 static prop grid (25 instances) exercising Frame slot reuse & preparation.
    let mut id = 1u64;
    for gx in -2..=2 {
        for gz in -2..=2 {
            frame.instances.push(Instance::new(
                id,
                format!("prop_{gx}_{gz}"),
                Primitive::cube(0.55, 0.4, 0.55),
                Vec3::new(gx as f32 * 1.4, 0.2, gz as f32 * 1.4),
                Material {
                    albedo: [0.35, 0.42, 0.48, 1.0],
                    roughness: 0.65,
                    ..Material::default()
                },
            ));
            id += 1;
        }
    }
    // Moving, color-shifting hero cube whose pose and albedo uniquely identify `tick`.
    let t = (tick as f32) * 0.45 - 1.8;
    let hero_r = 0.2 + 0.1 * ((tick % 8) as f32);
    let hero_g = 0.85 - 0.08 * ((tick % 8) as f32);
    let hero_b = 0.25 + 0.07 * ((tick % 6) as f32);
    frame.instances.push(Instance::new(
        id,
        "hero",
        Primitive::cube(1.2, 1.2, 1.2),
        Vec3::new(t, 1.1, 0.0),
        Material {
            albedo: [hero_r, hero_g, hero_b, 1.0],
            roughness: 0.35,
            ..Material::default()
        },
    ));

    // Distinct badge color per tick rendered into a top-left HUD bar via a minimal
    // LoadOp::Load + scissor pass (works in both `window`-only and `ui` builds).
    let palette = [
        [0.95, 0.12, 0.12, 1.0],
        [0.12, 0.90, 0.18, 1.0],
        [0.12, 0.25, 0.95, 1.0],
        [0.95, 0.85, 0.10, 1.0],
        [0.92, 0.15, 0.88, 1.0],
        [0.10, 0.88, 0.92, 1.0],
        [0.95, 0.45, 0.08, 1.0],
        [0.85, 0.85, 0.85, 1.0],
    ];
    let color_rgba = palette[(tick as usize) % palette.len()];
    Ok(HudBadgeSnapshot { tick, color_rgba })
}

/// Minimal post-tonemap GPU overlay stamping a sharp solid color bar into the
/// top-left corner (`0..24 x 0..12`) using a fullscreen triangle + scissor rect.
struct BadgeOverlayRenderer {
    shader: Option<wgpu::ShaderModule>,
    pipeline: Option<wgpu::RenderPipeline>,
    uniform_buf: Option<wgpu::Buffer>,
    bind_group: Option<wgpu::BindGroup>,
}

impl BadgeOverlayRenderer {
    fn new() -> Self {
        Self {
            shader: None,
            pipeline: None,
            uniform_buf: None,
            bind_group: None,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn draw(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        view: &wgpu::TextureView,
        format: wgpu::TextureFormat,
        width: u32,
        height: u32,
        badge: HudBadgeSnapshot,
    ) -> Result<(), Error> {
        if self.pipeline.is_none() {
            const WGSL: &str = r#"
@group(0) @binding(0) var<uniform> badge_color: vec4<f32>;

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> @builtin(position) vec4<f32> {
    let x = f32(i32(vid & 1u) * 4 - 1);
    let y = f32(1 - i32(vid & 2u) * 2);
    return vec4<f32>(x, y, 0.0, 1.0);
}

@fragment
fn fs_main() -> @location(0) vec4<f32> {
    return badge_color;
}
"#;
            let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("badge-overlay-wgsl"),
                source: wgpu::ShaderSource::Wgsl(WGSL.into()),
            });
            let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("badge-overlay-bgl"),
                entries: &[wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                }],
            });
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("badge-overlay-layout"),
                bind_group_layouts: &[Some(&bgl)],
                immediate_size: 0,
            });
            let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("badge-overlay-pipe"),
                layout: Some(&layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_main"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    buffers: &[],
                },
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fs_main"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format,
                        blend: Some(wgpu::BlendState::REPLACE),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                multiview_mask: None,
                cache: None,
            });
            let uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("badge-overlay-ubo"),
                size: 16,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("badge-overlay-bg"),
                layout: &bgl,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buf.as_entire_binding(),
                }],
            });
            self.shader = Some(shader);
            self.pipeline = Some(pipeline);
            self.uniform_buf = Some(uniform_buf);
            self.bind_group = Some(bind_group);
        }

        let rgba_f32: [f32; 4] = [
            badge.color_rgba[0] as f32,
            badge.color_rgba[1] as f32,
            badge.color_rgba[2] as f32,
            badge.color_rgba[3] as f32,
        ];
        let mut bytes = [0u8; 16];
        for (i, c) in rgba_f32.iter().enumerate() {
            bytes[i * 4..(i + 1) * 4].copy_from_slice(&c.to_le_bytes());
        }
        queue.write_buffer(self.uniform_buf.as_ref().unwrap(), 0, &bytes);

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("badge-overlay-enc"),
        });
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("badge-overlay-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_scissor_rect(0, 0, width.min(24), height.min(12));
            pass.set_pipeline(self.pipeline.as_ref().unwrap());
            pass.set_bind_group(0, self.bind_group.as_ref().unwrap(), &[]);
            pass.draw(0..3, 0..1);
        }
        queue.submit(std::iter::once(encoder.finish()));
        Ok(())
    }
}

#[test]
fn overlapped_matches_serial_bit_exact_with_lockstep_hud_and_true_overlap() {
    let width = 96u32;
    let height = 64u32;
    let format = wgpu::TextureFormat::Rgba8UnormSrgb;
    let render_cfg = RenderConfig {
        width,
        height,
        shadow_size: 256,
        backend: BackendPref::Auto,
    };

    let mut app = App::new();
    app.tick_hz = 60;
    let total_frames = 8usize;

    // 1) Serial baseline: step -> extract -> render_to_view -> badge overlay -> readback.
    let (s_device, s_queue, s_summary) = request_headless_device("serial-parity-device");
    let mut serial_renderer = Renderer::from_device(
        s_device.clone(),
        s_queue.clone(),
        s_summary,
        format,
        render_cfg,
    )
    .expect("serial renderer");
    let mut serial_overlay = BadgeOverlayRenderer::new();
    let mut serial_sim = app.build(&Config::default()).unwrap();
    let mut serial_pixels = Vec::with_capacity(total_frames);
    let mut serial_ir_hashes = Vec::with_capacity(total_frames);
    let mut serial_frame = Frame::default();

    for _ in 0..total_frames {
        serial_sim.step().unwrap();
        let badge = populate_test_scene(&serial_sim, &mut serial_frame).unwrap();
        serial_ir_hashes.push(serial_frame.ir_hash().unwrap());
        let target = make_offscreen_target(&s_device, format, width, height, "serial-target");
        let view = target
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        serial_renderer
            .render_to_view(&serial_frame, &view, width, height)
            .unwrap();
        serial_overlay
            .draw(&s_device, &s_queue, &view, format, width, height, badge)
            .unwrap();
        serial_pixels.push(readback_rgba8(
            &s_device,
            &s_queue,
            &target.texture,
            width,
            height,
        ));
    }
    let serial_sim_hash = serial_sim.hash().unwrap();

    // Non-vacuous check: consecutive frames must differ in both HUD badge corner AND 3D scene!
    for i in 1..total_frames {
        assert_ne!(
            &serial_pixels[i - 1][0..16],
            &serial_pixels[i][0..16],
            "HUD badge corner must change between tick {i} and tick {}",
            i + 1
        );
        let diff_px = serial_pixels[i - 1]
            .as_chunks::<4>()
            .0
            .iter()
            .zip(serial_pixels[i].as_chunks::<4>().0.iter())
            .filter(|(a, b)| a != b)
            .count();
        assert!(
            diff_px > 200,
            "expected substantial pixel change between frames {i} and {}, got {diff_px}",
            i + 1
        );
    }

    // 2) Run overlapped pipeline under BOTH Immediate and BoundedLatencyWait!
    for (policy_idx, policy) in [
        OverlapPacingPolicy::Immediate,
        OverlapPacingPolicy::BoundedLatencyWait {
            margin_ms: 0.4,
            max_wait_ms: 50.0,
        },
    ]
    .into_iter()
    .enumerate()
    {
        let (o_device, o_queue, o_summary) = request_headless_device("overlap-parity-device");
        let overlap_renderer = Renderer::from_device(
            o_device.clone(),
            o_queue.clone(),
            o_summary,
            format,
            render_cfg,
        )
        .expect("overlapped renderer");

        // On policy_idx == 0 (Immediate), install a deterministic rendezvous proving
        // Frame 1 prepares on the producer thread WHILE Frame 0 is executing on the worker!
        let overlap_proven = Arc::new(AtomicBool::new(false));
        let (worker_entered_tx, worker_entered_rx) = mpsc::channel::<()>();
        let (producer_ready_tx, producer_ready_rx) = mpsc::channel::<()>();
        let worker_entered_tx = Arc::new(std::sync::Mutex::new(Some(worker_entered_tx)));
        let producer_ready_rx = Arc::new(std::sync::Mutex::new(Some(producer_ready_rx)));

        let mut badge_renderer = BadgeOverlayRenderer::new();
        let mut pipeline = OverlappedRenderPipeline::<OffscreenTarget, HudBadgeSnapshot>::new(
            overlap_renderer,
            OverlapConfig {
                max_in_flight: 2,
                pacing: policy,
            },
            move |ctx: &SnapshotOverlayContext<'_, HudBadgeSnapshot>| {
                assert_eq!(
                    ctx.frame_tick, ctx.payload.tick,
                    "overlay payload tick must match rendered frame tick"
                );
                if policy_idx == 0 && ctx.frame_tick == 1 {
                    if let Some(tx) = worker_entered_tx.lock().unwrap().take() {
                        let _ = tx.send(());
                    }
                    if let Some(rx) = producer_ready_rx.lock().unwrap().take() {
                        // Wait for main thread to finish extracting & preparing Frame 2 while
                        // worker is still inside Frame 1's overlay!
                        rx.recv_timeout(Duration::from_secs(5)).expect(
                            "main thread did not overlap Frame 2 prep while Frame 1 rendered",
                        );
                    }
                }
                badge_renderer.draw(
                    ctx.device,
                    ctx.queue,
                    ctx.view,
                    ctx.format,
                    ctx.width,
                    ctx.height,
                    *ctx.payload,
                )
            },
        )
        .expect("create overlapped pipeline");

        assert_eq!(pipeline.free_slot_count(), OVERLAP_FRAME_SLOTS);
        assert!(!pipeline.has_in_flight());

        let mut sim = app.build(&Config::default()).unwrap();
        let mut overlapped_pixels = Vec::with_capacity(total_frames);
        let mut overlapped_metrics = Vec::<OverlappedFrameMetrics>::with_capacity(total_frames);
        let mut observed_slot_caps = Vec::new();
        let mut overlapped_ir_hashes = Vec::with_capacity(total_frames);

        for frame_idx in 0..total_frames {
            let waited = pipeline
                .wait_pacing_budget(|done_target, metrics| {
                    overlapped_pixels.push(readback_rgba8(
                        &o_device,
                        &o_queue,
                        &done_target.texture,
                        done_target.width,
                        done_target.height,
                    ));
                    overlapped_metrics.push(metrics);
                })
                .unwrap();
            assert!(waited.is_finite() && waited >= 0.0);
            if matches!(policy, OverlapPacingPolicy::BoundedLatencyWait { .. }) {
                assert!(
                    waited <= 55.0,
                    "BoundedLatencyWait must respect max_wait_ms + wake early (got {waited} ms)"
                );
            }

            // If we are on Frame 2 (idx 1) under Immediate, block until worker confirms it is
            // actively inside Frame 1 before we prepare Frame 2!
            if policy_idx == 0 && frame_idx == 1 {
                worker_entered_rx
                    .recv_timeout(Duration::from_secs(5))
                    .expect("worker did not enter Frame 1");
                assert!(pipeline.has_in_flight());
                assert_eq!(pipeline.free_slot_count(), 1);
            }

            let sample_start = Instant::now();
            sim.step().unwrap();
            let mut slot = pipeline.take_slot().unwrap();
            assert!(pipeline.free_slot_count() <= OVERLAP_FRAME_SLOTS);
            if frame_idx >= OVERLAP_FRAME_SLOTS {
                observed_slot_caps.push(slot.instances.capacity());
            }

            let badge = populate_test_scene(&sim, &mut slot).unwrap();
            let prepared = OwnedPreparedFrame::prepare(slot).unwrap();
            let prep_ms = sample_start.elapsed().as_secs_f64() * 1000.0;
            overlapped_ir_hashes.push(prepared.ir_hash());

            if policy_idx == 0 && frame_idx == 1 {
                // Frame 2 is now extracted & prepared while Frame 1 is STILL in the worker!
                overlap_proven.store(true, Ordering::SeqCst);
                producer_ready_tx.send(()).unwrap();
            }

            // Drain Frame N-1 before dispatching Frame N.
            pipeline
                .drain_in_flight(|done_target, metrics| {
                    overlapped_pixels.push(readback_rgba8(
                        &o_device,
                        &o_queue,
                        &done_target.texture,
                        done_target.width,
                        done_target.height,
                    ));
                    overlapped_metrics.push(metrics);
                })
                .unwrap();
            assert!(!pipeline.has_in_flight());

            let target = make_offscreen_target(
                &o_device,
                format,
                width,
                height,
                &format!("overlap-target-{frame_idx}"),
            );
            pipeline
                .dispatch(prepared, badge, target, sample_start, prep_ms, waited)
                .unwrap();
            assert!(pipeline.has_in_flight());
        }

        // Drain the final frame and GPU cleanly.
        pipeline
            .drain_gpu(|done_target, metrics| {
                overlapped_pixels.push(readback_rgba8(
                    &o_device,
                    &o_queue,
                    &done_target.texture,
                    done_target.width,
                    done_target.height,
                ));
                overlapped_metrics.push(metrics);
            })
            .unwrap();
        assert!(!pipeline.has_in_flight());
        assert_eq!(pipeline.free_slot_count(), OVERLAP_FRAME_SLOTS);
        if policy_idx == 0 {
            assert!(
                overlap_proven.load(Ordering::SeqCst),
                "true concurrent overlap between Frame 1 render and Frame 2 prep must occur"
            );
        }

        // Recycled slots must keep their capacity across steady-state frames (>= 26 instances).
        assert!(!observed_slot_caps.is_empty());
        for &cap in &observed_slot_caps {
            assert!(
                cap >= 26,
                "recycled Frame slot should retain instances Vec capacity >= 26, got {cap}"
            );
        }

        // Bit-exact Sim hash, IR hashes, and every single RGBA8 pixel across all 8 frames!
        assert_eq!(sim.hash().unwrap(), serial_sim_hash);
        assert_eq!(overlapped_ir_hashes, serial_ir_hashes);
        assert_eq!(overlapped_pixels.len(), total_frames);
        assert_eq!(overlapped_metrics.len(), total_frames);
        for i in 0..total_frames {
            assert_eq!(
                overlapped_pixels[i],
                serial_pixels[i],
                "policy {policy_idx} frame {} diverged from serial reference (HUD desync or render mismatch)",
                i + 1
            );
            let m = overlapped_metrics[i];
            assert_eq!(m.frame_tick, (i + 1) as u64);
            assert!(m.prep_ms.is_finite() && m.prep_ms >= 0.0);
            assert!(m.render_and_pace_ms.is_finite() && m.render_and_pace_ms > 0.0);
            assert!(m.pre_sample_wait_ms.is_finite() && m.pre_sample_wait_ms >= 0.0);
            assert!(m.sample_to_submit_ms.is_finite() && m.sample_to_submit_ms >= m.prep_ms);
        }
    }
}

#[cfg(feature = "ui")]
#[test]
fn overlapped_ui_overlay_renderer_pairs_bit_exact_with_serial_scrim_ui() {
    use scrim_platform::UiOverlayRenderer;
    use scrim_ui::{
        Layout, NodeId, SizeSpec, UiAssets, UiDisplayList, UiEngine, UiNode, UiTheme, WidgetKind,
    };

    fn assert_send<T: Send>() {}
    assert_send::<UiOverlayRenderer>();

    struct UiHudSnapshot {
        tick: u64,
        dl: UiDisplayList,
        assets: UiAssets,
    }

    let build_hud = |tick: u64, w: u32, h: u32| -> UiHudSnapshot {
        let mut ui = UiEngine::new(w as f32, h as f32, UiTheme::default()).unwrap();
        let bar_w = scrim_math::dmath::min(28.0 + (tick as f32) * 14.0, w as f32 - 8.0);
        let mut root = UiNode::new(NodeId(0), None, WidgetKind::Box);
        root.key = "root".to_string();
        root.layout = Layout::Column;
        root.width = SizeSpec::Fixed(w as f32);
        root.height = SizeSpec::Fixed(h as f32);
        root.padding = [4.0; 4];
        root.bg = Some([0, 0, 0, 0]);
        let root_id = ui.tree.add_node(None, root).unwrap();

        let mut panel = UiNode::new(NodeId(0), Some(root_id), WidgetKind::Box);
        panel.key = "hud_bar".to_string();
        panel.layout = Layout::Column;
        panel.width = SizeSpec::Fixed(bar_w);
        panel.height = SizeSpec::Fixed(22.0);
        panel.padding = [3.0; 4];
        panel.bg = Some([24, 34, 52, 220]);
        panel.border = Some([190, 220, 250, 240]);
        panel.border_width = 1.0;
        let panel_id = ui.tree.add_node(Some(root_id), panel).unwrap();

        let mut lbl = UiNode::new(
            NodeId(0),
            Some(panel_id),
            WidgetKind::Label {
                text: format!("T{tick}"),
                scale: 1,
                wrap: false,
            },
        );
        lbl.key = "tick_lbl".to_string();
        lbl.fg = Some([245, 236, 190, 255]);
        ui.tree.add_node(Some(panel_id), lbl).unwrap();

        ui.update().unwrap();
        UiHudSnapshot {
            tick,
            dl: ui.display_list().clone(),
            assets: ui.assets.clone(),
        }
    };

    let width = 128u32;
    let height = 80u32;
    let format = wgpu::TextureFormat::Rgba8UnormSrgb;
    let render_cfg = RenderConfig {
        width,
        height,
        shadow_size: 256,
        backend: BackendPref::Auto,
    };
    let mut app = App::new();
    app.tick_hz = 60;
    let total_frames = 6usize;

    // Serial baseline using Renderer::render_to_view + UiOverlayRenderer::render_to_view.
    let (s_device, s_queue, s_summary) = request_headless_device("serial-ui-overlap-device");
    let mut s_renderer = Renderer::from_device(
        s_device.clone(),
        s_queue.clone(),
        s_summary,
        format,
        render_cfg,
    )
    .unwrap();
    let mut s_ui_overlay = UiOverlayRenderer::new();
    let mut s_sim = app.build(&Config::default()).unwrap();
    let mut s_pixels = Vec::with_capacity(total_frames);
    let mut s_frame = Frame::default();

    for _ in 0..total_frames {
        s_sim.step().unwrap();
        let _ = populate_test_scene(&s_sim, &mut s_frame).unwrap();
        let hud = build_hud(s_sim.tick(), width, height);
        let target = make_offscreen_target(&s_device, format, width, height, "serial-ui-target");
        let view = target
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        s_renderer
            .render_to_view(&s_frame, &view, width, height)
            .unwrap();
        let stats = s_ui_overlay
            .render_to_view(
                &s_device,
                &s_queue,
                &view,
                format,
                width,
                height,
                &hud.dl,
                &hud.assets,
                None,
            )
            .unwrap();
        assert!(stats.drew_pass && stats.uploaded);
        s_pixels.push(readback_rgba8(
            &s_device,
            &s_queue,
            &target.texture,
            width,
            height,
        ));
    }

    // Overlapped run moving UiOverlayRenderer onto the worker via render_snapshot_overlay!
    let (o_device, o_queue, o_summary) = request_headless_device("overlap-ui-device");
    let o_renderer = Renderer::from_device(
        o_device.clone(),
        o_queue.clone(),
        o_summary,
        format,
        render_cfg,
    )
    .unwrap();
    let mut o_ui_overlay = UiOverlayRenderer::new();
    let mut pipeline = OverlappedRenderPipeline::<OffscreenTarget, UiHudSnapshot>::new(
        o_renderer,
        OverlapConfig {
            max_in_flight: 2,
            pacing: OverlapPacingPolicy::Immediate,
        },
        move |ctx| {
            assert_eq!(ctx.frame_tick, ctx.payload.tick);
            let stats = o_ui_overlay.render_snapshot_overlay(
                ctx,
                &ctx.payload.dl,
                &ctx.payload.assets,
                None,
            )?;
            assert!(stats.drew_pass);
            Ok(())
        },
    )
    .unwrap();

    let mut o_sim = app.build(&Config::default()).unwrap();
    let mut o_pixels = Vec::with_capacity(total_frames);
    for idx in 0..total_frames {
        let sample_start = Instant::now();
        o_sim.step().unwrap();
        let mut slot = pipeline.take_slot().unwrap();
        let _ = populate_test_scene(&o_sim, &mut slot).unwrap();
        let hud = build_hud(o_sim.tick(), width, height);
        let prepared = OwnedPreparedFrame::prepare(slot).unwrap();
        let prep_ms = sample_start.elapsed().as_secs_f64() * 1000.0;

        pipeline
            .drain_in_flight(|done, _| {
                o_pixels.push(readback_rgba8(
                    &o_device,
                    &o_queue,
                    &done.texture,
                    done.width,
                    done.height,
                ));
            })
            .unwrap();

        let target = make_offscreen_target(
            &o_device,
            format,
            width,
            height,
            &format!("overlap-ui-target-{idx}"),
        );
        pipeline
            .dispatch(prepared, hud, target, sample_start, prep_ms, 0.0)
            .unwrap();
    }
    pipeline
        .drain_gpu(|done, _| {
            o_pixels.push(readback_rgba8(
                &o_device,
                &o_queue,
                &done.texture,
                done.width,
                done.height,
            ));
        })
        .unwrap();

    assert_eq!(o_pixels.len(), total_frames);
    for i in 0..total_frames {
        assert_eq!(
            o_pixels[i],
            s_pixels[i],
            "UiOverlayRenderer overlapped frame {} must match serial bit-for-bit",
            i + 1
        );
        if i > 0 {
            // Top HUD band (first 26 rows) must change between consecutive ticks!
            let hud_bytes = (width * 26 * 4) as usize;
            assert_ne!(
                &o_pixels[i - 1][..hud_bytes],
                &o_pixels[i][..hud_bytes],
                "scrim-ui HUD band must visibly update between frames"
            );
        }
    }
}

#[test]
fn overlapped_resize_skip_and_error_paths_preserve_invariants() {
    let format = wgpu::TextureFormat::Rgba8UnormSrgb;
    let render_cfg = RenderConfig {
        width: 96,
        height: 64,
        shadow_size: 256,
        backend: BackendPref::Auto,
    };
    let (device, queue, summary) = request_headless_device("overlap-errors-device");
    let renderer = Renderer::from_device(
        device.clone(),
        queue.clone(),
        summary.clone(),
        format,
        render_cfg,
    )
    .unwrap();

    let fail_next_overlay = Arc::new(AtomicBool::new(false));
    let overlay_calls = Arc::new(AtomicUsize::new(0));
    let fail_flag = fail_next_overlay.clone();
    let calls_ref = overlay_calls.clone();

    let mut pipeline = OverlappedRenderPipeline::<OffscreenTarget, u64>::new(
        renderer,
        OverlapConfig {
            max_in_flight: 2,
            pacing: OverlapPacingPolicy::Immediate,
        },
        move |_ctx| {
            calls_ref.fetch_add(1, Ordering::SeqCst);
            if fail_flag.swap(false, Ordering::SeqCst) {
                return Err(Error::new("E-OVERLAY", "synthetic overlay failure"));
            }
            Ok(())
        },
    )
    .unwrap();

    let mut app = App::new();
    app.tick_hz = 60;
    let mut sim = app.build(&Config::default()).unwrap();
    sim.step().unwrap();

    // 1) Checking out >2 slots fails loudly with E-RENDER; returning unused slots restores count.
    let s1 = pipeline.take_slot().unwrap();
    let s2 = pipeline.take_slot().unwrap();
    assert_eq!(pipeline.free_slot_count(), 0);
    assert_eq!(pipeline.take_slot().unwrap_err().code, "E-RENDER");
    pipeline.return_unused_slot(s2);
    pipeline.return_unused_slot(s1);
    assert_eq!(pipeline.free_slot_count(), OVERLAP_FRAME_SLOTS);

    // 2) Render at 96x64, drain_gpu, resize target to 128x80, verify bit-exact match with serial!
    let mut slot = pipeline.take_slot().unwrap();
    let _ = populate_test_scene(&sim, &mut slot).unwrap();
    let prep = OwnedPreparedFrame::prepare(slot).unwrap();
    let t1 = make_offscreen_target(&device, format, 96, 64, "resize-before");
    pipeline
        .dispatch(prep, sim.tick(), t1, Instant::now(), 0.1, 0.0)
        .unwrap();

    // Dispatching a second frame while in_flight fails loudly AND recycles the rejected slot!
    let slot_extra = pipeline.take_slot().unwrap();
    let prep_extra = OwnedPreparedFrame::prepare(slot_extra).unwrap();
    let t_extra = make_offscreen_target(&device, format, 96, 64, "double-dispatch");
    let err = pipeline
        .dispatch(prep_extra, 99, t_extra, Instant::now(), 0.1, 0.0)
        .unwrap_err();
    assert_eq!(err.code, "E-RENDER");
    assert_eq!(pipeline.free_slot_count(), 1);
    assert!(pipeline.has_in_flight());

    let mut completed_count = 0usize;
    pipeline
        .drain_gpu(|_, _| {
            completed_count += 1;
        })
        .unwrap();
    assert_eq!(completed_count, 1);
    assert_eq!(pipeline.free_slot_count(), OVERLAP_FRAME_SLOTS);

    // Resized 128x80 frame matches a serial 128x80 render bit-for-bit.
    sim.step().unwrap();
    let mut slot_r = pipeline.take_slot().unwrap();
    let _ = populate_test_scene(&sim, &mut slot_r).unwrap();
    let ref_frame = slot_r.clone();
    let prep_r = OwnedPreparedFrame::prepare(slot_r).unwrap();
    let t_resized = make_offscreen_target(&device, format, 128, 80, "resize-after");
    pipeline
        .dispatch(prep_r, sim.tick(), t_resized, Instant::now(), 0.1, 0.0)
        .unwrap();
    let mut resized_px = Vec::new();
    pipeline
        .drain_gpu(|done, _| {
            resized_px = readback_rgba8(&device, &queue, &done.texture, 128, 80);
        })
        .unwrap();

    let mut serial_r =
        Renderer::from_device(device.clone(), queue.clone(), summary, format, render_cfg).unwrap();
    let serial_t = make_offscreen_target(&device, format, 128, 80, "serial-resized");
    let serial_v = serial_t
        .texture
        .create_view(&wgpu::TextureViewDescriptor::default());
    serial_r
        .render_to_view(&ref_frame, &serial_v, 128, 80)
        .unwrap();
    let serial_px = readback_rgba8(&device, &queue, &serial_t.texture, 128, 80);
    assert_eq!(resized_px, serial_px);

    // 3) Overlay error propagates E-OVERLAY, skips on_completed, recycles slot, and leaves pipeline healthy.
    fail_next_overlay.store(true, Ordering::SeqCst);
    let slot_err = pipeline.take_slot().unwrap();
    let prep_err = OwnedPreparedFrame::prepare(slot_err).unwrap();
    let t_err = make_offscreen_target(&device, format, 96, 64, "overlay-err");
    pipeline
        .dispatch(prep_err, 0, t_err, Instant::now(), 0.1, 0.0)
        .unwrap();
    let mut called_on_err = false;
    let err = pipeline
        .drain_in_flight(|_, _| {
            called_on_err = true;
        })
        .unwrap_err();
    assert_eq!(err.code, "E-OVERLAY");
    assert!(!called_on_err);
    assert!(!pipeline.has_in_flight());
    assert_eq!(pipeline.free_slot_count(), OVERLAP_FRAME_SLOTS);

    // 4) Format mismatch returns E-RENDER without invoking overlay or on_completed.
    let calls_before = overlay_calls.load(Ordering::SeqCst);
    let slot_fmt = pipeline.take_slot().unwrap();
    let prep_fmt = OwnedPreparedFrame::prepare(slot_fmt).unwrap();
    let t_bad_fmt = make_offscreen_target(
        &device,
        wgpu::TextureFormat::Bgra8UnormSrgb,
        96,
        64,
        "bad-fmt",
    );
    pipeline
        .dispatch(prep_fmt, 0, t_bad_fmt, Instant::now(), 0.1, 0.0)
        .unwrap();
    let err = pipeline
        .drain_in_flight(|_, _| panic!("must not complete mismatched format"))
        .unwrap_err();
    assert_eq!(err.code, "E-RENDER");
    assert_eq!(overlay_calls.load(Ordering::SeqCst), calls_before);
    assert_eq!(pipeline.free_slot_count(), OVERLAP_FRAME_SLOTS);

    // 5) Dimension mismatch on OffscreenTarget returns E-RENDER cleanly.
    let slot_dim = pipeline.take_slot().unwrap();
    let prep_dim = OwnedPreparedFrame::prepare(slot_dim).unwrap();
    let mut t_bad_dim = make_offscreen_target(&device, format, 96, 64, "bad-dim");
    t_bad_dim.width = 48; // intentionally disagrees with texture width (96)
    pipeline
        .dispatch(prep_dim, 0, t_bad_dim, Instant::now(), 0.1, 0.0)
        .unwrap();
    let err = pipeline
        .drain_in_flight(|_, _| panic!("must not complete mismatched dims"))
        .unwrap_err();
    assert_eq!(err.code, "E-RENDER");
    assert_eq!(pipeline.free_slot_count(), OVERLAP_FRAME_SLOTS);

    // 6) Cross-device OffscreenTarget returns E-RENDER cleanly.
    let (other_device, _other_queue, _other_summary) =
        request_headless_device("overlap-other-device");
    let slot_dev = pipeline.take_slot().unwrap();
    let prep_dev = OwnedPreparedFrame::prepare(slot_dev).unwrap();
    let t_other_dev = make_offscreen_target(&other_device, format, 96, 64, "other-device-tex");
    pipeline
        .dispatch(prep_dev, 0, t_other_dev, Instant::now(), 0.1, 0.0)
        .unwrap();
    let err = pipeline
        .drain_in_flight(|_, _| panic!("must not complete cross-device target"))
        .unwrap_err();
    assert_eq!(err.code, "E-RENDER");
    assert_eq!(pipeline.free_slot_count(), OVERLAP_FRAME_SLOTS);

    // 7) Worker panic inside overlay drains GPU, returns target to drop strictly on the
    //    owning/caller thread, recovers the Frame slot, leaves last_metrics unpoisoned,
    //    surfaces E-RENDER, and Drop never hangs.
    struct DropTrackTarget {
        inner: OffscreenTarget,
        dropped_on: Arc<std::sync::Mutex<Option<std::thread::ThreadId>>>,
    }
    impl OverlappedTarget for DropTrackTarget {
        fn create_view(&self) -> wgpu::TextureView {
            self.inner.create_view()
        }
        fn format(&self) -> wgpu::TextureFormat {
            self.inner.format()
        }
        fn width(&self) -> u32 {
            self.inner.width()
        }
        fn height(&self) -> u32 {
            self.inner.height()
        }
    }
    impl Drop for DropTrackTarget {
        fn drop(&mut self) {
            *self.dropped_on.lock().unwrap() = Some(std::thread::current().id());
        }
    }

    let main_tid = std::thread::current().id();
    let dropped_on = Arc::new(std::sync::Mutex::new(None));
    let (p_device, p_queue, p_summary) = request_headless_device("overlap-panic-device");
    let p_renderer =
        Renderer::from_device(p_device.clone(), p_queue, p_summary, format, render_cfg).unwrap();
    let mut panic_pipeline = OverlappedRenderPipeline::<DropTrackTarget, u64>::new(
        p_renderer,
        OverlapConfig::default(),
        |ctx| -> Result<(), Error> {
            if *ctx.payload == 2 {
                panic!("synthetic worker overlay panic");
            }
            Ok(())
        },
    )
    .unwrap();

    // First frame succeeds so last_metrics is populated before the panic.
    let slot_ok = panic_pipeline.take_slot().unwrap();
    let prep_ok = OwnedPreparedFrame::prepare(slot_ok).unwrap();
    let ok_drop = Arc::new(std::sync::Mutex::new(None));
    let t_ok = DropTrackTarget {
        inner: make_offscreen_target(&p_device, format, 96, 64, "panic-ok-target"),
        dropped_on: ok_drop,
    };
    panic_pipeline
        .dispatch(prep_ok, 1, t_ok, Instant::now(), 0.1, 0.0)
        .unwrap();
    panic_pipeline.drain_in_flight(|_, _| {}).unwrap();
    let healthy_before_panic = panic_pipeline
        .last_metrics()
        .expect("healthy frame must populate last_metrics");

    // Second frame panics inside overlay AFTER 3D submission.
    let slot_p = panic_pipeline.take_slot().unwrap();
    let prep_p = OwnedPreparedFrame::prepare(slot_p).unwrap();
    let t_p = DropTrackTarget {
        inner: make_offscreen_target(&p_device, format, 96, 64, "panic-target"),
        dropped_on: dropped_on.clone(),
    };
    panic_pipeline
        .dispatch(prep_p, 2, t_p, Instant::now(), 0.1, 0.0)
        .unwrap();
    let err = panic_pipeline
        .drain_in_flight(|_, _| panic!("panicked worker must not complete"))
        .unwrap_err();
    assert_eq!(err.code, "E-RENDER");
    assert!(
        err.message.contains("panicked"),
        "expected panic diagnostic, got {}",
        err.message
    );
    assert_eq!(
        *dropped_on.lock().unwrap(),
        Some(main_tid),
        "failed target must drop strictly on the owning thread after worker GPU drain"
    );
    assert!(!panic_pipeline.has_in_flight());
    assert_eq!(panic_pipeline.free_slot_count(), OVERLAP_FRAME_SLOTS);
    assert_eq!(
        panic_pipeline.last_metrics(),
        Some(healthy_before_panic),
        "panicked job must not overwrite last_metrics"
    );
    // Subsequent dispatch and drain_gpu report worker exit cleanly without leaking slots,
    // and Drop never hangs.
    let slot_after = panic_pipeline.take_slot().unwrap();
    let prep_after = OwnedPreparedFrame::prepare(slot_after).unwrap();
    let t_after = DropTrackTarget {
        inner: make_offscreen_target(&p_device, format, 96, 64, "panic-after-target"),
        dropped_on: Arc::new(std::sync::Mutex::new(None)),
    };
    assert_eq!(
        panic_pipeline
            .dispatch(prep_after, 3, t_after, Instant::now(), 0.1, 0.0)
            .unwrap_err()
            .code,
        "E-RENDER"
    );
    assert_eq!(panic_pipeline.free_slot_count(), OVERLAP_FRAME_SLOTS);
    assert_eq!(
        panic_pipeline.drain_gpu(|_, _| {}).unwrap_err().code,
        "E-RENDER"
    );
    drop(panic_pipeline);

    // 8) Native wgpu-core trailing zero-command overlay fence returning `None` (e.g. device
    //    destroyed inside overlay returning Ok(())) must fail loudly with E-RENDER rather than
    //    silently falling back to pre-overlay `sub`, and must preserve last_metrics & slots.
    let (d_device, d_queue, d_summary) = request_headless_device("overlap-tail-fence-device");
    let d_renderer =
        Renderer::from_device(d_device.clone(), d_queue, d_summary, format, render_cfg).unwrap();
    let mut fence_pipeline = OverlappedRenderPipeline::<OffscreenTarget, u64>::new(
        d_renderer,
        OverlapConfig::default(),
        |ctx| -> Result<(), Error> {
            if *ctx.payload == 2 {
                ctx.device.destroy();
            }
            Ok(())
        },
    )
    .unwrap();

    // Frame 1 succeeds and populates healthy last_metrics.
    let s1 = fence_pipeline.take_slot().unwrap();
    fence_pipeline
        .dispatch(
            OwnedPreparedFrame::prepare(s1).unwrap(),
            1,
            make_offscreen_target(&d_device, format, 96, 64, "fence-ok"),
            Instant::now(),
            0.1,
            0.0,
        )
        .unwrap();
    fence_pipeline.drain_in_flight(|_, _| {}).unwrap();
    let healthy_before_fence_err = fence_pipeline.last_metrics().unwrap();

    // Frame 2 destroys the device inside overlay (returning Ok(())) under a validation error
    // scope so the trailing `queue.submit(std::iter::empty())` returns `None`.
    let scope = d_device.push_error_scope(wgpu::ErrorFilter::Validation);
    let s2 = fence_pipeline.take_slot().unwrap();
    fence_pipeline
        .dispatch(
            OwnedPreparedFrame::prepare(s2).unwrap(),
            2,
            make_offscreen_target(&d_device, format, 96, 64, "fence-fail"),
            Instant::now(),
            0.1,
            0.0,
        )
        .unwrap();
    let mut completed_on_fence_err = false;
    let err = fence_pipeline
        .drain_in_flight(|_, _| {
            completed_on_fence_err = true;
        })
        .unwrap_err();
    assert_eq!(err.code, "E-RENDER");
    assert!(
        err.message.contains("trailing queue fence"),
        "expected trailing queue fence error, got {}",
        err.message
    );
    assert!(!completed_on_fence_err);
    assert!(!fence_pipeline.has_in_flight());
    assert_eq!(fence_pipeline.free_slot_count(), OVERLAP_FRAME_SLOTS);
    assert_eq!(
        fence_pipeline.last_metrics(),
        Some(healthy_before_fence_err),
        "trailing queue fence error must not poison last_metrics"
    );
    let _ = pollster::block_on(scope.pop());
    drop(fence_pipeline);
}

#[test]
fn overlapped_wait_pacing_budget_early_wake_timeout_error_and_max_in_flight_1() {
    let width = 96u32;
    let height = 64u32;
    let format = wgpu::TextureFormat::Rgba8UnormSrgb;
    let render_cfg = RenderConfig {
        width,
        height,
        shadow_size: 256,
        backend: BackendPref::Auto,
    };

    // --- Part A: Non-vacuous wait_pacing_budget early-wake, error-delivery, and timeout tests ---
    let (device, queue, summary) = request_headless_device("overlap-pacing-branches-device");
    let renderer = Renderer::from_device(
        device.clone(),
        queue.clone(),
        summary.clone(),
        format,
        render_cfg,
    )
    .unwrap();

    // Control overlay behavior per dispatched payload:
    // 1 => sleep 55 ms (seeds last_metrics.render_and_pace_ms >= 55 ms -> budget >= 50 ms)
    // 2 => sleep 5 ms  (completes early inside wait_pacing_budget well below the >= 50 ms budget!)
    // 4 => immediate Err("E-OVERLAY") (delivered via wait_pacing_budget without poisoning last_metrics!)
    let mut pipeline = OverlappedRenderPipeline::<OffscreenTarget, u64>::new(
        renderer,
        OverlapConfig {
            max_in_flight: 2,
            pacing: OverlapPacingPolicy::BoundedLatencyWait {
                margin_ms: 0.4,
                max_wait_ms: 80.0,
            },
        },
        move |ctx| match *ctx.payload {
            1 => {
                std::thread::sleep(Duration::from_millis(55));
                Ok(())
            }
            2 => {
                std::thread::sleep(Duration::from_millis(5));
                Ok(())
            }
            4 => Err(Error::new("E-OVERLAY", "pacing wait overlay error")),
            _ => Ok(()),
        },
    )
    .unwrap();

    // 1) Seed last_metrics with a slow Frame 1 (render_and_pace_ms >= 55 ms, prep_ms = 0.2 ms).
    let slot1 = pipeline.take_slot().unwrap();
    let prep1 = OwnedPreparedFrame::prepare(slot1).unwrap();
    let t1 = make_offscreen_target(&device, format, width, height, "pace-1");
    pipeline
        .dispatch(prep1, 1, t1, Instant::now(), 0.2, 0.0)
        .unwrap();
    pipeline.drain_in_flight(|_, _| {}).unwrap();
    let seed_metrics = pipeline.last_metrics().unwrap();
    assert!(
        seed_metrics.render_and_pace_ms >= 50.0,
        "seed frame should record >= 50 ms worker time, got {}",
        seed_metrics.render_and_pace_ms
    );

    // 2) Early wake inside wait_pacing_budget: budget >= 49 ms, worker finishes in ~5 ms + render.
    let slot2 = pipeline.take_slot().unwrap();
    let prep2 = OwnedPreparedFrame::prepare(slot2).unwrap();
    let t2 = make_offscreen_target(&device, format, width, height, "pace-2");
    pipeline
        .dispatch(prep2, 2, t2, Instant::now(), 0.2, 0.0)
        .unwrap();
    let mut completed_in_wait = false;
    let waited_early = pipeline
        .wait_pacing_budget(|_done, _m| {
            completed_in_wait = true;
        })
        .unwrap();
    assert!(
        completed_in_wait,
        "fast worker must invoke on_completed inside wait_pacing_budget (early wake)"
    );
    assert!(
        waited_early > 1.0 && waited_early < seed_metrics.render_and_pace_ms,
        "early wake should reflect real wait strictly below full budget (got {waited_early} ms vs seed {} ms)",
        seed_metrics.render_and_pace_ms
    );
    assert!(!pipeline.has_in_flight());
    assert_eq!(pipeline.free_slot_count(), OVERLAP_FRAME_SLOTS);

    // 3) Failed job delivered inside wait_pacing_budget returns Err("E-OVERLAY") and
    //    leaves last_metrics unpoisoned (re-seed with 55 ms Frame 1 so budget is >= 49 ms).
    let slot_reseed = pipeline.take_slot().unwrap();
    pipeline
        .dispatch(
            OwnedPreparedFrame::prepare(slot_reseed).unwrap(),
            1,
            make_offscreen_target(&device, format, width, height, "pace-reseed"),
            Instant::now(),
            0.2,
            0.0,
        )
        .unwrap();
    pipeline.drain_in_flight(|_, _| {}).unwrap();
    let last_healthy = pipeline.last_metrics().unwrap();

    let slot_err = pipeline.take_slot().unwrap();
    pipeline
        .dispatch(
            OwnedPreparedFrame::prepare(slot_err).unwrap(),
            4,
            make_offscreen_target(&device, format, width, height, "pace-err"),
            Instant::now(),
            0.2,
            0.0,
        )
        .unwrap();
    let mut called_on_wait_err = false;
    let err = pipeline
        .wait_pacing_budget(|_, _| {
            called_on_wait_err = true;
        })
        .unwrap_err();
    assert_eq!(err.code, "E-OVERLAY");
    assert!(!called_on_wait_err);
    assert!(!pipeline.has_in_flight());
    assert_eq!(pipeline.free_slot_count(), OVERLAP_FRAME_SLOTS);
    assert_eq!(
        pipeline.last_metrics(),
        Some(last_healthy),
        "failed job delivered via wait_pacing_budget must not poison last_metrics"
    );
    drop(pipeline);

    // 4) Timeout inside wait_pacing_budget (RecvTimeoutError::Timeout keeps in_flight == true
    //    and free_slot_count == 1 without invoking on_completed).
    let r_timeout = Renderer::from_device(
        device.clone(),
        queue.clone(),
        summary.clone(),
        format,
        render_cfg,
    )
    .unwrap();
    let (gate_tx, gate_rx) = mpsc::channel::<()>();
    let gate_rx = Arc::new(std::sync::Mutex::new(Some(gate_rx)));
    let mut p_timeout = OverlappedRenderPipeline::<OffscreenTarget, u64>::new(
        r_timeout,
        OverlapConfig {
            max_in_flight: 2,
            pacing: OverlapPacingPolicy::BoundedLatencyWait {
                margin_ms: 0.0,
                max_wait_ms: 8.0,
            },
        },
        move |ctx| match *ctx.payload {
            1 => {
                std::thread::sleep(Duration::from_millis(20));
                Ok(())
            }
            2 => {
                if let Some(rx) = gate_rx.lock().unwrap().take() {
                    rx.recv_timeout(Duration::from_secs(5))
                        .expect("test did not release timeout gate");
                }
                Ok(())
            }
            _ => Ok(()),
        },
    )
    .unwrap();

    // Seed p_timeout last_metrics so budget == max_wait_ms (8.0 ms).
    let s_a = p_timeout.take_slot().unwrap();
    p_timeout
        .dispatch(
            OwnedPreparedFrame::prepare(s_a).unwrap(),
            1,
            make_offscreen_target(&device, format, width, height, "t-seed"),
            Instant::now(),
            0.2,
            0.0,
        )
        .unwrap();
    p_timeout.drain_in_flight(|_, _| {}).unwrap();

    // Dispatch blocked Frame 2 -> wait_pacing_budget MUST hit RecvTimeoutError::Timeout!
    let s_b = p_timeout.take_slot().unwrap();
    p_timeout
        .dispatch(
            OwnedPreparedFrame::prepare(s_b).unwrap(),
            2,
            make_offscreen_target(&device, format, width, height, "t-block"),
            Instant::now(),
            0.2,
            0.0,
        )
        .unwrap();
    let mut called_on_timeout = false;
    let waited_to = p_timeout
        .wait_pacing_budget(|_, _| {
            called_on_timeout = true;
        })
        .unwrap();
    assert!(!called_on_timeout, "timeout must not invoke on_completed");
    assert!(
        waited_to >= 6.0,
        "timeout branch must sleep ~max_wait_ms (8 ms), got {waited_to} ms"
    );
    assert!(p_timeout.has_in_flight());
    assert_eq!(p_timeout.free_slot_count(), 1);
    gate_tx.send(()).unwrap();
    let mut completed_after_release = false;
    p_timeout
        .drain_in_flight(|_, _| {
            completed_after_release = true;
        })
        .unwrap();
    assert!(completed_after_release);
    assert_eq!(p_timeout.free_slot_count(), OVERLAP_FRAME_SLOTS);
    drop(p_timeout);

    // --- Part B: max_in_flight: 1 end-to-end overlay-paced bit-exact parity ---
    let mut app = App::new();
    app.tick_hz = 60;
    let frames = 4usize;

    let (sd, sq, ss) = request_headless_device("serial-mif1-device");
    let mut s_ren = Renderer::from_device(sd.clone(), sq.clone(), ss, format, render_cfg).unwrap();
    let mut s_ov = BadgeOverlayRenderer::new();
    let mut s_sim = app.build(&Config::default()).unwrap();
    let mut s_out = Vec::with_capacity(frames);
    let mut s_frame = Frame::default();
    for _ in 0..frames {
        s_sim.step().unwrap();
        let badge = populate_test_scene(&s_sim, &mut s_frame).unwrap();
        let tgt = make_offscreen_target(&sd, format, width, height, "s-mif1");
        let view = tgt
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        s_ren
            .render_to_view(&s_frame, &view, width, height)
            .unwrap();
        s_ov.draw(&sd, &sq, &view, format, width, height, badge)
            .unwrap();
        s_out.push(readback_rgba8(&sd, &sq, &tgt.texture, width, height));
    }

    let (od, oq, os) = request_headless_device("overlap-mif1-device");
    let o_ren = Renderer::from_device(od.clone(), oq.clone(), os, format, render_cfg).unwrap();
    let mut o_ov = BadgeOverlayRenderer::new();
    let mut mif1 = OverlappedRenderPipeline::<OffscreenTarget, HudBadgeSnapshot>::new(
        o_ren,
        OverlapConfig {
            max_in_flight: 1,
            pacing: OverlapPacingPolicy::Immediate,
        },
        move |ctx| {
            assert_eq!(ctx.frame_tick, ctx.payload.tick);
            o_ov.draw(
                ctx.device,
                ctx.queue,
                ctx.view,
                ctx.format,
                ctx.width,
                ctx.height,
                *ctx.payload,
            )
        },
    )
    .unwrap();
    let mut o_sim = app.build(&Config::default()).unwrap();
    let mut o_out = Vec::with_capacity(frames);
    let mut o_metrics = Vec::with_capacity(frames);
    for idx in 0..frames {
        let sample_start = Instant::now();
        o_sim.step().unwrap();
        let mut slot = mif1.take_slot().unwrap();
        let badge = populate_test_scene(&o_sim, &mut slot).unwrap();
        let prep = OwnedPreparedFrame::prepare(slot).unwrap();
        let prep_ms = sample_start.elapsed().as_secs_f64() * 1000.0;
        mif1.drain_in_flight(|done, m| {
            o_out.push(readback_rgba8(
                &od,
                &oq,
                &done.texture,
                done.width,
                done.height,
            ));
            o_metrics.push(m);
        })
        .unwrap();
        let tgt = make_offscreen_target(&od, format, width, height, &format!("o-mif1-{idx}"));
        mif1.dispatch(prep, badge, tgt, sample_start, prep_ms, 0.0)
            .unwrap();
    }
    mif1.drain_gpu(|done, m| {
        o_out.push(readback_rgba8(
            &od,
            &oq,
            &done.texture,
            done.width,
            done.height,
        ));
        o_metrics.push(m);
    })
    .unwrap();
    assert_eq!(o_out.len(), frames);
    for i in 0..frames {
        assert_eq!(o_out[i], s_out[i], "max_in_flight=1 frame {i} mismatch");
        assert!(o_metrics[i].render_and_pace_ms > 0.0);
    }
}

#[test]
fn overlapped_scene_scale_validation_formats_hud_hdr_transparency_and_blit_error() {
    use {
        Instance as I, Material as M, OffscreenTarget as Ot, OverlapConfig as Oc,
        OverlappedRenderPipeline as Orp, Primitive as P, wgpu::TextureFormat as F,
    };
    let canon = |p: &[u8], f| {
        if matches!(f, F::Bgra8UnormSrgb | F::Bgra8Unorm) {
            [p[2], p[1], p[0], p[3]]
        } else {
            [p[0], p[1], p[2], p[3]]
        }
    };
    let premul = |px: &[u8], fmt: F| {
        assert_eq!(canon(&px[0..4], fmt), [0, 0, 0, 0]);
        let (mut op, mut tr) = (0usize, 0usize);
        for p in px.as_chunks::<4>().0 {
            let [r, g, b, a] = canon(p, fmt);
            let ok = if fmt.has_srgb_suffix() {
                let lin = |x: u8| {
                    let s = f64::from(x) / 255.0;
                    if s <= 0.04045 {
                        s / 12.92
                    } else {
                        scrim_math::dmath::powf(((s + 0.055) / 1.055) as f32, 2.4) as f64
                    }
                };
                [r, g, b]
                    .into_iter()
                    .all(|c| lin(c) <= f64::from(a) / 255.0 + 0.01)
            } else {
                [r, g, b].into_iter().all(|c| c <= a.saturating_add(1))
            };
            assert!(ok, "premul {fmt:?}: [{r},{g},{b},{a}]");
            op += usize::from(a == 255);
            tr += usize::from(a > 0 && a < 255);
        }
        assert!(op > 500 && tr > 100);
    };
    let scene = |sim: &Sim, hdr, tbg| {
        let mut f = Frame::default();
        f.reset_from_sim(sim).unwrap();
        (f.camera.eye, f.camera.target, f.camera.fov_y_deg) =
            (Vec3::new(0.0, 0.85, 3.6), Vec3::new(0.0, 0.45, 0.0), 46.0);
        (f.post_fx.hdr_pipeline, f.environment.transparent_background) = (hdr, tbg);
        let m = M::matte(0.95, 0.22, 0.14, 0.35);
        f.instances.push(I::new(
            1,
            "p",
            P::cube(1.15, 1.85, 0.6),
            Vec3::new(-0.35, 0.5, 0.0),
            m,
        ));
        if tbg {
            let mut g = M::matte(0.18, 0.82, 0.92, 0.25);
            g.albedo[3] = 0.5;
            let i = I::new(2, "g", P::cube(0.9, 1.2, 0.2), Vec3::new(0.6, 0.5, 0.5), g);
            f.instances.push(i.with_cast_shadow(false));
        }
        f
    };
    let (dev, q, sum) = request_headless_device("overlap-scene-scale-device");
    let rc = |width, height| RenderConfig {
        width,
        height,
        shadow_size: 128,
        backend: BackendPref::Auto,
    };
    let mk_r = |d: &wgpu::Device, qq: &wgpu::Queue, s: &AdapterSummary, fmt, w, h| {
        Renderer::from_device(d.clone(), qq.clone(), s.clone(), fmt, rc(w, h)).unwrap()
    };
    let mk_t = |d: &wgpu::Device, fmt, w, h| make_offscreen_target(d, fmt, w, h, "s");
    fn disp<T: OverlappedTarget, H: Send + 'static>(
        p: &mut Orp<T, H>,
        f: Option<&Frame>,
        pay: H,
        t: T,
    ) {
        let mut s = p.take_slot().unwrap();
        if let Some(fr) = f {
            s.clone_from(fr);
        }
        p.dispatch(
            OwnedPreparedFrame::prepare(s).unwrap(),
            pay,
            t,
            Instant::now(),
            0.1,
            0.0,
        )
        .unwrap();
    }
    let run = |p: &mut Orp<Ot, bool>, f, pay, fmt, w, h| {
        disp(p, Some(f), pay, mk_t(&dev, fmt, w, h));
        let mut px = Vec::new();
        p.drain_gpu(|d, _| px = readback_rgba8(&dev, &q, &d.texture, w, h))
            .unwrap();
        px
    };
    let mut app = App::new();
    app.tick_hz = 60;
    let sim = app.build(&Config::default()).unwrap();
    let (sim_hash, hdr, tbg) = (
        sim.hash().unwrap(),
        scene(&sim, true, false),
        scene(&sim, false, true),
    );
    let (hdr_ir_hash, srgb, bgra) = (hdr.ir_hash().unwrap(), F::Rgba8UnormSrgb, F::Bgra8UnormSrgb);
    for bad in [
        0.0,
        -0.0,
        -0.25,
        1.0001,
        2.0,
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
    ] {
        let r = mk_r(&dev, &q, &sum, srgb, 64, 36);
        assert_eq!(
            Orp::<Ot, ()>::with_scene_scale(r, Oc::default(), bad, |_| Ok(()))
                .err()
                .unwrap()
                .code,
            "E-USAGE"
        );
    }
    let (sw, sh, scale, cw, ch) = (160u32, 90u32, 0.5_f32, 80u32, 45u32);
    let (cx, cy) = (sw / 2, sh / 2);
    for fmt in [bgra, srgb, F::Bgra8Unorm, F::Rgba8Unorm] {
        let (mut rr, rt) = (mk_r(&dev, &q, &sum, fmt, sw, sh), mk_t(&dev, fmt, sw, sh));
        rr.render_to_view(&hdr, &rt.create_view(), sw, sh).unwrap();
        let ref_px = readback_rgba8(&dev, &q, &rt.texture, sw, sh);
        for ns in [1.0_f32, 0.9999_f32] {
            let r = mk_r(&dev, &q, &sum, fmt, sw, sh);
            let mut p = Orp::<Ot, bool>::with_scene_scale(r, Oc::default(), ns, move |c| {
                assert_eq!((c.width, c.height), (sw, sh));
                Ok(())
            })
            .unwrap();
            assert!(p.scene_scale() == ns && run(&mut p, &hdr, false, fmt, sw, sh) == ref_px);
        }
        let mut sr = mk_r(&dev, &q, &sum, fmt, cw, ch);
        let ws = sr.warm_passes(&hdr).unwrap();
        assert!(
            ws.target_size == [cw, ch] && !ws.is_noop() && sr.warm_passes(&hdr).unwrap().is_noop()
        );
        let calls = Arc::new(AtomicUsize::new(0));
        let cc = calls.clone();
        #[cfg(feature = "ui")]
        let mut ui = scrim_platform::UiOverlayRenderer::new();
        let mut pipe = Orp::<Ot, bool>::with_scene_scale(sr, Oc::default(), scale, move |ctx| {
            cc.fetch_add(1, Ordering::SeqCst);
            if !*ctx.payload { return Ok(()); }
            assert_eq!((ctx.width, ctx.height), (sw, sh));
            #[cfg(feature = "ui")]
            {
                use scrim_ui::{NodeId, QuadKind, TextureRef, UiAssets, UiDisplayList, UiQuad, UiRect};
                let mut dl = UiDisplayList::with_preallocated_capacity();
                dl.clear(ctx.width as f32, ctx.height as f32);
                let q = UiQuad { rect: UiRect::new(cx as f32, cy as f32, 1.0, 1.0), uv: [0.0; 4], fill: [255, 64, 0, 255], border: [0; 4], border_width: 0.0, corner_radius: 0.0, param0: 0.0, param1: 0.0, param2: 0.0, kind: QuadKind::Rect, node: NodeId(0) };
                dl.push_quad(UiRect::new(0.0, 0.0, ctx.width as f32, ctx.height as f32), TextureRef::None, q)?;
                let st = ui.render_snapshot_overlay(ctx, &dl, &UiAssets::default(), None)?;
                assert!(st.drew_pass && (st.raster_width, st.raster_height) == (sw, sh));
                Ok(())
            }
            #[cfg(not(feature = "ui"))]
            {
                // Match sRGB-encoded G=64 on *Srgb targets and raw 64/255 on *Unorm targets.
                let g = if ctx.format.has_srgb_suffix() { 0.05127 } else { 64.0 / 255.0 };
                let wgsl = format!("@vertex fn vs(@builtin(vertex_index) v: u32)->@builtin(position) vec4<f32>{{return vec4<f32>(f32(i32(v&1u)*4-1),f32(1-i32(v&2u)*2),0.0,1.0);}}@fragment fn fs()->@location(0) vec4<f32>{{return vec4<f32>(1.0,{g},0.0,1.0);}}");
                let sh = ctx.device.create_shader_module(wgpu::ShaderModuleDescriptor { label: None, source: wgpu::ShaderSource::Wgsl(wgsl.into()) });
                let pl = ctx.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: None, bind_group_layouts: &[], immediate_size: 0 });
                let tgt = wgpu::ColorTargetState { format: ctx.format, blend: Some(wgpu::BlendState::REPLACE), write_mask: wgpu::ColorWrites::ALL };
                let p = ctx.device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: None, layout: Some(&pl),
                    vertex: wgpu::VertexState { module: &sh, entry_point: Some("vs"), compilation_options: Default::default(), buffers: &[] },
                    fragment: Some(wgpu::FragmentState { module: &sh, entry_point: Some("fs"), compilation_options: Default::default(), targets: &[Some(tgt)] }),
                    primitive: Default::default(), depth_stencil: None, multisample: Default::default(), multiview_mask: None, cache: None,
                });
                let mut enc = ctx.device.create_command_encoder(&Default::default());
                let att = wgpu::RenderPassColorAttachment { view: ctx.view, depth_slice: None, resolve_target: None, ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store } };
                { let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor { color_attachments: &[Some(att)], ..Default::default() }); pass.set_scissor_rect(cx, cy, 1, 1); pass.set_pipeline(&p); pass.draw(0..3, 0..1); }
                ctx.queue.submit([enc.finish()]);
                Ok(())
            }
        }).unwrap();
        let base_px = run(&mut pipe, &hdr, false, fmt, sw, sh);
        assert_ne!(base_px, ref_px);
        let hud_px = run(&mut pipe, &hdr, true, fmt, sw, sh);
        let [r, g, b, a] = canon(&hud_px[((cy * sw + cx) * 4) as usize..][..4], fmt);
        assert!(
            r > 240 && (40..90).contains(&g) && b < 15 && a == 255,
            "{fmt:?}"
        );
        for (nx, ny) in [(cx - 1, cy), (cx + 1, cy), (cx, cy - 1), (cx, cy + 1)] {
            let o = ((ny * sw + nx) * 4) as usize;
            assert_eq!(&hud_px[o..o + 4], &base_px[o..o + 4]);
        }
        premul(&run(&mut pipe, &tbg, false, fmt, sw, sh), fmt);
        if fmt == srgb {
            assert!(
                run(&mut pipe, &hdr, false, srgb, 145, 83)
                    .iter()
                    .any(|&v| v > 0)
            );
            let (healthy, cb) = (pipe.last_metrics().unwrap(), calls.load(Ordering::SeqCst));
            let (odev, _, _) = request_headless_device("overlap-scale-other-device");
            let mut bd_t = mk_t(&dev, srgb, 160, 90);
            bd_t.width = 100;
            for t in [mk_t(&dev, bgra, 160, 90), bd_t, mk_t(&odev, srgb, 160, 90)] {
                disp(&mut pipe, None, false, t);
                assert_eq!(
                    pipe.drain_in_flight(|_, _| {}).unwrap_err().code,
                    "E-RENDER"
                );
            }
            assert!(calls.load(Ordering::SeqCst) == cb && pipe.last_metrics() == Some(healthy));
        }
    }
    struct Md(Ot, bool);
    impl OverlappedTarget for Md {
        fn create_view(&self) -> wgpu::TextureView {
            let v = self.0.create_view();
            if self.1 {
                self.0.texture.destroy();
            }
            v
        }
        fn format(&self) -> F {
            self.0.format()
        }
        fn width(&self) -> u32 {
            self.0.width()
        }
        fn height(&self) -> u32 {
            self.0.height()
        }
    }
    let (bd, bq, bs) = request_headless_device("overlap-blit-err-device");
    let (hits, bcalls) = (Arc::new(AtomicUsize::new(0)), Arc::new(AtomicUsize::new(0)));
    let (hcb, bcb) = (hits.clone(), bcalls.clone());
    bd.on_uncaptured_error(Arc::new(move |_| {
        hcb.fetch_add(1, Ordering::SeqCst);
    }));
    let mut bp = Orp::<Md, ()>::with_scene_scale(
        mk_r(&bd, &bq, &bs, srgb, 80, 45),
        Oc::default(),
        0.5,
        move |_| {
            bcb.fetch_add(1, Ordering::SeqCst);
            Ok(())
        },
    )
    .unwrap();
    disp(&mut bp, Some(&hdr), (), Md(mk_t(&bd, srgb, 160, 90), false));
    bp.drain_in_flight(|_, _| {}).unwrap();
    let (bm, bc) = (bp.last_metrics().unwrap(), bcalls.load(Ordering::SeqCst));
    assert_eq!(hits.load(Ordering::SeqCst), 0);
    disp(&mut bp, Some(&hdr), (), Md(mk_t(&bd, srgb, 160, 90), true));
    let mut done = false;
    let err = bp.drain_in_flight(|_, _| done = true).unwrap_err();
    let ok = err.code == "E-RENDER"
        && err.message.contains("scene scale blit")
        && hits.load(Ordering::SeqCst) >= 1
        && !done;
    assert!(ok && bcalls.load(Ordering::SeqCst) == bc && !bp.has_in_flight());
    assert!(bp.free_slot_count() == OVERLAP_FRAME_SLOTS && bp.last_metrics() == Some(bm));
    drop(bp);
    let rr = mk_r(&dev, &q, &sum, srgb, 999, 100);
    let mut rp = Orp::<Ot, ()>::with_scene_scale(rr, Oc::default(), 0.999, |_| Ok(())).unwrap();
    disp(&mut rp, Some(&hdr), (), mk_t(&dev, srgb, 1000, 100));
    rp.drain_gpu(|_, _| {}).unwrap();
    disp(&mut rp, Some(&hdr), (), mk_t(&dev, srgb, 100, 100));
    let mut rpx = Vec::new();
    rp.drain_gpu(|d, _| rpx = readback_rgba8(&dev, &q, &d.texture, 100, 100))
        .unwrap();
    let mut rref = mk_r(&dev, &q, &sum, srgb, 100, 100);
    let rt = mk_t(&dev, srgb, 100, 100);
    rref.render_to_view(&hdr, &rt.create_view(), 100, 100)
        .unwrap();
    assert_eq!(rpx, readback_rgba8(&dev, &q, &rt.texture, 100, 100));
    assert!(sim.hash().unwrap() == sim_hash && hdr.ir_hash().unwrap() == hdr_ir_hash);
}
