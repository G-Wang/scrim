//! End-to-end GPU and CLI tests for Issue #74: opt-in CPU preparation breakdown
//! and optional non-blocking GPU pass timestamp reporting (`FrameTimingReport`).

use super::{BackendPref, GpuTimingStatus, MIN_SHADOW_SIZE, RenderConfig, Renderer, post_fx_tests};
use crate::ir::{
    Camera, DirectionalLight, Frame, Instance, Material, PostFxConfig, PreparedFrame, Primitive,
};
use crate::multiview::{
    InstanceSelection, MultiviewCapture, MultiviewConfig, ViewCamera, ViewSpec,
};
use scrim_core::glam::Vec3;

fn test_cfg(width: u32, height: u32) -> RenderConfig {
    RenderConfig {
        width,
        height,
        shadow_size: MIN_SHADOW_SIZE,
        backend: if cfg!(target_os = "macos") {
            BackendPref::Auto
        } else {
            BackendPref::Software
        },
    }
}

fn sample_scene() -> Frame {
    Frame {
        camera: Camera {
            eye: Vec3::new(0.0, 2.5, 5.5),
            target: Vec3::ZERO,
            up: Vec3::Y,
            fov_y_deg: 48.0,
            near: 0.1,
            far: 80.0,
        },
        sun: DirectionalLight {
            direction: Vec3::new(-0.4, -0.85, -0.35).normalize(),
            color: [1.0, 0.96, 0.9],
            intensity: 2.0,
            casts_shadow: true,
            shadow_bounds: None,
            shadow_bias: None,
            shadow_cascade: None,
            light_filter: None,
        },
        post_fx: PostFxConfig {
            hdr_pipeline: true,
            ..PostFxConfig::default()
        },
        instances: vec![
            Instance::new(
                1,
                "ground",
                Primitive::plane(6.0, 6.0),
                Vec3::new(0.0, -0.5, 0.0),
                Material::matte(0.5, 0.5, 0.5, 0.8),
            ),
            Instance::new(
                2,
                "cube",
                Primitive::cube(0.5, 0.5, 0.5),
                Vec3::new(0.0, 0.2, 0.0),
                Material::matte(0.85, 0.35, 0.25, 0.6),
            ),
        ],
        ..Frame::default()
    }
}

#[test]
fn timing_is_opt_in_bit_exact_and_unavailable_on_default_features_empty_device() {
    let mut renderer = Renderer::new(test_cfg(96, 64)).unwrap();
    assert!(!renderer.timing_enabled());
    assert!(!renderer.gpu_timestamps_supported());
    assert_eq!(renderer.last_frame_timing(), None);

    let frame = sample_scene();
    let img_off = renderer.render(&frame).unwrap();
    let stats_off = renderer.last_render_stats().unwrap().clone();
    assert_eq!(
        renderer.last_frame_timing(),
        None,
        "timing must stay None when disabled"
    );

    // Enable opt-in timing + benchmark context: pixels and FrameRenderStats stay bit-exact!
    renderer.set_timing_enabled(true);
    renderer.set_timing_context(2, Some(2));
    assert!(renderer.timing_enabled());
    let img_on = renderer.render(&frame).unwrap();
    let stats_on = renderer.last_render_stats().unwrap().clone();
    assert_eq!(
        img_on.rgba(),
        img_off.rgba(),
        "pixels with timing enabled must match timing disabled bit-for-bit"
    );
    assert_eq!(stats_on.main_draws, stats_off.main_draws);
    assert_eq!(stats_on.shadow_draws, stats_off.shadow_draws);

    let t1 = renderer.last_frame_timing().unwrap().clone();
    assert_eq!(t1.frame_seq, 1);
    assert_eq!(t1.sample_count, 1);
    assert_eq!(t1.target_size, [96, 64]);
    assert_eq!(t1.warmup_frames, 2);
    assert_eq!(t1.frames_in_flight_policy, Some(2));
    assert_eq!(t1.backend, renderer.adapter_summary().backend);
    assert_eq!(t1.cpu_clock_available, scrim_core::time::HAS_CLOCK);
    assert!(t1.cpu.validate_ms >= 0.0 && t1.cpu.validate_ms.is_finite());
    assert!(t1.cpu.bounds_and_cull_ms >= 0.0 && t1.cpu.bounds_and_cull_ms.is_finite());
    assert!(t1.cpu.upload_prep_ms >= 0.0 && t1.cpu.upload_prep_ms.is_finite());
    assert!(t1.cpu.encode_ms >= 0.0 && t1.cpu.encode_ms.is_finite());
    assert!(t1.cpu.submit_ms >= 0.0 && t1.cpu.submit_ms.is_finite());
    assert!(t1.cpu.wait_ms >= 0.0 && t1.cpu.wait_ms.is_finite());
    assert!(t1.cpu.readback_ms >= t1.cpu.wait_ms && t1.cpu.readback_ms.is_finite());
    assert!(t1.cpu.total_wall_ms >= 0.0 && t1.cpu.total_wall_ms.is_finite());

    // Default `Renderer::new` requests `Features::empty()` -> GPU timing reports Unavailable
    // with explicit reason and `total_gpu_busy_ms == None` (never conflated with 0.0).
    assert_eq!(t1.gpu.status, GpuTimingStatus::Unavailable);
    assert_eq!(t1.gpu.total_gpu_busy_ms, None);
    assert!(t1.gpu.unavailable_reason.is_some());
    assert!(renderer.poll_gpu_timings().is_empty());

    // Host `render_to_view_prepared` has validate_ms == 0, wait_ms == 0, readback_ms == 0.
    let prepared = PreparedFrame::prepare(&frame).unwrap();
    let (target_tex, target_view) =
        post_fx_tests::make_target(&renderer.device, renderer.target_format, 96, 64);
    renderer
        .render_to_view_prepared(&prepared, &target_view, 96, 64)
        .unwrap();
    let t2 = renderer.last_frame_timing().unwrap().clone();
    assert_eq!(t2.frame_seq, 2);
    assert_eq!(t2.sample_count, 2);
    assert_eq!(t2.cpu.validate_ms, 0.0);
    assert_eq!(t2.cpu.wait_ms, 0.0);
    assert_eq!(t2.cpu.readback_ms, 0.0);
    assert!(t2.cpu.total_wall_ms >= 0.0 && t2.cpu.total_wall_ms.is_finite());
    let host_img = renderer
        .readback(
            renderer.device.create_command_encoder(&Default::default()),
            &target_tex,
        )
        .unwrap();
    assert_eq!(host_img.rgba(), img_off.rgba());

    // Rejected frame must preserve prior `last_frame_timing()` untouched.
    let mut invalid = frame.clone();
    invalid.camera.fov_y_deg = 0.0;
    assert!(renderer.render(&invalid).is_err());
    assert_eq!(renderer.last_frame_timing(), Some(&t2));

    // MultiviewCapture updates timing cleanly across views.
    let mut mv = MultiviewCapture::new(MultiviewConfig {
        selection: InstanceSelection::Ids(vec![1, 2]),
        isolate: false,
        views: vec![
            ViewSpec {
                name: "v0".into(),
                camera: ViewCamera::Absolute(frame.camera.clone()),
            },
            ViewSpec {
                name: "v1".into(),
                camera: ViewCamera::Absolute(Camera {
                    eye: Vec3::new(4.0, 2.5, 4.0),
                    ..frame.camera.clone()
                }),
            },
        ],
        width: 96,
        height: 64,
        max_ticks: 1,
        cols: 2,
        pad: 0,
    })
    .unwrap();
    mv.capture_frame(&mut renderer, &frame).unwrap();
    let t3 = renderer.last_frame_timing().unwrap().clone();
    assert_eq!(t3.frame_seq, 3);
    assert_eq!(t3.sample_count, 3);

    // Toggling timing back off preserves the prior completed report and stops incrementing counters.
    renderer.set_timing_enabled(false);
    assert!(!renderer.timing_enabled());
    let img_after_off = renderer.render(&frame).unwrap();
    assert_eq!(img_after_off.rgba(), img_off.rgba());
    assert_eq!(renderer.last_frame_timing(), Some(&t3));
}

// Only block in tests. The last CPU frame can carry an older GPU result,
// including a different camera from the same multiview submission.
pub(super) fn completed_gpu(r: &mut Renderer, view: usize) -> super::GpuTimingReport {
    let frame = r.last_frame_timing().unwrap();
    let seq = frame.frame_seq;
    let mut gpu = frame.gpu.clone();
    let matches =
        |g: &super::GpuTimingReport| g.frame_seq == Some(seq) && g.view_index == Some(view);
    // On Metal a first poll can submit the resolve. The next one maps it.
    for _ in 0..2 {
        if matches(&gpu) && gpu.status != GpuTimingStatus::Pending {
            break;
        }
        r.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        if let Some(done) = r.poll_gpu_timings().into_iter().find(matches) {
            gpu = done;
        }
    }
    assert_eq!(gpu.frame_seq, Some(seq), "{gpu:?}");
    assert_eq!(gpu.view_index, Some(view), "{gpu:?}");
    assert_eq!(gpu.status, GpuTimingStatus::Ready, "{gpu:?}");
    assert_eq!(gpu.unavailable_reason, None);
    assert!(!gpu.truncated);
    gpu
}

fn check_completed_passes(r: &mut Renderer, seq: u64) {
    let frame = r.last_frame_timing().unwrap();
    assert_eq!(frame.frame_seq, seq);
    if !r.gpu_timestamps_supported() {
        assert_eq!(frame.gpu.status, GpuTimingStatus::Unavailable);
        assert_eq!(frame.gpu.total_gpu_busy_ms, None);
        assert!(frame.gpu.unavailable_reason.is_some());
        return;
    }
    let gpu = completed_gpu(r, 0);
    let names: Vec<_> = gpu.passes.iter().map(|p| p.pass_name.as_str()).collect();
    for expected in ["sun_shadow", "main", "composite"] {
        assert!(names.contains(&expected), "missing {expected} in {gpu:?}");
    }
    let busy = gpu.total_gpu_busy_ms.unwrap();
    let sum: f64 = gpu.passes.iter().map(|p| p.duration_ms).sum();
    assert!(busy >= 0.0 && busy.is_finite());
    assert!(busy <= sum + 1e-6, "merged duration {busy} exceeds {sum}");
}

#[test]
fn opt_in_gpu_timestamps_constructor_records_valid_intervals_or_unavailable_cleanly() {
    let mut r_default = Renderer::new(test_cfg(96, 64)).unwrap();
    let mut r_ts = Renderer::new_with_gpu_timestamps(test_cfg(96, 64)).unwrap();
    r_ts.set_timing_enabled(true);

    let frame = sample_scene();
    let img_default = r_default.render(&frame).unwrap();
    let img_ts = r_ts.render(&frame).unwrap();
    assert_eq!(
        img_ts.rgba(),
        img_default.rgba(),
        "GPU timestamp queries must never alter rendered pixels"
    );

    let rep = r_ts.last_frame_timing().unwrap().clone();
    check_completed_passes(&mut r_ts, 1);

    // Host `render_to_view_prepared` submits non-blockingly and exposes `poll_gpu_timings()`.
    let prepared = PreparedFrame::prepare(&frame).unwrap();
    let (_target_tex, target_view) =
        post_fx_tests::make_target(&r_ts.device, r_ts.target_format, 96, 64);
    r_ts.render_to_view_prepared(&prepared, &target_view, 96, 64)
        .unwrap();
    check_completed_passes(&mut r_ts, 2);
    let host_rep = r_ts.last_frame_timing().unwrap();
    assert_eq!(host_rep.frame_seq, 2);
    assert_eq!(host_rep.cpu.wait_ms, 0.0);
    assert_eq!(host_rep.cpu.readback_ms, 0.0);

    // Serde round-trip of FrameTimingReport preserves exact fields.
    let json = serde_json::to_string(&rep).unwrap();
    let rt: crate::FrameTimingReport = serde_json::from_str(&json).unwrap();
    assert_eq!(rt, rep);
}
