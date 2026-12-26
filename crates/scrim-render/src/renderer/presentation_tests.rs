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
    assert!(
        Renderer::from_device(
            base.device.clone(),
            other.queue.clone(),
            base.adapter_summary.clone(),
            Rgba8Unorm,
            cfg
        )
        .is_err()
    );
    assert!(
        other
            .render_to_view(&frame, &base.color_view, cfg.width, cfg.height)
            .is_err()
    );
    let mut wrong_info = base.adapter_summary.clone();
    wrong_info.name.push('!');
    assert!(
        Renderer::from_device(
            base.device.clone(),
            base.queue.clone(),
            wrong_info,
            Rgba8Unorm,
            cfg
        )
        .is_err()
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
    assert!(create(Depth32Float).is_err());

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
        assert!(renderer.render_to_view(&frame, &transient, 96, 32).is_err());
        for (width, height) in [(0, 32), (96, 0), (96, 33), (MAX_DIMENSION + 1, 32)] {
            assert_eq!(
                renderer
                    .render_to_view(&frame, &target, width, height)
                    .unwrap_err()
                    .code,
                "E-RENDER"
            );
        }
        let wrong = view(96, 32, Depth32Float, usage);
        assert!(renderer.render_to_view(&frame, &wrong, 96, 32).is_err());
        let wrong = view(96, 32, format, wgpu::TextureUsages::TEXTURE_BINDING);
        assert!(renderer.render_to_view(&frame, &wrong, 96, 32).is_err());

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
        assert!(diff.max_channel_diff <= 2, "{format:?}: {diff:?}");
        let mut glass = frame.clone();
        glass.instances[0].material.albedo[3] = 0.45;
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
