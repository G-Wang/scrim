//! A moving off-camera caster must not change the projection on the visible floor.
use super::*;
use crate::{InstanceSelection, Material, MultiviewCapture, MultiviewConfig, ViewCamera, ViewSpec};

fn courtyard() -> Frame {
    let mut frame = Frame::default();
    frame.camera.eye = Vec3::new(0.0, 2.0, 2.0);
    frame.camera.target = Vec3::ZERO;
    frame.environment.fog_density = 0.0;
    frame.instances = vec![
        Instance::new(
            1,
            "floor",
            Primitive::plane(5.0, 5.0),
            Vec3::ZERO,
            Material::default(),
        ),
        Instance::new(
            2,
            "block",
            Primitive::cube(0.64, 0.72, 0.35),
            Vec3::Y * 0.72,
            Material::default(),
        ),
        Instance::new(
            3,
            "distant",
            Primitive::cube(0.4, 1.0, 0.4),
            Vec3::new(10.0, 1.0, 0.0),
            Material::default(),
        ),
    ];
    frame
}

fn check_views(r: &mut Renderer, f: &Frame, expected: &RenderedImage) {
    let RenderConfig { width, height, .. } = r.config();
    let (tex, target) = post_fx_tests::make_target(&r.device, r.target_format, width, height);
    r.render_to_view(f, &target, width, height).unwrap();
    let image = r
        .readback(r.device.create_command_encoder(&Default::default()), &tex)
        .unwrap();
    assert!(image.diff(expected).unwrap().exact_match, "host target");

    // The isolated selection omits the distant caster, so a refit here would
    // silently shift the shadow even when both paths use the same camera.
    let side = Camera {
        eye: Vec3::new(-2.0, 2.0, 0.0),
        ..f.camera.clone()
    };
    let mut mv = MultiviewCapture::new(MultiviewConfig {
        selection: InstanceSelection::Ids(vec![1, 2]),
        isolate: true,
        views: vec![
            ViewSpec {
                name: "front".into(),
                camera: ViewCamera::Absolute(f.camera.clone()),
            },
            ViewSpec {
                name: "side".into(),
                camera: ViewCamera::Absolute(side.clone()),
            },
        ],
        width,
        height,
        max_ticks: 1,
        cols: 2,
        pad: 0,
    })
    .unwrap();
    mv.capture_frame(r, f).unwrap();
    let output = mv.finish().unwrap();
    assert!(
        output.images[0].diff(expected).unwrap().exact_match,
        "isolated front"
    );
    let mut reference = f.clone();
    reference.camera = side;
    reference.instances.truncate(2);
    let other = r.render(&reference).unwrap();
    assert!(
        output.images[1].diff(&other).unwrap().exact_match,
        "isolated side"
    );
    assert!(!other.diff(expected).unwrap().exact_match);
}

#[test]
fn fixed_sun_bounds_stabilize_visible_shadows_across_views() {
    let cfg = RenderConfig {
        width: 321,
        height: 201,
        shadow_size: 512,
        backend: BackendPref::Auto,
    };
    let mut r = Renderer::new(cfg).unwrap();
    let bounds = Aabb {
        min: Vec3::new(-5.0, -1.0, -5.0),
        max: Vec3::new(11.0, 4.0, 5.0),
    };
    for hdr in [false, true] {
        if hdr && !r.hdr_supported() {
            continue;
        }
        let mut f = courtyard();
        f.post_fx.hdr_pipeline = hdr;
        let auto = r.render(&f).unwrap();
        f.instances[2].position.x += 0.05;
        let auto_delta = auto.diff(&r.render(&f).unwrap()).unwrap().diff_pixels;
        assert!(auto_delta > 0, "automatic fit follows the distant caster");
        f.sun = f.sun.with_shadow_bounds(bounds);
        let fixed = r.render(&f).unwrap();
        f.instances[2].position.x = 10.0;
        let fixed_delta = fixed.diff(&r.render(&f).unwrap()).unwrap().diff_pixels;
        assert_eq!(fixed_delta, 0);
        check_views(&mut r, &f, &fixed);
        f.instances[1].cast_shadow = false;
        let visible_delta = fixed.diff(&r.render(&f).unwrap()).unwrap().diff_pixels;
        assert!(visible_delta > 0, "the block still casts a visible shadow");
        eprintln!(
            "{:?} hdr={hdr} automatic={auto_delta} fixed={fixed_delta} visible={visible_delta}",
            r.adapter_summary()
        );

        // Changing the actual coverage, not just enabling a flag, matters.
        let offset = Vec3::X * 1000.0;
        f.sun.shadow_bounds = Some(Aabb {
            min: bounds.min + offset,
            max: bounds.max + offset,
        });
        let outside = r.render(&f).unwrap();
        f.instances[1].cast_shadow = true;
        assert!(outside.diff(&r.render(&f).unwrap()).unwrap().exact_match);
        f.sun.shadow_bounds = Some(bounds);
        assert!(fixed.diff(&r.render(&f).unwrap()).unwrap().exact_match);

        // Seeking directly to the original automatic frame also works.
        f.sun.shadow_bounds = None;
        assert!(auto.diff(&r.render(&f).unwrap()).unwrap().exact_match);
    }

    let mut f = courtyard();
    let custom = crate::mesh::build_cube(Vec3::new(2.0, 1.0, 1.0));
    f.custom_meshes.insert("custom".into(), custom);
    f.instances[1].scale.x = f32::MAX;
    for mesh in [
        Primitive::cube(2.0, 1.0, 1.0),
        Primitive::Custom("custom".into()),
    ] {
        f.instances[1].mesh = mesh;
        for fit in [None, Some(bounds)] {
            f.sun.shadow_bounds = fit;
            // A finite model matrix can still overflow when applied to a vertex.
            f.validate().unwrap();
            let err = r.render(&f).unwrap_err();
            assert_eq!(err.code, "E-RENDER");
            assert!(err.message.contains("non-finite"), "{err}");
        }
    }
}
