use super::*;
use crate::{Instance, Material, Primitive, build_cube};

pub(super) fn fixture() -> Frame {
    let mut f = Frame::default();
    f.custom_meshes
        .insert("piece".into(), build_cube(Vec3::new(0.5, 0.25, 0.35)));
    for (id, x) in [(23, 1.), (10, -1.), (11, -0.5), (10, 0.)] {
        f.instances.push(Instance::new(
            id,
            "boot",
            Primitive::Custom("piece".into()),
            Vec3::new(x, 0., 0.),
            Material::default(),
        ));
    }
    f
}
pub(super) fn config() -> MultiviewConfig {
    let follow = |name: &str, eye_offset| ViewSpec {
        name: name.into(),
        camera: ViewCamera::SelectionOffset {
            eye_offset,
            target_offset: Vec3::ZERO,
            up: Vec3::Y,
            fov_y_deg: 48.,
            near: 0.05,
            far: 50.,
        },
    };
    MultiviewConfig {
        selection: InstanceSelection::IdRange(10..=11),
        isolate: true,
        max_ticks: 3,
        width: 131,
        height: 89,
        cols: 3,
        pad: 2,
        views: vec![
            follow("front", Vec3::new(0., 1., 3.)),
            follow("side", Vec3::new(3., 0.7, 0.)),
            ViewSpec {
                name: "world".into(),
                camera: ViewCamera::Absolute(Camera::default()),
            },
        ],
    }
}

#[test]
fn repeated_ids_include_every_transform_and_one_label_can_span_groups() {
    let cfg = config();
    let mut f = fixture();
    let a = cfg.resolve(&f).unwrap();
    assert_eq!(a.matched_ids, [10, 11]);
    assert_eq!(a.selection_world_aabb.min.x, -1.5);
    assert_eq!(a.selection_world_aabb.max.x, 0.5);
    assert_eq!(a.cameras[0].target, Vec3::new(-0.5, 0., 0.));
    assert_eq!(a.cameras[1].target, a.cameras[0].target);
    let mut explicit = cfg.clone();
    explicit.selection = InstanceSelection::Ids(vec![11, 10, 11]);
    assert_eq!(explicit.resolve(&f).unwrap(), a);
    for i in &mut f.instances {
        i.position += Vec3::Y;
    }
    let b = cfg.resolve(&f).unwrap();
    assert_eq!(b.cameras[0].eye, a.cameras[0].eye + Vec3::Y);
    assert_eq!(b.cameras[2], a.cameras[2]);
    explicit.selection = InstanceSelection::IdRange(0..=u64::MAX);
    assert_eq!(explicit.resolve(&f).unwrap().matched_ids, [10, 11, 23]);
}

#[test]
fn reports_all_missing_ids_and_empty_ranges() {
    let mut cfg = config();
    for ids in [vec![18, 11, 12, 18], vec![18, 12]] {
        cfg.selection = InstanceSelection::Ids(ids);
        let e = cfg.resolve(&fixture()).unwrap_err();
        assert_eq!(e.code, "E-RENDER");
        assert!(e.message.contains("12, 18"), "{e}");
    }
    cfg.selection = InstanceSelection::IdRange(12..=22);
    assert!(
        cfg.resolve(&fixture())
            .unwrap_err()
            .message
            .contains("12..=22")
    );
    cfg.selection = InstanceSelection::Ids(vec![]);
    assert!(cfg.validate().is_err());
    cfg.selection = InstanceSelection::IdRange(RangeInclusive::new(7, 6));
    assert!(cfg.validate().is_err());
}

#[test]
fn preflight_cameras_names_and_dimensions() {
    let mut cfg = config();
    cfg.views[0].name = "world".into();
    assert!(cfg.validate().is_err());
    cfg.views[0].name = " ".into();
    assert!(cfg.validate().is_err());
    cfg = config();
    cfg.views[0].camera = ViewCamera::Absolute(Camera {
        near: f32::NAN,
        ..Default::default()
    });
    assert!(cfg.validate().is_err());
    cfg = config();
    cfg.cols = 0;
    assert!(cfg.validate().is_err());
    cfg = config();
    cfg.pad = u32::MAX;
    assert!(cfg.validate().is_err());
    cfg = config();
    cfg.views.clear();
    assert!(cfg.validate().is_err());
    // A valid offset can collapse when added to a distant pivot.
    let mut f = fixture();
    for i in &mut f.instances {
        i.position = Vec3::splat(1e12);
    }
    assert!(config().resolve(&f).is_err());
}

#[test]
fn upfront_full_capacity_limits() {
    for (max_ticks, width, height, pattern) in [
        (0, 1, 1, "total tiles"),
        (22, 10, 10, "total tiles"),
        (usize::MAX, 1, 1, "total tiles"),
        (2, 4096, 4096, "MAX_CLIP_BUFFER_BYTES"),
        (1, 4096, 3000, "134217728"),
        (5, 1, 4096, "MAX_IMAGE_DIMENSION"),
        (1, u32::MAX, u32::MAX, "MAX_CLIP_BUFFER_BYTES"),
        (1, 0, 4, "dimensions"),
    ] {
        let cfg = MultiviewConfig {
            max_ticks,
            width,
            height,
            ..config()
        };
        let e = cfg.validate().unwrap_err();
        assert_eq!(e.code, "E-RENDER");
        assert!(e.message.contains(pattern), "{e}");
        #[cfg(feature = "gpu")]
        assert_eq!(MultiviewCapture::new(cfg).unwrap_err(), e);
    }
}

#[test]
fn bounded_diagnostics_and_invalid_names() {
    let mut cfg = config();
    for name in ["x\ry".to_owned(), "z".repeat(129), "Ê".repeat(65)] {
        cfg.views[0].name = name;
        let e = cfg.validate().unwrap_err();
        assert!(e.message.contains("view 0"), "{e}");
    }
    cfg = config();
    cfg.pad = 65;
    assert!(cfg.validate().is_err());
    cfg.pad = 2;
    cfg.selection = InstanceSelection::Ids(vec![1; MAX_INSTANCES + 1]);
    let e = cfg.validate().unwrap_err();
    assert!(e.message.contains(&(MAX_INSTANCES + 1).to_string()), "{e}");
    cfg.selection = InstanceSelection::Ids((200..300).rev().chain([200]).collect());
    let e = cfg.resolve(&fixture()).unwrap_err();
    assert!(
        e.message.contains("200, 201") && e.message.ends_with("231] ... (+68 more)"),
        "{e}"
    );
}

#[test]
fn selection_offset_must_describe_a_valid_camera() {
    for (eye_offset, up, near, far, fov_y_deg) in [
        (Vec3::ZERO, Vec3::Y, 0.1, 1., 45.),
        (Vec3::Z, Vec3::Z, 0.1, 1., 45.),
        (Vec3::Z, Vec3::ZERO, 0.1, 1., 45.),
        (Vec3::Z, Vec3::Y, 1., 1., 45.),
        (Vec3::Z, Vec3::Y, 2., 1., 45.),
        (Vec3::Z, Vec3::Y, 0.1, 1., 180.),
    ] {
        let mut cfg = config();
        cfg.views[0].camera = ViewCamera::SelectionOffset {
            eye_offset,
            target_offset: Vec3::ZERO,
            up,
            fov_y_deg,
            near,
            far,
        };
        let e = cfg.validate().unwrap_err();
        assert!(e.message.contains("front"), "{e}");
    }
}

#[test]
fn custom_world_bounds_overflow_names_the_source_instance() {
    let mut f = fixture();
    f.instances[1].position.x = f32::MAX;
    f.instances[1].scale.x = f32::MAX;
    f.validate().unwrap();
    let e = config().resolve(&f).unwrap_err();
    assert!(
        e.message.contains("instance 1 (id 10")
            && e.message.contains("boot")
            && e.message.contains("non-finite bounds"),
        "{e}"
    );
}

#[test]
fn shared_custom_bounds_respect_selection_and_mesh_replacement() {
    let mut f = fixture();
    let before = f.scene_aabb().unwrap();
    assert_eq!((before.min.x, before.max.x), (-1.5, 1.5));
    f.custom_meshes
        .insert("piece".into(), build_cube(Vec3::splat(1.)));
    let b = config().resolve(&f).unwrap().selection_world_aabb;
    assert_eq!((b.min.x, b.max.x), (-2., 1.));
    assert_eq!(f.scene_aabb().unwrap().max.x, 2.);
    f.custom_meshes.clear();
    assert!(f.scene_aabb().is_err());
}
