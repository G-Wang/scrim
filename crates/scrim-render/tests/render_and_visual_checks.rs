use scrim_core::glam::{Quat, Vec2, Vec3};
use scrim_math::spatial::quat_from_rotation_y;
use scrim_render::{
    Aabb, Camera, ContactTile, DirectionalLight, Environment, Frame, FrameSample, Instance,
    Material, MeshData, PointLight, Primitive, RenderedImage, Vertex, VisualCheck, all_passed,
    build_capsule, build_cylinder, build_plane, build_sphere, contact_sheet, evaluate_clip_checks,
    evaluate_frame_checks, generate_primitive, primitive_local_aabb,
};
use std::collections::BTreeMap;
use std::path::PathBuf;

#[cfg(feature = "gpu")]
use scrim_core::{App, Config, Sim, reflect};
#[cfg(feature = "gpu")]
use scrim_render::{BackendPref, ExtractFn, MAX_CACHED_PRIMITIVES, RenderConfig, Renderer};

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let dir = std::env::temp_dir().join(format!(
            "scrim-render-test-{tag}-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create test temp dir");
        Self(dir)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn build_pyramid_mesh(half_base: f32, height: f32) -> MeshData {
    // 4-sided pyramid resting on y = 0, apex at y = height, CCW outward faces.
    let apex = [0.0, height, 0.0];
    let fl = [-half_base, 0.0, half_base];
    let fr = [half_base, 0.0, half_base];
    let br = [half_base, 0.0, -half_base];
    let bl = [-half_base, 0.0, -half_base];

    let mut vertices = Vec::new();
    let mut indices = Vec::new();
    let mut push_tri = |a: [f32; 3], b: [f32; 3], c: [f32; 3]| {
        let ab = Vec3::from_array(b) - Vec3::from_array(a);
        let ac = Vec3::from_array(c) - Vec3::from_array(a);
        let n = ab.cross(ac).normalize().to_array();
        let base = vertices.len() as u32;
        vertices.push(Vertex::new(a, n, [0.0, 0.0]));
        vertices.push(Vertex::new(b, n, [1.0, 0.0]));
        vertices.push(Vertex::new(c, n, [0.5, 1.0]));
        indices.extend_from_slice(&[base, base + 1, base + 2]);
    };

    push_tri(fl, fr, apex);
    push_tri(fr, br, apex);
    push_tri(br, bl, apex);
    push_tri(bl, fl, apex);
    // Bottom cap (-Y)
    push_tri(bl, br, fr);
    push_tri(bl, fr, fl);

    MeshData { vertices, indices }
}

fn sample_courtyard_frame(tick: u64, rover_x: f32, rover_y_offset: f32) -> Frame {
    let mut custom_meshes = BTreeMap::new();
    custom_meshes.insert("beacon_cap".to_string(), build_pyramid_mesh(0.65, 0.9));

    let rover_half_y = 0.45_f32;
    Frame {
        tick,
        elapsed_s: (tick as f64) * (1.0 / 60.0),
        camera: Camera {
            eye: Vec3::new(0.0, 7.5, 13.5),
            target: Vec3::new(0.0, 1.2, 0.0),
            up: Vec3::Y,
            fov_y_deg: 48.0,
            near: 0.1,
            far: 120.0,
        },
        environment: Environment::default(),
        sun: DirectionalLight {
            direction: Vec3::new(-0.45, -0.85, -0.35),
            color: [1.0, 0.96, 0.88],
            intensity: 2.8,
            casts_shadow: true,
            shadow_bounds: None,
            shadow_bias: None,
            shadow_cascade: None,
            light_filter: None,
        },
        point_lights: vec![PointLight {
            position: Vec3::new(0.0, 3.6, -2.5),
            color: [0.3, 0.85, 1.0],
            intensity: 6.0,
            range: 12.0,
            casts_shadow: false,
        }],
        custom_meshes,
        textures: Default::default(),
        instances: vec![
            Instance::new(
                1,
                "ground",
                Primitive::plane(24.0, 24.0),
                Vec3::ZERO,
                Material {
                    albedo: [0.16, 0.19, 0.18, 1.0],
                    metallic: 0.0,
                    roughness: 0.85,
                    emissive: [0.0, 0.0, 0.0],
                    checker_scale: 0.5,
                    ..Default::default()
                },
            )
            .with_cast_shadow(false),
            Instance::new(
                2,
                "pillar",
                Primitive::cylinder(0.6, 1.5),
                Vec3::new(0.0, 1.5, -2.5),
                Material::metal(0.72, 0.75, 0.80, 0.30),
            ),
            Instance::new(
                3,
                "beacon_tip",
                Primitive::Custom("beacon_cap".to_string()),
                Vec3::new(0.0, 3.0, -2.5),
                Material::emissive(0.25, 0.85, 1.0, 1.8),
            ),
            Instance::new(
                4,
                "rover_0",
                Primitive::cube(0.7, rover_half_y, 0.55),
                Vec3::new(rover_x, rover_half_y + rover_y_offset, 2.2),
                Material::matte(0.88, 0.32, 0.18, 0.45),
            )
            .with_rotation(quat_from_rotation_y(0.15)),
            Instance::new(
                5,
                "crate_0",
                Primitive::capsule(0.35, 0.45),
                Vec3::new(-3.2, 0.8, 0.5),
                Material::matte(0.25, 0.65, 0.35, 0.55),
            ),
            Instance::new(
                6,
                "orb_0",
                Primitive::sphere(0.5),
                Vec3::new(3.2, 0.5, 0.5),
                Material::metal(0.95, 0.78, 0.22, 0.22),
            ),
        ],
        post_fx: Default::default(),
        ..Default::default()
    }
}

fn signed_volume(mesh: &MeshData) -> f32 {
    let mut vol6 = 0.0_f32;
    for tri in mesh.indices.as_chunks::<3>().0 {
        let a = Vec3::from_array(mesh.vertices[tri[0] as usize].position);
        let b = Vec3::from_array(mesh.vertices[tri[1] as usize].position);
        let c = Vec3::from_array(mesh.vertices[tri[2] as usize].position);
        vol6 += a.dot(b.cross(c));
    }
    vol6 / 6.0
}

#[test]
fn procedural_meshes_are_valid_outward_ccw_and_clamp_extreme_detail() {
    let cases = [
        (Primitive::cube(1.2, 0.8, 0.5), true),
        (Primitive::sphere(0.75), true),
        (Primitive::cylinder(0.6, 1.1), true),
        (Primitive::capsule(0.4, 0.6), true),
        (Primitive::plane(10.0, 6.0), false),
    ];

    for (prim, is_closed) in cases {
        let mesh = generate_primitive(&prim).expect("generate primitive");
        mesh.validate("prim").expect("mesh valid");
        let computed = mesh.local_aabb().expect("local aabb");
        let analytic = primitive_local_aabb(&prim).expect("analytic aabb");
        assert!(
            (computed.min - analytic.min).length() < 0.05
                && (computed.max - analytic.max).length() < 0.05,
            "AABB mismatch for {prim:?}: computed={computed:?} vs analytic={analytic:?}"
        );
        for v in &mesh.vertices {
            let n = Vec3::from_array(v.normal);
            assert!(
                (n.length() - 1.0).abs() < 1e-4,
                "non-unit normal {n:?} in {prim:?}"
            );
        }
        if is_closed {
            let vol = signed_volume(&mesh);
            assert!(
                vol > 0.0,
                "closed primitive {prim:?} must have positive CCW outward volume, got {vol}"
            );
        }
    }

    // Direct public mesh builders clamp u16::MAX to MAX_PRIMITIVE_DETAIL without u32 overflow.
    build_sphere(1.0, u16::MAX, u16::MAX)
        .validate("clamped_sphere")
        .expect("clamped sphere valid");
    build_cylinder(1.0, 1.0, u16::MAX)
        .validate("clamped_cyl")
        .expect("clamped cylinder valid");
    build_capsule(1.0, 1.0, u16::MAX, u16::MAX)
        .validate("clamped_cap")
        .expect("clamped capsule valid");
    build_plane(Vec2::ONE, u16::MAX)
        .validate("clamped_plane")
        .expect("clamped plane valid");

    // NaN vertex rejected by local_aabb directly.
    let nan_mesh = MeshData {
        vertices: vec![Vertex::new(
            [f32::NAN, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0],
        )],
        indices: vec![0, 0, 0],
    };
    assert_eq!(nan_mesh.local_aabb().unwrap_err().code, "E-RENDER");

    let err = generate_primitive(&Primitive::Custom("x".to_string())).unwrap_err();
    assert_eq!(err.code, "E-RENDER");
}

#[test]
fn aabb_overlap_margin_is_exact_and_no_aabb_overlap_enforces_exact_margin() {
    // Exact X overlap = 0.50 m (exact IEEE-754 dyadic boundary).
    let a = Aabb {
        min: Vec3::new(0.0, 0.0, 0.0),
        max: Vec3::new(1.0, 1.0, 1.0),
    };
    let b = Aabb {
        min: Vec3::new(0.5, 0.0, 0.0),
        max: Vec3::new(1.5, 1.0, 1.0),
    };
    assert!(a.overlaps_with_margin(b, 0.25));
    assert!(a.overlaps_with_margin(b, 0.375));
    assert!(!a.overlaps_with_margin(b, 0.50));
    assert!(!a.overlaps_with_margin(b, 0.625));
    assert!(!a.overlaps_with_margin(b, f32::NAN));

    // Also test non-dyadic 0.40m overlap against 0.25m (must fail; old 2*margin bug missed this) and 0.45m.
    let c = Aabb {
        min: Vec3::new(0.6, 0.0, 0.0),
        max: Vec3::new(1.6, 1.0, 1.0),
    };
    assert!(a.overlaps_with_margin(c, 0.25));
    assert!(!a.overlaps_with_margin(c, 0.45));

    // Thin wall fully embedded inside a larger box (exact dyadic overlap = 0.25 on X).
    let wall = Aabb {
        min: Vec3::new(0.375, 0.0, 0.0),
        max: Vec3::new(0.625, 1.0, 1.0),
    };
    assert!(a.overlaps_with_margin(wall, 0.125));
    assert!(!a.overlaps_with_margin(wall, 0.25));

    // Verify through VisualCheck::NoAabbOverlap (exact 0.50m overlap vs 0.375m and 0.50m margin).
    let frame = Frame {
        instances: vec![
            Instance::new(
                1,
                "box_a",
                Primitive::cube(0.5, 0.5, 0.5),
                Vec3::new(0.5, 0.5, 0.0),
                Material::default(),
            ),
            Instance::new(
                2,
                "box_b",
                Primitive::cube(0.5, 0.5, 0.5),
                Vec3::new(1.0, 0.5, 0.0), // exact 0.50m overlap on X, 1.0m on Y & Z
                Material::default(),
            ),
        ],
        ..Frame::default()
    };
    let img = RenderedImage::filled(64, 64, [40, 80, 120, 255]).unwrap();
    let sample = FrameSample {
        frame: &frame,
        image: &img,
    };

    let fail_res = evaluate_frame_checks(
        &sample,
        &[VisualCheck::NoAabbOverlap {
            label_a: "box_a".to_string(),
            label_b: "box_b".to_string(),
            margin: 0.375,
        }],
    )
    .unwrap();
    assert!(
        !fail_res[0].passed,
        "0.50m overlap must fail NoAabbOverlap(margin=0.375)"
    );

    let pass_res = evaluate_frame_checks(
        &sample,
        &[VisualCheck::NoAabbOverlap {
            label_a: "box_a".to_string(),
            label_b: "box_b".to_string(),
            margin: 0.50,
        }],
    )
    .unwrap();
    assert!(
        pass_res[0].passed,
        "0.50m overlap must pass NoAabbOverlap(margin=0.50): {}",
        pass_res[0].detail
    );
}

#[test]
fn render_ir_validation_rejects_degenerate_and_overflowing_inputs() {
    let base = sample_courtyard_frame(0, 0.0, 0.0);
    base.validate().expect("base frame valid");

    let mut bad = base.clone();
    bad.elapsed_s = -0.1;
    assert_eq!(bad.validate().unwrap_err().code, "E-RENDER");

    let mut bad = base.clone();
    bad.camera.target = bad.camera.eye;
    assert_eq!(bad.validate().unwrap_err().code, "E-RENDER");

    let mut bad = base.clone();
    bad.camera.up = (bad.camera.target - bad.camera.eye).normalize();
    assert_eq!(bad.validate().unwrap_err().code, "E-RENDER");

    let mut bad = base.clone();
    bad.camera.fov_y_deg = 180.0;
    assert_eq!(bad.validate().unwrap_err().code, "E-RENDER");

    let mut bad = base.clone();
    bad.camera.near = 10.0;
    bad.camera.far = 10.0;
    assert_eq!(bad.validate().unwrap_err().code, "E-RENDER");

    // Overflowing projection matrix entries (`near * far * inv_range = -inf`).
    let mut bad = base.clone();
    bad.camera.near = 1e20;
    bad.camera.far = 2e20;
    assert_eq!(bad.validate().unwrap_err().code, "E-RENDER");

    let mut bad = base.clone();
    bad.sun.direction = Vec3::ZERO;
    assert_eq!(bad.validate().unwrap_err().code, "E-RENDER");

    // Overflowing sun direction norm (`length() == +inf`).
    let mut bad = base.clone();
    bad.sun.direction = Vec3::new(1e20, 0.0, 0.0);
    assert_eq!(bad.validate().unwrap_err().code, "E-RENDER");

    let mut max_ok = base.clone();
    max_ok.point_lights = vec![
        PointLight {
            position: Vec3::Y,
            color: [1.0, 1.0, 1.0],
            intensity: 1.0,
            range: 5.0,
            casts_shadow: false,
        };
        scrim_render::MAX_POINT_LIGHTS
    ];
    max_ok.validate().unwrap();

    let mut bad = base.clone();
    bad.point_lights = vec![
        PointLight {
            position: Vec3::Y,
            color: [1.0, 1.0, 1.0],
            intensity: 1.0,
            range: 5.0,
            casts_shadow: false,
        };
        scrim_render::MAX_POINT_LIGHTS + 1
    ];
    let err = bad.validate().unwrap_err();
    assert_eq!(err.code, "E-RENDER");
    assert!(
        err.message.contains("maximum is 32"),
        "expected explicit 32-light cap diagnostic, got: {}",
        err.message
    );

    let mut bad = base.clone();
    bad.instances[0].mesh = Primitive::Custom("missing_mesh".to_string());
    assert_eq!(bad.validate().unwrap_err().code, "E-RENDER");

    // Overflowing primitive extents (`2 * h` / `hh + r` -> `+inf`).
    let mut bad = base.clone();
    bad.instances[0].mesh = Primitive::Plane {
        half_extents: Vec2::splat(2e38),
        subdivisions: 1,
    };
    assert_eq!(bad.validate().unwrap_err().code, "E-RENDER");

    let mut bad = base.clone();
    bad.instances[0].mesh = Primitive::Capsule {
        radius: 1e38,
        half_height: 3e38,
        segments: 8,
        rings: 4,
    };
    assert_eq!(bad.validate().unwrap_err().code, "E-RENDER");

    let mut bad = base.clone();
    bad.instances[0].rotation = Quat::from_xyzw(0.0, 0.0, 0.0, 0.0);
    assert_eq!(bad.validate().unwrap_err().code, "E-RENDER");

    // Overflowing rotation quaternion (`length_squared4 == +inf`).
    let mut bad = base.clone();
    bad.instances[0].rotation = Quat::from_xyzw(1e20, 0.0, 0.0, 0.0);
    assert_eq!(bad.validate().unwrap_err().code, "E-RENDER");

    let mut bad = base.clone();
    bad.instances[0].scale = Vec3::new(1.0, 0.0, 1.0);
    assert_eq!(bad.validate().unwrap_err().code, "E-RENDER");

    // Subnormal scale whose inverse overflows to +inf in normal_matrix().
    let mut bad = base.clone();
    bad.instances[0].scale = Vec3::new(1e-40, 1.0, 1.0);
    assert_eq!(bad.validate().unwrap_err().code, "E-RENDER");

    let mut bad = base.clone();
    bad.instances[0].material.roughness = 0.01;
    assert_eq!(bad.validate().unwrap_err().code, "E-RENDER");

    let mut bad = base.clone();
    bad.custom_meshes.insert(
        "bad_idx".to_string(),
        MeshData {
            vertices: vec![Vertex::new([0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0])],
            indices: vec![0, 1, 2],
        },
    );
    assert_eq!(bad.validate().unwrap_err().code, "E-RENDER");

    // Overflowing normal length_sq (`1e20^2 == +inf`).
    let mut bad = base.clone();
    bad.custom_meshes.insert(
        "bad_norm".to_string(),
        MeshData {
            vertices: vec![
                Vertex::new([0.0, 0.0, 0.0], [1e20, 0.0, 0.0], [0.0, 0.0]),
                Vertex::new([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 0.0]),
                Vertex::new([0.0, 1.0, 0.0], [0.0, 1.0, 0.0], [0.0, 1.0]),
            ],
            indices: vec![0, 1, 2],
        },
    );
    assert_eq!(bad.validate().unwrap_err().code, "E-RENDER");
}

#[test]
fn ir_hash_canonicalizes_signed_zero_and_detects_any_mutation() {
    let mut a = sample_courtyard_frame(12, 1.25, 0.0);
    let mut b = a.clone();
    b.camera.target.x = -0.0;
    b.instances[0].position.y = -0.0;

    let ha = a.ir_hash().expect("hash a");
    let hb = b.ir_hash().expect("hash b");
    assert_eq!(ha, hb, "-0.0 and +0.0 must produce identical ir_hash");
    assert_eq!(ha.len(), 16);

    a.instances[3].position.x += 0.001;
    assert_ne!(a.ir_hash().unwrap(), hb);

    // JSON roundtrip preserves Frame and exact ir_hash.
    let serialized = serde_json::to_string(&b).expect("serialize Frame");
    let restored: Frame = serde_json::from_str(&serialized).expect("deserialize Frame");
    assert_eq!(restored.ir_hash().unwrap(), hb);
}

#[test]
fn projection_handles_near_plane_clipping_tiny_near_and_huge_planes() {
    let mut frame = sample_courtyard_frame(0, 0.0, 0.0);
    frame.instances.push(Instance::new(
        99,
        "behind_cam",
        Primitive::cube(0.5, 0.5, 0.5),
        Vec3::new(0.0, 2.0, 30.0), // well behind camera at z = 13.5 looking toward z = 0
        Material::default(),
    ));

    let inspect = frame.to_inspect_json(640, 360).expect("inspect json");
    assert_eq!(inspect["viewport"], serde_json::json!([640, 360]));
    let projected = frame.project_instances(640, 360).expect("project");

    let ground = projected.iter().find(|p| p.label == "ground").unwrap();
    assert!(
        ground.on_screen,
        "large ground plane must project on screen"
    );
    assert!(
        ground.clipped,
        "ground plane extending behind camera must be marked clipped"
    );
    assert!(
        ground.coverage_pct > 25.0,
        "near-plane clipped ground plane should cover foreground, got {:.2}%",
        ground.coverage_pct
    );

    let rover = projected.iter().find(|p| p.label == "rover_0").unwrap();
    assert!(rover.on_screen && !rover.clipped);
    assert!(rover.coverage_pct > 0.5);

    let behind = projected.iter().find(|p| p.label == "behind_cam").unwrap();
    assert!(!behind.on_screen);
    assert!(behind.screen_bbox.is_none());
    assert_eq!(behind.coverage_pct, 0.0);
    assert_eq!(behind.depth_min, -1.0);
    assert_eq!(behind.depth_max, -1.0);

    // Tiny near plane (`near = 1e-7`) with tiny cube at `z = -5e-7` must still project on screen.
    let tiny_frame = Frame {
        camera: Camera {
            eye: Vec3::ZERO,
            target: Vec3::new(0.0, 0.0, -1.0),
            up: Vec3::Y,
            fov_y_deg: 60.0,
            near: 1e-7,
            far: 1.0,
        },
        instances: vec![Instance::new(
            1,
            "micro_cube",
            Primitive::cube(1e-7, 1e-7, 1e-7),
            Vec3::new(0.0, 0.0, -5e-7),
            Material::default(),
        )],
        ..Frame::default()
    };
    let tiny_proj = tiny_frame.project_instances(320, 240).expect("tiny near");
    assert!(
        tiny_proj[0].on_screen,
        "micro cube at z=-5e-7 with near=1e-7 must be on_screen: {:?}",
        tiny_proj[0]
    );

    // Huge ground plane (`half_extents = 500`) with small `near = 0.001` avoids p.w cancellation.
    let huge_plane = Frame {
        camera: Camera {
            eye: Vec3::new(0.0, 2.0, 5.0),
            target: Vec3::new(0.0, 0.0, 0.0),
            up: Vec3::Y,
            fov_y_deg: 50.0,
            near: 0.001,
            far: 2000.0,
        },
        instances: vec![Instance::new(
            1,
            "vast_ground",
            Primitive::plane(500.0, 500.0),
            Vec3::ZERO,
            Material::default(),
        )],
        ..Frame::default()
    };
    let huge_proj = huge_plane.project_instances(640, 360).expect("huge plane");
    assert!(huge_proj[0].on_screen);
    assert!(huge_proj[0].coverage_pct > 25.0);
    assert!(
        huge_proj[0]
            .screen_bbox
            .unwrap()
            .iter()
            .all(|v| v.is_finite())
    );
}

fn encode_custom_png(
    width: u32,
    height: u32,
    color_type: png::ColorType,
    bit_depth: png::BitDepth,
    palette: Option<&[u8]>,
    trns: Option<&[u8]>,
    data: &[u8],
) -> Vec<u8> {
    let mut out = Vec::new();
    {
        let mut enc = png::Encoder::new(&mut out, width, height);
        enc.set_color(color_type);
        enc.set_depth(bit_depth);
        if let Some(pal) = palette {
            enc.set_palette(pal);
        }
        if let Some(t) = trns {
            enc.set_trns(t);
        }
        let mut w = enc.write_header().expect("header");
        w.write_image_data(data).expect("data");
    }
    out
}

#[test]
fn image_png_codecs_limits_metrics_diff_heatmap_and_contact_sheet() {
    // Reject invalid RenderedImage dimensions / buffer sizes.
    assert_eq!(
        RenderedImage::new(0, 0, vec![]).unwrap_err().code,
        "E-RENDER"
    );
    assert_eq!(
        RenderedImage::new(4, 4, vec![0; 12]).unwrap_err().code,
        "E-RENDER"
    );

    let mut img = RenderedImage::filled(64, 48, [30, 60, 120, 255]).unwrap();
    for y in 0..48 {
        for x in 0..64 {
            let r = ((x * 4) % 256) as u8;
            let g = ((y * 5) % 256) as u8;
            img.set_pixel(x, y, [r, g, 160, 255]);
        }
    }

    let png_a = img.encode_png().expect("encode png a");
    let png_b = img.encode_png().expect("encode png b");
    assert_eq!(
        png_a, png_b,
        "PNG encoding must be byte-for-byte deterministic"
    );
    let decoded = RenderedImage::decode_png(&png_a).expect("decode png");
    assert_eq!(decoded, img);

    // Decode all non-RGBA PNG variants cleanly to RGBA8.
    let rgb_png = encode_custom_png(
        2,
        1,
        png::ColorType::Rgb,
        png::BitDepth::Eight,
        None,
        None,
        &[10, 20, 30, 40, 50, 60],
    );
    let rgb_img = RenderedImage::decode_png(&rgb_png).expect("decode RGB");
    assert_eq!(rgb_img.pixel(0, 0), Some([10, 20, 30, 255]));
    assert_eq!(rgb_img.pixel(1, 0), Some([40, 50, 60, 255]));

    let gray_png = encode_custom_png(
        2,
        1,
        png::ColorType::Grayscale,
        png::BitDepth::Eight,
        None,
        None,
        &[77, 200],
    );
    let gray_img = RenderedImage::decode_png(&gray_png).expect("decode Grayscale");
    assert_eq!(gray_img.pixel(0, 0), Some([77, 77, 77, 255]));
    assert_eq!(gray_img.pixel(1, 0), Some([200, 200, 200, 255]));

    let ga_png = encode_custom_png(
        1,
        1,
        png::ColorType::GrayscaleAlpha,
        png::BitDepth::Eight,
        None,
        None,
        &[123, 88],
    );
    let ga_img = RenderedImage::decode_png(&ga_png).expect("decode GrayscaleAlpha");
    assert_eq!(ga_img.pixel(0, 0), Some([123, 123, 123, 88]));

    let idx_png = encode_custom_png(
        2,
        1,
        png::ColorType::Indexed,
        png::BitDepth::Eight,
        Some(&[255, 0, 0, 0, 255, 0]),
        Some(&[128, 255]),
        &[0, 1],
    );
    let idx_img = RenderedImage::decode_png(&idx_png).expect("decode Indexed+tRNS");
    assert_eq!(idx_img.pixel(0, 0), Some([255, 0, 0, 128]));
    assert_eq!(idx_img.pixel(1, 0), Some([0, 255, 0, 255]));

    let rgba16_png = encode_custom_png(
        1,
        1,
        png::ColorType::Rgba,
        png::BitDepth::Sixteen,
        None,
        None,
        &[0xaa, 0x00, 0x55, 0x00, 0x11, 0x00, 0xff, 0x00],
    );
    let rgba16_img = RenderedImage::decode_png(&rgba16_png).expect("decode 16-bit RGBA");
    assert_eq!(rgba16_img.pixel(0, 0), Some([0xaa, 0x55, 0x11, 0xff]));

    // Truncated PNG and decompression bomb header (16384x16384 > MAX_DECODE_BYTES) rejected with E-RENDER.
    assert_eq!(
        RenderedImage::decode_png(&png_a[..png_a.len() / 2])
            .unwrap_err()
            .code,
        "E-RENDER"
    );
    assert_eq!(
        RenderedImage::decode_png(b"not a png").unwrap_err().code,
        "E-RENDER"
    );
    // Craft a minimal PNG signature + IHDR claiming 16384x16384 RGBA (1 GiB uncompressed).
    let mut bomb = vec![0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a];
    let mut ihdr = Vec::new();
    ihdr.extend_from_slice(b"IHDR");
    ihdr.extend_from_slice(&16384u32.to_be_bytes());
    ihdr.extend_from_slice(&16384u32.to_be_bytes());
    ihdr.extend_from_slice(&[8, 6, 0, 0, 0]); // 8-bit RGBA
    // Simple IEEE CRC-32 so decoder reaches dimension/limit check.
    let mut crc = 0xffff_ffffu32;
    for &b in &ihdr {
        crc ^= u32::from(b);
        for _ in 0..8 {
            crc = if (crc & 1) != 0 {
                (crc >> 1) ^ 0xedb8_8320
            } else {
                crc >> 1
            };
        }
    }
    crc ^= 0xffff_ffff;
    bomb.extend_from_slice(&13u32.to_be_bytes());
    bomb.extend_from_slice(&ihdr);
    bomb.extend_from_slice(&crc.to_be_bytes());
    assert_eq!(
        RenderedImage::decode_png(&bomb).unwrap_err().code,
        "E-RENDER"
    );

    // Atomic file write/read roundtrip & path edge cases.
    let dir = TempDir::new("png-io");
    let out_path = dir.0.join("nested/frame.png");
    img.write_png(&out_path).expect("write png");
    let loaded = RenderedImage::read_png(&out_path).expect("read png");
    assert_eq!(loaded, img);
    assert_eq!(img.write_png(&dir.0).unwrap_err().code, "E-RENDER");
    assert_eq!(
        img.write_png(std::path::Path::new(&format!(
            "{}/trailing/",
            dir.0.display()
        )))
        .unwrap_err()
        .code,
        "E-RENDER"
    );
    assert_eq!(
        RenderedImage::read_png(&dir.0.join("missing.png"))
            .unwrap_err()
            .code,
        "E-RENDER"
    );
    assert_eq!(
        RenderedImage::read_png(&dir.0).unwrap_err().code,
        "E-RENDER"
    );

    // Metrics
    let blank = RenderedImage::filled(32, 32, [42, 42, 42, 255]).unwrap();
    assert!(blank.metrics().is_blank);
    assert!(!img.metrics().is_blank);

    // Diff & heatmap
    let same = img.diff(&decoded).unwrap();
    assert!(same.exact_match);
    assert_eq!(same.max_channel_diff, 0);
    assert_eq!(same.rmse, 0.0);
    assert!(same.psnr_db.is_none());
    assert_eq!(same.diff_pixels, 0);

    let mut perturbed = img.clone();
    perturbed.set_pixel(10, 10, [255, 255, 255, 255]);
    perturbed.set_pixel(11, 10, [0, 0, 0, 255]);
    let d = img.diff(&perturbed).unwrap();
    assert!(!d.exact_match);
    assert_eq!(d.diff_pixels, 2);
    assert!(d.max_channel_diff > 50);
    assert!(d.psnr_db.is_some_and(|v| v.is_finite() && v > 10.0));

    let heat = img.diff_heatmap(&perturbed, 8).unwrap();
    assert_eq!(heat.pixel(10, 10).unwrap()[0], 255);
    assert_eq!(img.diff(&blank).unwrap_err().code, "E-RENDER");

    // Contact sheet + error paths (empty, cols=0, pad>64, mismatched dims, narrow tile_w<8)
    let tiles = vec![
        ContactTile {
            label: "T=0000 0.00S".to_string(),
            image: &img,
        },
        ContactTile {
            label: "T=0030 0.50S".to_string(),
            image: &perturbed,
        },
        ContactTile {
            label: "T=0060 1.00S".to_string(),
            image: &img,
        },
    ];
    let sheet = contact_sheet(&tiles, 2, 6).expect("contact sheet");
    assert_eq!(sheet.width(), 6 * 3 + 2 * 66);
    assert_eq!(sheet.height(), 6 * 3 + 2 * 66);
    assert!(!sheet.metrics().is_blank);
    assert_eq!(contact_sheet(&[], 2, 4).unwrap_err().code, "E-RENDER");
    assert_eq!(contact_sheet(&tiles, 0, 4).unwrap_err().code, "E-RENDER");
    assert_eq!(contact_sheet(&tiles, 2, 65).unwrap_err().code, "E-RENDER");
    assert_eq!(
        contact_sheet(
            &[
                ContactTile {
                    label: "a".to_string(),
                    image: &img
                },
                ContactTile {
                    label: "b".to_string(),
                    image: &blank
                },
            ],
            2,
            4
        )
        .unwrap_err()
        .code,
        "E-RENDER"
    );
    let narrow = RenderedImage::filled(4, 4, [100, 100, 100, 255]).unwrap();
    let narrow_sheet = contact_sheet(
        &[ContactTile {
            label: "LONG_LABEL".to_string(),
            image: &narrow,
        }],
        1,
        2,
    )
    .expect("narrow tile sheet must not panic");
    assert_eq!(narrow_sheet.width(), 2 * 2 + 6);
}

#[test]
fn visual_checks_reject_empty_checks_bad_order_and_zero_match_selectors() {
    assert!(
        !all_passed(&[]),
        "all_passed(&[]) must never vacuously pass"
    );

    let frame0 = sample_courtyard_frame(10, 0.0, 0.0);
    let frame_back = sample_courtyard_frame(5, 0.0, 0.0);
    let img = RenderedImage::filled(128, 96, [90, 110, 140, 255]).unwrap();
    let sample = FrameSample {
        frame: &frame0,
        image: &img,
    };

    // 0 samples and 0 checks both fail loudly with E-RENDER.
    assert_eq!(
        evaluate_clip_checks(&[], &[VisualCheck::not_blank()])
            .unwrap_err()
            .code,
        "E-RENDER"
    );
    assert_eq!(
        evaluate_clip_checks(&[sample], &[]).unwrap_err().code,
        "E-RENDER"
    );

    // Out-of-order ticks fail with E-RENDER.
    assert_eq!(
        evaluate_clip_checks(
            &[
                sample,
                FrameSample {
                    frame: &frame_back,
                    image: &img,
                }
            ],
            &[VisualCheck::not_blank()]
        )
        .unwrap_err()
        .code,
        "E-RENDER"
    );

    // Vacuous NotBlank(0, 0) fails validation.
    assert_eq!(
        evaluate_frame_checks(
            &sample,
            &[VisualCheck::NotBlank {
                min_luma_std: 0.0,
                min_mean_luma: 0.0,
            }]
        )
        .unwrap_err()
        .code,
        "E-RENDER"
    );

    // Invalid selector pattern fails loudly.
    assert_eq!(
        evaluate_frame_checks(
            &sample,
            &[VisualCheck::Grounded {
                label: "bad*mid".to_string(),
                ground_y: 0.0,
                max_gap: 0.05,
                max_penetration: 0.05,
            }]
        )
        .unwrap_err()
        .code,
        "E-RENDER"
    );

    // NotBlank diagnostic reports ONLY the failing clause (solid bright gray fails luma_std, NOT mean_luma).
    let bright_flat = RenderedImage::filled(64, 64, [200, 200, 200, 255]).unwrap();
    let nb_res = evaluate_frame_checks(
        &FrameSample {
            frame: &frame0,
            image: &bright_flat,
        },
        &[VisualCheck::not_blank()],
    )
    .unwrap();
    assert!(!nb_res[0].passed);
    assert!(nb_res[0].detail.contains("luma_std"));
    assert!(
        !nb_res[0].detail.contains("mean_luma"),
        "must not emit false mean_luma inequality: {}",
        nb_res[0].detail
    );

    // Zero-match selectors must fail (`passed == false`), never vacuously pass!
    let res = evaluate_frame_checks(
        &sample,
        &[
            VisualCheck::SubjectVisible {
                label: "nonexistent*".to_string(),
                min_coverage_pct: 0.5,
                require_unclipped: false,
            },
            VisualCheck::Grounded {
                label: "nonexistent".to_string(),
                ground_y: 0.0,
                max_gap: 0.05,
                max_penetration: 0.05,
            },
            VisualCheck::NoAabbOverlap {
                label_a: "rover_0".to_string(),
                label_b: "rover_0".to_string(), // only 1 rover -> 0 distinct pairs -> fail!
                margin: 0.0,
            },
            VisualCheck::motion_detected(), // 1 frame -> fail!
        ],
    )
    .expect("evaluate");
    assert!(!all_passed(&res));
    for r in &res {
        assert!(
            !r.passed,
            "expected failure for {}, got pass: {}",
            r.check, r.detail
        );
    }
}

#[cfg(feature = "gpu")]
fn test_backend() -> BackendPref {
    if cfg!(target_os = "macos") {
        // macOS Metal exposes IntegratedGpu/VirtualGpu (no DeviceType::Cpu adapter).
        BackendPref::Auto
    } else {
        BackendPref::Software
    }
}

#[cfg(feature = "gpu")]
#[test]
fn lavapipe_renders_pbr_shadows_point_lights_hdr_emissive_and_translucency() {
    let mut renderer = Renderer::new(RenderConfig {
        width: 320,
        height: 180,
        shadow_size: 512,
        backend: test_backend(),
    })
    .expect("initialize headless renderer");

    if cfg!(target_os = "macos") {
        let dt = renderer.adapter_summary().device_type.as_str();
        assert!(
            matches!(dt, "IntegratedGpu" | "DiscreteGpu" | "VirtualGpu"),
            "expected macOS Metal GPU adapter, got device_type={dt:?}"
        );
    } else {
        assert_eq!(renderer.adapter_summary().device_type, "Cpu");
    }

    // 1. Repeated renders are bit-identical and shadow map visibly darkens ground.
    let frame = sample_courtyard_frame(0, -1.5, 0.0);
    let img_a = renderer.render(&frame).expect("render pass A");
    let img_b = renderer.render(&frame).expect("render pass B");
    assert!(img_a.diff(&img_b).unwrap().exact_match);

    let metrics = img_a.metrics();
    assert!(!metrics.is_blank);
    assert!(
        metrics.mean_luma > 0.10 && metrics.luma_std > 0.05,
        "expected rich lit contrast, got {metrics:?}"
    );

    let mut no_shadow_frame = frame.clone();
    no_shadow_frame.sun.casts_shadow = false;
    let img_no_shadow = renderer
        .render(&no_shadow_frame)
        .expect("render without shadows");
    let shadow_diff = img_a.diff(&img_no_shadow).unwrap();
    assert!(
        shadow_diff.diff_pixels > 50 && shadow_diff.max_channel_diff >= 10,
        "directional PCF shadow map must visibly darken shadowed surfaces: {shadow_diff:?}"
    );
    assert!(img_no_shadow.metrics().mean_luma > metrics.mean_luma);

    // 2. PointLight visibly illuminates nearby geometry in a dark/night scene.
    let mut night_off = Frame {
        camera: Camera {
            eye: Vec3::new(0.0, 2.0, 5.0),
            target: Vec3::new(0.0, 0.5, 0.0),
            up: Vec3::Y,
            fov_y_deg: 50.0,
            near: 0.1,
            far: 50.0,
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
            intensity: 0.0,
            casts_shadow: false,
            ..DirectionalLight::default()
        },
        instances: vec![Instance::new(
            1,
            "wall",
            Primitive::cube(1.5, 1.5, 0.2),
            Vec3::new(0.0, 0.5, 0.0),
            Material::matte(0.8, 0.8, 0.8, 0.6),
        )],
        ..Frame::default()
    };
    let dark_img = renderer.render(&night_off).unwrap();
    night_off.point_lights.push(PointLight {
        position: Vec3::new(0.0, 0.8, 2.0),
        color: [1.0, 0.9, 0.6],
        intensity: 8.0,
        range: 10.0,
        casts_shadow: false,
    });
    let lit_img = renderer.render(&night_off).unwrap();
    assert!(
        lit_img.metrics().mean_luma > dark_img.metrics().mean_luma + 0.05,
        "PointLight must visibly illuminate nearby surface ({:.4} vs {:.4})",
        lit_img.metrics().mean_luma,
        dark_img.metrics().mean_luma
    );

    // 3. Extreme HDR emissive `[1e20, 1e20, 1e20]` clamps cleanly to white (no +inf/+inf NaN).
    let hdr_frame = Frame {
        camera: Camera {
            eye: Vec3::new(0.0, 0.0, 3.0),
            target: Vec3::ZERO,
            up: Vec3::Y,
            fov_y_deg: 50.0,
            near: 0.1,
            far: 50.0,
        },
        instances: vec![Instance::new(
            1,
            "sun_core",
            Primitive::cube(1.0, 1.0, 1.0),
            Vec3::ZERO,
            Material {
                albedo: [1.0, 1.0, 1.0, 1.0],
                metallic: 0.0,
                roughness: 0.5,
                emissive: [1e20, 1e20, 1e20],
                checker_scale: 0.0,
                ..Default::default()
            },
        )],
        ..Frame::default()
    };
    let hdr_img = renderer.render(&hdr_frame).unwrap();
    let center = hdr_img.pixel(160, 90).unwrap();
    assert!(
        center[0] >= 245 && center[1] >= 245 && center[2] >= 245 && center[3] == 255,
        "extreme HDR emissive must tonemap to bright white, got {center:?}"
    );

    // 4. Translucent pane inserted BEFORE an opaque red cube behind it must NOT hide the cube
    //    and must preserve full alpha=255 across the entire readback PNG.
    let trans_frame = Frame {
        camera: Camera {
            eye: Vec3::new(0.0, 0.0, 5.0),
            target: Vec3::ZERO,
            up: Vec3::Y,
            fov_y_deg: 50.0,
            near: 0.1,
            far: 50.0,
        },
        instances: vec![
            // Inserted FIRST in instances vec, closer to camera (`z = 1.5`)
            Instance::new(
                1,
                "glass",
                Primitive::cube(1.4, 1.4, 0.05),
                Vec3::new(0.0, 0.0, 1.5),
                Material {
                    albedo: [0.05, 0.2, 0.95, 0.45],
                    metallic: 0.0,
                    roughness: 0.2,
                    emissive: [0.0, 0.05, 0.25],
                    checker_scale: 0.0,
                    ..Default::default()
                },
            ),
            // Opaque bright red cube behind the glass (`z = 0.0`)
            Instance::new(
                2,
                "red_core",
                Primitive::cube(0.9, 0.9, 0.9),
                Vec3::ZERO,
                Material::emissive(1.0, 0.05, 0.05, 2.0),
            ),
        ],
        ..Frame::default()
    };
    let trans_img = renderer.render(&trans_frame).unwrap();
    let mid = trans_img.pixel(160, 90).unwrap();
    assert!(
        mid[0] > 90 && mid[2] > 60,
        "opaque red cube must visibly blend through translucent blue glass, got {mid:?}"
    );
    assert!(
        trans_img
            .rgba()
            .as_chunks::<4>()
            .0
            .iter()
            .all(|px| px[3] == 255),
        "translucent blending over opaque sky must preserve alpha=255 everywhere"
    );
}

#[cfg(feature = "gpu")]
#[test]
fn lavapipe_bounds_primitive_cache_and_enforces_custom_mesh_limits() {
    let mut renderer = Renderer::new(RenderConfig {
        width: 64,
        height: 48,
        shadow_size: 128,
        backend: test_backend(),
    })
    .expect("initialize headless renderer");

    // Render 540 frames with distinct cube half-extents: cache must stay bounded <= MAX_CACHED_PRIMITIVES.
    for i in 0..540u32 {
        let mut f = Frame::default();
        f.instances.push(Instance::new(
            u64::from(i),
            "box",
            Primitive::cube(0.5 + (i as f32) * 0.001, 0.5, 0.5),
            Vec3::ZERO,
            Material::default(),
        ));
        renderer.render(&f).unwrap();
        assert!(
            renderer.cached_primitive_count() <= MAX_CACHED_PRIMITIVES,
            "primitive cache {} exceeded MAX_CACHED_PRIMITIVES ({MAX_CACHED_PRIMITIVES})",
            renderer.cached_primitive_count()
        );
    }

    // Unreferenced custom mesh is validated but not uploaded; referenced custom meshes stay clean.
    let mut f = Frame::default();
    f.custom_meshes
        .insert("unused".to_string(), build_pyramid_mesh(1.0, 1.0));
    renderer.render(&f).expect("unreferenced custom mesh ok");

    // BackendPref::Hardware fails cleanly with E-RENDER when running on CPU-only Lavapipe.
    if let Err(err) = Renderer::new(RenderConfig {
        width: 64,
        height: 48,
        shadow_size: 128,
        backend: BackendPref::Hardware,
    }) {
        assert_eq!(err.code, "E-RENDER");
    }
}

#[cfg(feature = "gpu")]
#[test]
fn lavapipe_visual_invariants_pass_clean_and_catch_all_planted_visual_bugs() {
    let mut renderer = Renderer::new(RenderConfig {
        width: 256,
        height: 144,
        shadow_size: 512,
        backend: test_backend(),
    })
    .expect("initialize headless renderer");

    // 1. Clean 4-frame clip: rover smoothly drives from x = -3.0 to x = +3.0 grounded at y = 0.
    let clean_frames: Vec<Frame> = (0..4)
        .map(|i| sample_courtyard_frame(i * 15, -3.0 + (i as f32) * 2.0, 0.0))
        .collect();
    let clean_images: Vec<RenderedImage> = clean_frames
        .iter()
        .map(|f| renderer.render(f).expect("render clean frame"))
        .collect();
    let clean_samples: Vec<FrameSample<'_>> = clean_frames
        .iter()
        .zip(&clean_images)
        .map(|(frame, image)| FrameSample { frame, image })
        .collect();

    let checks = vec![
        VisualCheck::not_blank(),
        VisualCheck::motion_detected(),
        VisualCheck::SubjectVisible {
            label: "rover*".to_string(),
            min_coverage_pct: 0.5,
            require_unclipped: true,
        },
        VisualCheck::Grounded {
            label: "rover*".to_string(),
            ground_y: 0.0,
            max_gap: 0.02,
            max_penetration: 0.02,
        },
        VisualCheck::Grounded {
            label: "pillar".to_string(),
            ground_y: 0.0,
            max_gap: 0.02,
            max_penetration: 0.02,
        },
        VisualCheck::NoAabbOverlap {
            label_a: "rover*".to_string(),
            label_b: "pillar".to_string(),
            margin: 0.0,
        },
    ];
    let clean_res = evaluate_clip_checks(&clean_samples, &checks).expect("eval clean");
    assert!(
        all_passed(&clean_res),
        "clean clip should pass all visual checks: {clean_res:#?}"
    );

    // Build and roundtrip a 2x2 contact sheet from the rendered clip.
    let tiles: Vec<ContactTile<'_>> = clean_frames
        .iter()
        .zip(&clean_images)
        .map(|(f, img)| ContactTile {
            label: format!("T={:04} {:.2}S", f.tick, f.elapsed_s),
            image: img,
        })
        .collect();
    let sheet = contact_sheet(&tiles, 2, 6).expect("compose contact sheet");
    let sheet_png = sheet.encode_png().expect("encode contact sheet png");
    assert_eq!(RenderedImage::decode_png(&sheet_png).unwrap(), sheet);

    // 2. Planted Bug A: Floating rover (+0.35m above floor)
    let float_frame = sample_courtyard_frame(10, 0.0, 0.35);
    let float_img = renderer.render(&float_frame).unwrap();
    let res = evaluate_frame_checks(
        &FrameSample {
            frame: &float_frame,
            image: &float_img,
        },
        &[VisualCheck::Grounded {
            label: "rover_0".to_string(),
            ground_y: 0.0,
            max_gap: 0.02,
            max_penetration: 0.02,
        }],
    )
    .unwrap();
    assert!(!res[0].passed);
    assert!(res[0].detail.contains("floating"), "{}", res[0].detail);

    // 3. Planted Bug B: Sinking rover (-0.25m into floor)
    let sink_frame = sample_courtyard_frame(20, 0.0, -0.25);
    let sink_img = renderer.render(&sink_frame).unwrap();
    let res = evaluate_frame_checks(
        &FrameSample {
            frame: &sink_frame,
            image: &sink_img,
        },
        &[VisualCheck::Grounded {
            label: "rover_0".to_string(),
            ground_y: 0.0,
            max_gap: 0.02,
            max_penetration: 0.02,
        }],
    )
    .unwrap();
    assert!(!res[0].passed);
    assert!(res[0].detail.contains("sinking"), "{}", res[0].detail);

    // 4. Planted Bug C: Rover clipping straight into pillar
    let mut overlap_frame = sample_courtyard_frame(30, 0.0, 0.0);
    overlap_frame.instances[3].position = Vec3::new(0.2, 0.45, -2.3);
    let overlap_img = renderer.render(&overlap_frame).unwrap();
    let res = evaluate_frame_checks(
        &FrameSample {
            frame: &overlap_frame,
            image: &overlap_img,
        },
        &[VisualCheck::NoAabbOverlap {
            label_a: "rover_0".to_string(),
            label_b: "pillar".to_string(),
            margin: 0.0,
        }],
    )
    .unwrap();
    assert!(!res[0].passed);
    assert!(res[0].detail.contains("overlaps"), "{}", res[0].detail);

    // 5. Planted Bug D: Off-screen subject
    let mut offscreen_frame = sample_courtyard_frame(40, 0.0, 0.0);
    offscreen_frame.instances[3].position = Vec3::new(0.0, 0.45, 40.0);
    let offscreen_img = renderer.render(&offscreen_frame).unwrap();
    let res = evaluate_frame_checks(
        &FrameSample {
            frame: &offscreen_frame,
            image: &offscreen_img,
        },
        &[VisualCheck::SubjectVisible {
            label: "rover_0".to_string(),
            min_coverage_pct: 0.5,
            require_unclipped: false,
        }],
    )
    .unwrap();
    assert!(!res[0].passed);
    assert!(res[0].detail.contains("off-screen"), "{}", res[0].detail);

    // 6. Planted Bug E: Frozen/static clip
    let frozen_samples = vec![
        FrameSample {
            frame: &clean_frames[0],
            image: &clean_images[0],
        },
        FrameSample {
            frame: &clean_frames[0],
            image: &clean_images[0],
        },
    ];
    let res = evaluate_clip_checks(&frozen_samples, &[VisualCheck::motion_detected()]).unwrap();
    assert!(!res[0].passed);
    assert!(
        res[0].detail.contains("no visible motion"),
        "{}",
        res[0].detail
    );

    // 7. Planted Bug F: Blank / blacked-out render
    let blank_frame = Frame {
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
            intensity: 0.0,
            ..DirectionalLight::default()
        },
        ..Frame::default()
    };
    let blank_img = renderer.render(&blank_frame).unwrap();
    let res = evaluate_frame_checks(
        &FrameSample {
            frame: &blank_frame,
            image: &blank_img,
        },
        &[VisualCheck::not_blank()],
    )
    .unwrap();
    assert!(!res[0].passed);
    assert!(res[0].detail.contains("blank"), "{}", res[0].detail);
}

#[cfg(feature = "gpu")]
reflect! {
    struct RoverState {
        x: f32 = -2.0,
    }
}

#[cfg(feature = "gpu")]
#[test]
fn lavapipe_sim_extraction_and_unaligned_width_never_perturb_sim_hash() {
    fn drive_rover(ctx: &mut scrim_core::Ctx<'_>) -> Result<(), scrim_core::Error> {
        let dt = ctx.dt();
        ctx.res_mut::<RoverState>()?.x += 1.5 * dt;
        Ok(())
    }

    fn build_sim() -> Sim {
        let mut app = App::new();
        app.resource(RoverState::default());
        app.system("drive", drive_rover).writes::<RoverState>();
        app.schedule("[[tick]]\nname = \"drive\"\n")
            .expect("valid schedule");
        app.build(&Config::default()).expect("build sim")
    }

    let extract: ExtractFn = |sim: &Sim| {
        let x = sim.world.try_resource::<RoverState>()?.x;
        Ok(sample_courtyard_frame(sim.tick(), x, 0.0))
    };

    // Unaligned width 137 (137 * 4 = 548 bytes/row, not a multiple of 256) tests readback row stripping.
    let mut renderer = Renderer::new(RenderConfig {
        width: 137,
        height: 89,
        shadow_size: 256,
        backend: test_backend(),
    })
    .expect("Lavapipe unaligned renderer");

    let mut sim_headless = build_sim();
    let mut sim_rendered = build_sim();

    for step in 0..30 {
        sim_headless.step().unwrap();
        sim_rendered.step().unwrap();
        if step % 10 == 0 {
            let frame = extract(&sim_rendered).unwrap();
            let img = renderer.render(&frame).unwrap();
            assert_eq!(img.width(), 137);
            assert_eq!(img.height(), 89);
            assert!(!img.metrics().is_blank);
        }
        assert_eq!(
            sim_headless.hash().unwrap(),
            sim_rendered.hash().unwrap(),
            "read-only render extraction must never perturb Sim::hash() at tick {}",
            sim_rendered.tick()
        );
    }

    // Invalid RenderConfig values fail cleanly with E-RENDER.
    assert_eq!(
        Renderer::new(RenderConfig {
            width: 0,
            ..RenderConfig::default()
        })
        .err()
        .unwrap()
        .code,
        "E-RENDER"
    );
    assert_eq!(
        Renderer::new(RenderConfig {
            shadow_size: 64,
            ..RenderConfig::default()
        })
        .err()
        .unwrap()
        .code,
        "E-RENDER"
    );

    // Empty scene renders sky backdrop cleanly without crashing on empty storage buffers.
    let sky_only = renderer.render(&Frame::default()).expect("render sky only");
    assert!(!sky_only.metrics().is_blank);
}

#[test]
fn contact_sheet_dimensions_enforces_max_decode_bytes_preflight() {
    // 9 frames of 2048x2048 in a 3x3 grid stays under MAX_IMAGE_DIMENSION (16384),
    // yet exceeds MAX_DECODE_BYTES (128 MiB) -> must fail loudly before GPU init.
    let err = scrim_render::contact_sheet_dimensions(9, 2048, 2048, 3, 6).unwrap_err();
    assert_eq!(err.code, "E-RENDER");
    // Valid smaller sheet passes cleanly.
    let (w, h) = scrim_render::contact_sheet_dimensions(4, 320, 180, 2, 6).unwrap();
    assert_eq!(w, 662);
    assert_eq!(h, 414);
}

#[cfg(feature = "gpu")]
#[test]
fn lavapipe_primitive_cache_hits_at_capacity_and_evicts_cleanly_on_miss() {
    let mut renderer = Renderer::new(RenderConfig {
        width: 96,
        height: 64,
        shadow_size: 128,
        backend: test_backend(),
    })
    .expect("initialize headless renderer");

    // Fill cache to exact MAX_CACHED_PRIMITIVES (512) distinct primitives.
    let mut frame_512 = Frame::default();
    for i in 0..MAX_CACHED_PRIMITIVES {
        let half = 0.2 + (i as f32) * 0.001;
        frame_512.instances.push(Instance::new(
            (i + 1) as u64,
            format!("box_{i}"),
            Primitive::cube(half, 0.2, 0.2),
            Vec3::new(((i % 16) as f32) - 8.0, 0.2, ((i / 16) as f32) - 8.0),
            Material::matte(0.7, 0.5, 0.3, 0.5),
        ));
    }
    let img_a = renderer
        .render(&frame_512)
        .expect("render 512 primitives #1");
    // Second render of exact same 512 primitives hits cache without evicting and produces identical pixels.
    let img_b = renderer
        .render(&frame_512)
        .expect("render 512 primitives #2");
    assert_eq!(img_a, img_b);

    // Introducing a 513th distinct primitive triggers safe eviction and renders cleanly.
    let mut frame_513 = Frame::default();
    frame_513.instances.push(Instance::new(
        999,
        "box_513",
        Primitive::cube(1.75, 0.75, 0.75),
        Vec3::new(0.0, 0.75, 0.0),
        Material::matte(0.85, 0.25, 0.20, 0.4),
    ));
    let img_c = renderer
        .render(&frame_513)
        .expect("render 513th primitive after eviction");
    assert!(!img_c.metrics().is_blank);
    assert_ne!(img_c, img_a);
}

#[test]
fn srgb_material_helpers_convert_deterministically_and_preserve_invalid_inputs() {
    use scrim_render::srgb_to_linear_channel;

    // Exact endpoints, -0.0 canonicalization, and linear segment boundary.
    assert_eq!(srgb_to_linear_channel(0.0).to_bits(), 0.0_f32.to_bits());
    assert_eq!(srgb_to_linear_channel(-0.0).to_bits(), 0.0_f32.to_bits());
    assert!((srgb_to_linear_channel(1.0) - 1.0).abs() < 1e-6);
    assert!((srgb_to_linear_channel(0.04045) - (0.04045 / 12.92)).abs() < 1e-7);
    assert!(srgb_to_linear_channel(0.04046) > srgb_to_linear_channel(0.04045));
    // Mid-gray sRGB 0.5 maps to ~0.214 linear light (darker than naive linear 0.5).
    let mid = srgb_to_linear_channel(0.5);
    assert!((mid - 0.214_041_14).abs() < 1e-4, "mid={mid}");

    // Monotonicity across [0, 1].
    let mut prev = -1.0_f32;
    for i in 0..=100 {
        let lin = srgb_to_linear_channel((i as f32) / 100.0);
        assert!(lin >= prev && (0.0..=1.0).contains(&lin));
        prev = lin;
    }

    let matte = Material::matte_srgb(0.92, 0.34, 0.14, 0.40);
    matte.validate("matte_srgb").expect("valid matte_srgb");
    assert_eq!(matte.metallic, 0.0);
    assert!(matte.albedo[0] > matte.albedo[1] && matte.albedo[1] > matte.albedo[2]);

    let metal = Material::metal_srgb(0.80, 0.85, 0.92, 0.22);
    metal.validate("metal_srgb").expect("valid metal_srgb");
    assert_eq!(metal.metallic, 0.85);

    // Out-of-range and NaN inputs must NOT be silently clamped; validate() must reject them.
    for bad in [
        Material::matte_srgb(-0.1, 0.5, 0.5, 0.4),
        Material::matte_srgb(0.5, 1.2, 0.5, 0.4),
        Material::metal_srgb(f32::NAN, 0.5, 0.5, 0.2),
        Material::metal_srgb(f32::INFINITY, 0.5, 0.5, 0.2),
    ] {
        assert_eq!(bad.validate("bad_srgb").unwrap_err().code, "E-RENDER");
    }
}

#[cfg(feature = "gpu")]
#[test]
fn lavapipe_metallic_specular_ibl_reflects_sky_and_respects_zero_ambient() {
    let mut renderer = Renderer::new(RenderConfig {
        width: 96,
        height: 96,
        shadow_size: 128,
        backend: test_backend(),
    })
    .expect("initialize headless renderer");

    let mut frame = Frame {
        camera: Camera {
            eye: Vec3::new(0.0, 0.0, 3.0),
            target: Vec3::ZERO,
            up: Vec3::Y,
            fov_y_deg: 45.0,
            near: 0.1,
            far: 50.0,
        },
        environment: Environment {
            sky_top: [0.2, 0.5, 1.0],
            sky_horizon: [0.6, 0.8, 1.0],
            ground_color: [0.1, 0.1, 0.1],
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
        instances: vec![Instance::new(
            1,
            "chrome_orb",
            Primitive::sphere(1.0),
            Vec3::ZERO,
            Material::metal_srgb(0.95, 0.95, 0.98, 0.12),
        )],
        ..Frame::default()
    };

    // With ambient_intensity == 0 and sun.intensity == 0, center pixel of the sphere must be pure black (zero leak).
    let dark = renderer.render(&frame).expect("render unlit metal");
    let c_dark = dark.pixel(48, 48).expect("center pixel in bounds");
    assert_eq!(
        [c_dark[0], c_dark[1], c_dark[2]],
        [0, 0, 0],
        "zero ambient + zero sun must have zero specular IBL leak, got {c_dark:?}"
    );

    // Turning on sky ambient must light the metallic sphere via analytic sky specular reflection.
    frame.environment.ambient_intensity = 0.65;
    let lit = renderer.render(&frame).expect("render sky-lit metal");
    let c_lit = lit.pixel(48, 48).expect("center pixel in bounds");
    assert!(
        c_lit[2] > 60 && c_lit[2] >= c_lit[0],
        "polished metal under blue sky ambient should reflect bright cool sky, got {c_lit:?}"
    );
}

#[cfg(feature = "gpu")]
#[test]
fn lavapipe_shader_blocks_backlit_sun_ibl_leak_and_survives_extreme_scale_and_hdr_fog() {
    let mut renderer = Renderer::new(RenderConfig {
        width: 96,
        height: 96,
        shadow_size: 128,
        backend: test_backend(),
    })
    .expect("initialize headless renderer");

    // 1. Backlit grazing surface (`n_dot_l = -0.04 < 0`) with `sun.casts_shadow = false`,
    //    `sun.intensity = 3.0`: must stay completely dark both at `ambient_intensity = 0.0`
    //    AND at `ambient_intensity = 0.5` with black sky (proving both gates block `sun_ibl`).
    let mut backlit = Frame {
        camera: Camera {
            eye: Vec3::new(10.0, 0.4, 0.0),
            target: Vec3::new(0.0, 0.0, 0.0),
            up: Vec3::Y,
            fov_y_deg: 35.0,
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
            // Rays travel slightly UPWARD (+Y) so `to_sun = -direction` points slightly BELOW horizon (-Y).
            direction: Vec3::new(0.999, 0.04, 0.0),
            color: [1.0, 1.0, 1.0],
            intensity: 3.0,
            casts_shadow: false,
            shadow_bounds: None,
            shadow_bias: None,
            shadow_cascade: None,
            light_filter: None,
        },
        instances: vec![
            Instance::new(
                1,
                "grazing_quad",
                Primitive::plane(8.0, 8.0),
                Vec3::ZERO,
                Material::metal(0.95, 0.95, 0.95, 0.04),
            )
            .with_cast_shadow(false),
        ],
        ..Frame::default()
    };
    for amb in [0.0_f32, 0.5_f32] {
        backlit.environment.ambient_intensity = amb;
        let backlit_img = renderer.render(&backlit).expect("render backlit quad");
        let center_backlit = backlit_img.pixel(48, 48).expect("center pixel");
        assert_eq!(
            [center_backlit[0], center_backlit[1], center_backlit[2]],
            [0, 0, 0],
            "backlit grazing unshadowed surface (ambient={amb}) must not leak sun_ibl, got {center_backlit:?}"
        );
    }

    // 2. Extreme `Instance::scale` on ALL axes (including camera-facing +Z normal):
    //    - `1e23` scale -> `inv_scale = 1e-23` -> `dot(n_raw, n_raw)` underflows f32 to 0.0
    //    - `1e-23` scale -> `inv_scale = 1e23` -> `dot(n_raw, n_raw)` overflows f32 to +inf
    //    Both must render clean warm shading with zero NaN normal corruption.
    for (half, scale) in [(1e-23_f32, 1e23_f32), (1e23_f32, 1e-23_f32)] {
        let extreme_scale = Frame {
            camera: Camera {
                eye: Vec3::new(0.0, 0.0, 4.0),
                target: Vec3::ZERO,
                up: Vec3::Y,
                fov_y_deg: 45.0,
                near: 0.1,
                far: 100.0,
            },
            environment: Environment {
                sky_top: [0.4, 0.6, 0.9],
                sky_horizon: [0.6, 0.7, 0.8],
                ground_color: [0.2, 0.2, 0.2],
                ambient_intensity: 0.8,
                fog_color: [0.0, 0.0, 0.0],
                fog_density: 0.0,
                transparent_background: false,
            },
            sun: DirectionalLight {
                direction: Vec3::new(0.0, -0.3, -1.0),
                color: [1.0, 0.95, 0.9],
                intensity: 2.5,
                casts_shadow: false,
                shadow_bounds: None,
                shadow_bias: None,
                shadow_cascade: None,
                light_filter: None,
            },
            instances: vec![
                Instance::new(
                    1,
                    "unit_world_cube",
                    Primitive::cube(half, half, half),
                    Vec3::ZERO,
                    Material::matte(0.85, 0.35, 0.20, 0.5),
                )
                .with_scale(Vec3::splat(scale))
                .with_cast_shadow(false),
            ],
            ..Frame::default()
        };
        let scale_img = renderer
            .render(&extreme_scale)
            .expect("render extreme scale without NaN normals");
        let c_scale = scale_img.pixel(48, 48).expect("center pixel");
        assert!(
            c_scale[0] > 80 && c_scale[0] > c_scale[2],
            "extreme-scale (scale={scale:e}) front face should shade warm red-orange, got {c_scale:?}"
        );
    }

    // 3. Extreme HDR sun intensity + heavy distance fog must converge cleanly to fog color (no Inf*0 NaN).
    let extreme_fog = Frame {
        camera: Camera {
            eye: Vec3::new(0.0, 0.0, 12.0),
            target: Vec3::ZERO,
            up: Vec3::Y,
            fov_y_deg: 45.0,
            near: 0.1,
            far: 100.0,
        },
        environment: Environment {
            sky_top: [0.1, 0.2, 0.4],
            sky_horizon: [0.2, 0.3, 0.5],
            ground_color: [0.1, 0.1, 0.1],
            ambient_intensity: 0.5,
            fog_color: [0.15, 0.35, 0.65],
            fog_density: 10.0,
            transparent_background: false,
        },
        sun: DirectionalLight {
            direction: Vec3::new(0.0, 0.0, -1.0),
            color: [1.0, 1.0, 1.0],
            intensity: 1e38,
            casts_shadow: false,
            shadow_bounds: None,
            shadow_bias: None,
            shadow_cascade: None,
            light_filter: None,
        },
        instances: vec![
            Instance::new(
                1,
                "fog_box",
                Primitive::cube(4.0, 4.0, 1.0),
                Vec3::ZERO,
                Material::matte(0.9, 0.9, 0.9, 0.5),
            )
            .with_cast_shadow(false),
        ],
        ..Frame::default()
    };
    let fog_img = renderer
        .render(&extreme_fog)
        .expect("render extreme HDR + dense fog");
    let c_fog = fog_img.pixel(48, 48).expect("center pixel");
    assert!(
        c_fog[2] > c_fog[1] && c_fog[1] > c_fog[0] && c_fog[2] > 120,
        "dense blue fog over 1e38 HDR surface must converge cleanly to blue fog color, got {c_fog:?}"
    );
}

#[cfg(feature = "cli")]
#[test]
fn cli_inspect_and_clip_honor_declarative_sim_scene() {
    use scrim::{Game, Host};
    use scrim_core::{App, Name, Plugin, Sim, Transform};
    use scrim_render::cli::run_inspect;
    use std::sync::atomic::{AtomicU64, Ordering};

    fn build_prop(_app: &mut App) {}
    static PROP_PLUGIN: Plugin = Plugin {
        name: "prop_scene",
        doc: "Scene prop test plugin",
        build: build_prop,
        methods: &[],
        assertions: &[],
    };
    static PROP_GAME: Game = Game {
        name: "prop-test",
        doc: "Scene render CLI test",
        plugins: &[&PROP_PLUGIN],
        verbs: &[],
        root: ".",
    };

    fn extract_scene_props(sim: &Sim) -> Result<Frame, scrim_core::Error> {
        let mut frame = Frame::from_sim(sim)?;
        frame.camera = Camera {
            eye: Vec3::new(0.0, 4.0, 9.0),
            target: Vec3::new(0.0, 1.0, 0.0),
            up: Vec3::Y,
            fov_y_deg: 45.0,
            near: 0.1,
            far: 100.0,
        };
        let xfs = sim.world.try_column::<Transform>()?;
        let names = sim.world.try_column::<Name>()?;
        for (idx, (e, xf)) in xfs.iter().enumerate() {
            let label = names
                .get(e)
                .map_or_else(|| format!("e{idx}"), |n| n.name.clone());
            frame.instances.push(Instance::new(
                (idx + 1) as u64,
                label,
                Primitive::cube(0.75, 0.75, 0.75),
                xf.translation,
                Material::matte_srgb(0.85, 0.35, 0.20, 0.45),
            ));
        }
        Ok(frame)
    }

    static CTR: AtomicU64 = AtomicU64::new(1);
    let tmp = std::env::temp_dir().join(format!(
        "scrim_render_scene_cli_{}_{}",
        std::process::id(),
        CTR.fetch_add(1, Ordering::Relaxed)
    ));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(tmp.join("scenes")).unwrap();
    std::fs::create_dir_all(tmp.join("scenarios")).unwrap();

    std::fs::write(
        tmp.join("scenes/arena.toml"),
        r#"
name = "arena"
[[entity]]
name = "beacon_cube"
[entity.components.transform]
translation = [0.0, 1.0, 0.0]
"#,
    )
    .unwrap();
    let sc_path = tmp.join("scenarios/smoke.toml");
    std::fs::write(
        &sc_path,
        r#"
name = "smoke"
[sim]
plugins = ["prop_scene"]
scene = "../scenes/arena.toml"
ticks = 5
"#,
    )
    .unwrap();

    let mut host = Host::new(&PROP_GAME);
    let args = vec![
        sc_path.to_str().unwrap().to_string(),
        "--at".into(),
        "5".into(),
    ];
    let inspected = run_inspect(&mut host, &args, extract_scene_props).unwrap();
    assert_eq!(inspected["ok"], true, "{inspected}");
    let insts = inspected["instances"].as_array().unwrap();
    assert!(
        insts.iter().any(|i| i["label"] == "beacon_cube"),
        "inspect must see entity spawned from [sim] scene: {inspected}"
    );

    #[cfg(feature = "gpu")]
    {
        use scrim_render::cli::run_clip;
        let out_png = tmp.join("scene_clip.png");
        let insp_json = tmp.join("scene_clip_inspect.json");
        let clip_args = vec![
            sc_path.to_str().unwrap().to_string(),
            "--frames".into(),
            "2".into(),
            "--width".into(),
            "96".into(),
            "--height".into(),
            "64".into(),
            "--shadow-size".into(),
            "128".into(),
            "--backend".into(),
            "auto".into(),
            "--out".into(),
            out_png.to_str().unwrap().to_string(),
            "--inspect-out".into(),
            insp_json.to_str().unwrap().to_string(),
        ];
        let clipped = run_clip(&mut host, &clip_args, extract_scene_props).unwrap();
        assert_eq!(clipped["ok"], true, "{clipped}");
        assert!(out_png.is_file(), "clip contact sheet must be written");
        let insp_doc: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&insp_json).unwrap()).unwrap();
        let clip_insts = insp_doc["frames"][0]["instances"].as_array().unwrap();
        assert!(
            clip_insts.iter().any(|i| i["label"] == "beacon_cube"),
            "clip must render entity spawned from [sim] scene: {insp_doc}"
        );
    }

    let _ = std::fs::remove_dir_all(&tmp);
}
