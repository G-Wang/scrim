use super::*;
use crate::image::RenderedImage;
use crate::ir::{
    Camera, DirectionalLight, Environment, Frame, Instance, Material, PlanarReflectionConfig,
    PostFxConfig, Primitive, ReflectionProbeBakeSpec, ReflectionProbeConfig, ReflectionProbeData,
    TonemapMode,
};
use crate::mesh::Aabb;
use crate::multiview::{
    InstanceSelection, MultiviewCapture, MultiviewConfig, ViewCamera, ViewSpec,
};
use crate::surface_shader::SurfaceShaderData;
use scrim_core::glam::Vec3;

fn new_test_renderer(width: u32, height: u32) -> Renderer {
    Renderer::new(RenderConfig {
        width,
        height,
        shadow_size: 256,
        backend: BackendPref::Auto,
    })
    .expect("renderer init")
}

/// Exact Issue #146 640×360 AgX HDR room with polished floor (planar reflection),
/// curved polished sphere (`reflection_strength = 0`), and toggleable emissive panel.
fn issue_146_room_frame(panel_emissive: [f32; 3], sphere_roughness: f32) -> Frame {
    let mut frame = Frame {
        camera: Camera {
            eye: Vec3::new(0.0, 1.6, 4.0),
            target: Vec3::new(0.0, 0.8, 0.0),
            up: Vec3::Y,
            fov_y_deg: 51.0,
            near: 0.02,
            far: 50.0,
        },
        environment: Environment {
            ambient_intensity: 0.45,
            fog_density: 0.0,
            ..Environment::default()
        },
        sun: DirectionalLight {
            intensity: 0.0,
            casts_shadow: false,
            ..DirectionalLight::default()
        },
        post_fx: PostFxConfig {
            hdr_pipeline: true,
            tonemap: TonemapMode::AgX,
            ..PostFxConfig::default()
        },
        planar_reflection: Some(PlanarReflectionConfig {
            plane_y: 0.0,
            resolution_scale: 1.0,
            clip_bias: 0.01,
            distortion_scale: 0.0,
            filter_mips: 0,
        }),
        ..Frame::default()
    };

    let mut floor_mat = Material::metal(0.88, 0.88, 0.88, 0.065);
    floor_mat.reflection_strength = 1.0;
    frame.instances.push(Instance::new(
        1,
        "floor",
        Primitive::Cube {
            half_extents: Vec3::new(7.0, 0.05, 6.0),
        },
        Vec3::new(0.0, -0.05, 0.0),
        floor_mat,
    ));

    let sphere_mat = Material::metal(0.88, 0.88, 0.88, sphere_roughness);
    frame.instances.push(Instance::new(
        2,
        "curved_metal_sphere",
        Primitive::Sphere {
            radius: 0.8,
            segments: 48,
            rings: 32,
        },
        Vec3::new(0.0, 0.8, 0.0),
        sphere_mat,
    ));

    let mut panel_mat = Material::matte(0.12, 0.12, 0.14, 0.6);
    panel_mat.emissive = panel_emissive;
    frame.instances.push(Instance::new(
        3,
        "forge_panel",
        Primitive::Cube {
            half_extents: Vec3::new(0.63, 0.52, 0.025),
        },
        Vec3::new(1.95, 0.96, -0.25),
        panel_mat,
    ));
    frame
}

fn pixel_rgb(img: &RenderedImage, x: u32, y: u32) -> [u8; 3] {
    let idx = ((y * img.width() + x) * 4) as usize;
    let b = img.rgba();
    [b[idx], b[idx + 1], b[idx + 2]]
}

fn count_rect_changed(
    a: &RenderedImage,
    b: &RenderedImage,
    x0: u32,
    x1: u32,
    y0: u32,
    y1: u32,
) -> usize {
    let mut changed = 0usize;
    for y in y0..y1 {
        for x in x0..x1 {
            let idx = ((y * a.width() + x) * 4) as usize;
            if a.rgba()[idx..idx + 4] != b.rgba()[idx..idx + 4] {
                changed += 1;
            }
        }
    }
    changed
}

struct SphereMetrics {
    changed_px: usize,
    peak_r_delta: i32,
    peak_b_delta: i32,
    right_energy: i64,
    left_energy: i64,
    quarter_max_px: usize,
}

fn measure_sphere_disk(
    off: &RenderedImage,
    on: &RenderedImage,
    cx: i32,
    cy: i32,
    radius: i32,
) -> SphereMetrics {
    let r2 = radius * radius;
    let mut changed_px = 0usize;
    let mut peak_r_delta = 0i32;
    let mut peak_b_delta = 0i32;
    let mut right_energy = 0i64;
    let mut left_energy = 0i64;
    let mut deltas = Vec::new();
    for y in (cy - radius).max(0)..=(cy + radius).min(off.height() as i32 - 1) {
        for x in (cx - radius).max(0)..=(cx + radius).min(off.width() as i32 - 1) {
            let dx = x - cx;
            let dy = y - cy;
            if dx * dx + dy * dy > r2 {
                continue;
            }
            let a = pixel_rgb(off, x as u32, y as u32);
            let b = pixel_rgb(on, x as u32, y as u32);
            if a != b {
                changed_px += 1;
            }
            let dr = i32::from(b[0]) - i32::from(a[0]);
            let db = i32::from(b[2]) - i32::from(a[2]);
            if dr > peak_r_delta {
                peak_r_delta = dr;
                peak_b_delta = db;
            }
            let warm = (dr - db).max(0) as i64;
            if x > cx {
                right_energy += warm;
            } else if x < cx - 20 {
                left_energy += warm;
            }
            deltas.push(dr);
        }
    }
    let thresh = (peak_r_delta / 4).max(1);
    let quarter_max_px = deltas.into_iter().filter(|&d| d >= thresh).count();
    SphereMetrics {
        changed_px,
        peak_r_delta,
        peak_b_delta,
        right_energy,
        left_energy,
        quarter_max_px,
    }
}

#[test]
fn issue_146_curved_metal_picks_up_local_emissive_panel_alongside_planar_pass() {
    let mut renderer = new_test_renderer(640, 360);
    assert!(
        renderer.hdr_supported(),
        "test adapter must support linear HDR for Issue #146 repro"
    );

    let mut off_frame = issue_146_room_frame([0.0, 0.0, 0.0], 0.065);
    let mut on_frame = issue_146_room_frame([6.0, 0.38, 0.05], 0.065);

    // Baseline without reflection probe: floor reflects panel, curved sphere interior has 0 changes.
    let base_off = renderer.render(&off_frame).expect("render base off");
    let base_on = renderer.render(&on_frame).expect("render base on");
    let base_sphere = measure_sphere_disk(&base_off, &base_on, 320, 180, 73);
    assert_eq!(
        base_sphere.changed_px, 0,
        "without reflection_probe, sphere interior should match Issue #146 baseline"
    );

    // Bake stateless octahedral HDR probes (excluding the hero sphere so it doesn't self-occlude).
    let bake_spec = ReflectionProbeBakeSpec::new(Vec3::new(0.0, 0.8, 0.0))
        .with_clip(0.05, 40.0)
        .with_face_size(64)
        .with_probe_size(64)
        .with_mip_levels(5)
        .with_exclude_ids([2]);
    let probe_off = renderer
        .bake_reflection_probe(&off_frame, &bake_spec)
        .expect("bake off probe");
    let probe_on = renderer
        .bake_reflection_probe(&on_frame, &bake_spec)
        .expect("bake on probe");
    assert_ne!(probe_off.content_hash(), probe_on.content_hash());

    let room_box = Aabb {
        min: Vec3::new(-7.0, 0.0, -6.0),
        max: Vec3::new(7.0, 4.0, 6.0),
    };
    off_frame.reflection_probe = Some(
        ReflectionProbeConfig::new(Vec3::new(0.0, 0.8, 0.0), probe_off).with_box_bounds(room_box),
    );
    on_frame.reflection_probe = Some(
        ReflectionProbeConfig::new(Vec3::new(0.0, 0.8, 0.0), probe_on).with_box_bounds(room_box),
    );

    let telemetry = renderer.frame_rendering_telemetry(&on_frame);
    assert!(telemetry.reflection_probe_active);
    assert_eq!(telemetry.reflection_probe_size, 64);
    assert!(telemetry.planar_reflection_active);

    let img_off = renderer.render(&off_frame).expect("render probed off");
    let img_on = renderer.render(&on_frame).expect("render probed on");

    // Planar floor reflection continues working alongside the probe.
    let floor_refl_changed = count_rect_changed(&img_off, &img_on, 434, 535, 267, 352);
    assert!(
        floor_refl_changed > 3_000,
        "planar reflection on floor regressed: only {floor_refl_changed} changed px"
    );

    // Curved sphere interior now shows a strong, localized warm orange panel reflection!
    let sphere = measure_sphere_disk(&img_off, &img_on, 320, 180, 73);
    assert!(
        sphere.changed_px > 400 && sphere.changed_px < 10_000,
        "expected localized sphere reflection response, got {} changed px",
        sphere.changed_px
    );
    assert!(
        sphere.peak_r_delta > 80 && sphere.peak_r_delta > sphere.peak_b_delta + 50,
        "expected strong warm orange highlight on sphere, got peak_r_delta={}, peak_b_delta={}",
        sphere.peak_r_delta,
        sphere.peak_b_delta
    );
    assert!(
        sphere.right_energy > sphere.left_energy * 4 && sphere.right_energy > 10_000,
        "reflection must localize toward +X panel (right_energy={}, left_energy={})",
        sphere.right_energy,
        sphere.left_energy
    );
}

#[test]
fn reflection_probe_roughness_broadens_and_softens_monotonically() {
    let mut renderer = new_test_renderer(320, 180);
    assert!(renderer.hdr_supported());

    let off_base = issue_146_room_frame([0.0, 0.0, 0.0], 0.065);
    let on_base = issue_146_room_frame([6.0, 0.38, 0.05], 0.065);
    let bake_spec = ReflectionProbeBakeSpec::new(Vec3::new(0.0, 0.8, 0.0))
        .with_face_size(64)
        .with_probe_size(64)
        .with_mip_levels(5)
        .with_exclude_ids([2]);
    let probe_off = renderer
        .bake_reflection_probe(&off_base, &bake_spec)
        .expect("bake off");
    let probe_on = renderer
        .bake_reflection_probe(&on_base, &bake_spec)
        .expect("bake on");

    let roughnesses = [0.065_f32, 0.28, 0.55, 0.85];
    let mut peaks = Vec::new();
    let mut footprints = Vec::new();
    for &r in &roughnesses {
        let mut f_off = issue_146_room_frame([0.0, 0.0, 0.0], r);
        let mut f_on = issue_146_room_frame([6.0, 0.38, 0.05], r);
        f_off.planar_reflection = None;
        f_on.planar_reflection = None;
        f_off.reflection_probe = Some(ReflectionProbeConfig::new(
            Vec3::new(0.0, 0.8, 0.0),
            probe_off.clone(),
        ));
        f_on.reflection_probe = Some(ReflectionProbeConfig::new(
            Vec3::new(0.0, 0.8, 0.0),
            probe_on.clone(),
        ));
        let img_off = renderer.render(&f_off).expect("render off");
        let img_on = renderer.render(&f_on).expect("render on");
        let m = measure_sphere_disk(&img_off, &img_on, 160, 90, 36);
        peaks.push(m.peak_r_delta);
        footprints.push(m.quarter_max_px);
    }

    assert!(
        peaks[0] > peaks[1] && peaks[1] > peaks[2] && peaks[2] > peaks[3] && peaks[3] >= 5,
        "peak highlight must soften monotonically as roughness rises: peaks={peaks:?}"
    );
    assert!(
        footprints[0] < footprints[1]
            && footprints[1] < footprints[2]
            && footprints[2] < footprints[3],
        "highlight footprint must widen monotonically as roughness rises: footprints={footprints:?}"
    );
}

#[test]
fn reflection_probe_box_projection_shifts_parallax_and_falls_back_outside() {
    let mut renderer = new_test_renderer(256, 256);
    assert!(renderer.hdr_supported());

    // Analytic probe with a sharp bright orange patch centered on +X (dir.x > 0.92).
    let probe = ReflectionProbeData::from_linear_env_fn(64, 5, |dir| {
        if dir.x > 0.92 && dir.y.abs() < 0.35 && dir.z.abs() < 0.35 {
            [8.0, 1.0, 0.1]
        } else {
            [0.02, 0.02, 0.03]
        }
    })
    .expect("analytic probe");

    let room_box = Aabb {
        min: Vec3::new(-3.0, 0.0, -3.0),
        max: Vec3::new(3.0, 3.0, 3.0),
    };

    // Sphere offset along +Z inside room_box -> box projection pulls the +X wall reflection parallax.
    let mut frame_inside = Frame {
        camera: Camera {
            eye: Vec3::new(0.0, 1.2, 4.2),
            target: Vec3::new(0.0, 1.0, 1.8),
            up: Vec3::Y,
            fov_y_deg: 45.0,
            near: 0.1,
            far: 40.0,
        },
        environment: Environment {
            ambient_intensity: 0.0,
            fog_density: 0.0,
            ..Environment::default()
        },
        sun: DirectionalLight {
            intensity: 0.0,
            casts_shadow: false,
            ..DirectionalLight::default()
        },
        post_fx: PostFxConfig {
            hdr_pipeline: true,
            tonemap: TonemapMode::AgX,
            ..PostFxConfig::default()
        },
        ..Frame::default()
    };
    frame_inside.instances.push(Instance::new(
        1,
        "offset_sphere",
        Primitive::Sphere {
            radius: 0.6,
            segments: 40,
            rings: 28,
        },
        Vec3::new(0.0, 1.0, 1.8),
        Material::metal(0.95, 0.95, 0.95, 0.05),
    ));

    let mut unbounded = frame_inside.clone();
    unbounded.reflection_probe = Some(ReflectionProbeConfig::new(
        Vec3::new(0.0, 1.0, 0.0),
        probe.clone(),
    ));
    let mut boxed = frame_inside.clone();
    boxed.reflection_probe = Some(
        ReflectionProbeConfig::new(Vec3::new(0.0, 1.0, 0.0), probe.clone())
            .with_box_bounds(room_box),
    );
    let img_unbounded = renderer.render(&unbounded).expect("unbounded");
    let img_boxed = renderer.render(&boxed).expect("boxed");
    let diff = img_unbounded.diff(&img_boxed).expect("diff");
    assert!(
        diff.diff_pixels > 150,
        "box projection must visibly shift reflection parallax for offset sphere (changed={})",
        diff.diff_pixels
    );

    // Sphere placed strictly outside room_box must fall back bit-identically to unprojected directions.
    let mut outside_unbounded = unbounded.clone();
    outside_unbounded.camera.eye = Vec3::new(0.0, 1.2, 8.2);
    outside_unbounded.camera.target = Vec3::new(0.0, 1.0, 5.5);
    outside_unbounded.instances[0].position = Vec3::new(0.0, 1.0, 5.5);
    let mut outside_boxed = outside_unbounded.clone();
    outside_boxed.reflection_probe =
        Some(ReflectionProbeConfig::new(Vec3::new(0.0, 1.0, 0.0), probe).with_box_bounds(room_box));
    let out_u = renderer.render(&outside_unbounded).expect("out unbounded");
    let out_b = renderer.render(&outside_boxed).expect("out boxed");
    assert_eq!(
        out_u.rgba(),
        out_b.rgba(),
        "receiver outside box_bounds must fall back bit-identically to unprojected probe"
    );
}

#[test]
fn reflection_probe_stateless_legacy_parity_and_non_recursive_bake_isolation() {
    let mut renderer = new_test_renderer(160, 120);
    renderer.set_timing_enabled(true);

    let mut base = Frame {
        camera: Camera {
            eye: Vec3::new(0.0, 1.4, 3.2),
            target: Vec3::new(0.0, 0.8, 0.0),
            up: Vec3::Y,
            fov_y_deg: 50.0,
            near: 0.05,
            far: 40.0,
        },
        environment: Environment {
            ambient_intensity: 0.35,
            fog_density: 0.0,
            ..Environment::default()
        },
        ..Frame::default()
    };
    base.instances.push(Instance::new(
        10,
        "sphere",
        Primitive::Sphere {
            radius: 0.7,
            segments: 32,
            rings: 20,
        },
        Vec3::new(0.0, 0.8, 0.0),
        Material::metal(0.9, 0.9, 0.9, 0.1),
    ));

    let probe_red =
        ReflectionProbeData::from_linear_env_fn(16, 3, |_| [4.0, 0.1, 0.1]).expect("red probe");
    let probe_blue =
        ReflectionProbeData::from_linear_env_fn(16, 3, |_| [0.1, 0.2, 4.0]).expect("blue probe");

    let legacy_a = renderer.render(&base).expect("legacy A");

    let mut frame_red = base.clone();
    frame_red.reflection_probe = Some(ReflectionProbeConfig::new(
        Vec3::new(0.0, 0.8, 0.0),
        probe_red.clone(),
    ));
    let mut frame_blue = base.clone();
    frame_blue.reflection_probe = Some(ReflectionProbeConfig::new(
        Vec3::new(0.0, 0.8, 0.0),
        probe_blue,
    ));

    let img_red_1 = renderer.render(&frame_red).expect("red 1");
    let img_blue = renderer.render(&frame_blue).expect("blue");
    let img_red_2 = renderer.render(&frame_red).expect("red 2");
    let legacy_b = renderer.render(&base).expect("legacy B");

    assert_ne!(img_red_1.rgba(), legacy_a.rgba());
    assert_ne!(img_red_1.rgba(), img_blue.rgba());
    assert_eq!(
        img_red_1.rgba(),
        img_red_2.rgba(),
        "identical Frame must produce bit-identical pixels regardless of intervening probes"
    );
    assert_eq!(
        legacy_a.rgba(),
        legacy_b.rgba(),
        "disabling reflection_probe must restore bit-identical legacy pixels"
    );

    // intensity == 0.0 must also produce bit-exact legacy pixels and inactive telemetry.
    let mut frame_zero = base.clone();
    frame_zero.reflection_probe = Some(
        ReflectionProbeConfig::new(Vec3::new(0.0, 0.8, 0.0), probe_red.clone()).with_intensity(0.0),
    );
    let tel_zero = renderer.frame_rendering_telemetry(&frame_zero);
    assert!(!tel_zero.reflection_probe_active);
    assert_eq!(tel_zero.reflection_probe_size, 0);
    let img_zero = renderer.render(&frame_zero).expect("zero intensity");
    assert_eq!(img_zero.rgba(), legacy_a.rgba());

    // Observer isolation + non-recursion of bake_reflection_probe:
    let stats_before = renderer.last_render_stats().cloned();
    let shadow_before = renderer.last_shadow_diagnostics().to_vec();
    let ss_misses_before = renderer.last_surface_shader_misses().cloned();
    let timing_before = renderer.last_frame_timing().cloned();

    let bake_spec = ReflectionProbeBakeSpec::new(Vec3::new(0.0, 0.8, 0.0))
        .with_face_size(32)
        .with_probe_size(16)
        .with_mip_levels(3)
        .with_exclude_ids([10]);
    let baked_clean = renderer
        .bake_reflection_probe(&base, &bake_spec)
        .expect("bake clean");
    let baked_from_probed = renderer
        .bake_reflection_probe(&frame_red, &bake_spec)
        .expect("bake from frame with existing probe");
    assert_eq!(
        baked_clean.content_hash(),
        baked_from_probed.content_hash(),
        "bake_reflection_probe must strip any existing reflection_probe to forbid recursion"
    );
    assert_eq!(renderer.last_render_stats(), stats_before.as_ref());
    assert_eq!(renderer.last_shadow_diagnostics(), shadow_before.as_slice());
    assert_eq!(
        renderer.last_surface_shader_misses(),
        ss_misses_before.as_ref()
    );
    assert_eq!(renderer.last_frame_timing(), timing_before.as_ref());
}

#[test]
fn reflection_probe_exclude_ids_sdr_surface_shader_and_multiview() {
    let mut renderer = new_test_renderer(160, 120);

    // 1. exclude_ids prevents self-occlusion when baking inside surrounding dark walls.
    let mut enclosed = Frame {
        environment: Environment {
            sky_top: [4.0, 2.0, 0.5],
            sky_horizon: [4.0, 2.0, 0.5],
            ground_color: [4.0, 2.0, 0.5],
            ambient_intensity: 0.2,
            fog_density: 0.0,
            ..Environment::default()
        },
        sun: DirectionalLight {
            intensity: 0.0,
            casts_shadow: false,
            ..DirectionalLight::default()
        },
        ..Frame::default()
    };
    let spec_incl = ReflectionProbeBakeSpec::new(Vec3::new(0.0, 1.0, 0.0))
        .with_face_size(16)
        .with_probe_size(16)
        .with_mip_levels(3);
    for (i, pos) in [
        Vec3::new(1.0, 1.0, 0.0),
        Vec3::new(-1.0, 1.0, 0.0),
        Vec3::new(0.0, 2.0, 0.0),
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(0.0, 1.0, 1.0),
        Vec3::new(0.0, 1.0, -1.0),
    ]
    .into_iter()
    .enumerate()
    {
        enclosed.instances.push(Instance::new(
            200,
            format!("wall_{i}"),
            Primitive::Cube {
                half_extents: Vec3::splat(0.45),
            },
            pos,
            Material::matte(0.0, 0.0, 0.0, 1.0),
        ));
    }
    let dark_probe = renderer
        .bake_reflection_probe(&enclosed, &spec_incl)
        .expect("bake dark walls");
    let bright_probe = renderer
        .bake_reflection_probe(&enclosed, &spec_incl.with_exclude_ids([200]))
        .expect("bake excluded walls");
    let dark_sample = dark_probe.sample_linear(Vec3::X, 0.04);
    let bright_sample = bright_probe.sample_linear(Vec3::X, 0.04);
    assert!(
        bright_sample[0] > dark_sample[0] + 2.0,
        "exclude_ids must remove blocking walls: bright={bright_sample:?}, dark={dark_sample:?}"
    );

    // 2. SDR mode + SurfaceShader + MultiviewCapture compatibility.
    let probe_green =
        ReflectionProbeData::from_linear_env_fn(16, 3, |_| [0.1, 3.0, 0.2]).expect("green probe");
    let mut sdr_frame = Frame {
        camera: Camera {
            eye: Vec3::new(0.0, 1.2, 3.0),
            target: Vec3::new(0.0, 0.8, 0.0),
            up: Vec3::Y,
            fov_y_deg: 50.0,
            near: 0.05,
            far: 40.0,
        },
        environment: Environment {
            ambient_intensity: 0.2,
            fog_density: 0.0,
            ..Environment::default()
        },
        post_fx: PostFxConfig {
            hdr_pipeline: false,
            ..PostFxConfig::default()
        },
        reflection_probe: Some(ReflectionProbeConfig::new(
            Vec3::new(0.0, 0.8, 0.0),
            probe_green,
        )),
        ..Frame::default()
    };
    sdr_frame.surface_shaders.insert(
        7,
        SurfaceShaderData::new(
            "fn eval_surface(in: SurfaceInput) -> SurfaceOutput { \
                var out = surface_output_from_input(in); \
                out.roughness = 0.08; \
                out.metallic = 1.0; \
                return out; \
            }",
        )
        .expect("surface shader"),
    );
    sdr_frame.instances.push(Instance::new(
        1,
        "shader_sphere",
        Primitive::Sphere {
            radius: 0.7,
            segments: 32,
            rings: 20,
        },
        Vec3::new(0.0, 0.8, 0.0),
        Material::matte(0.9, 0.9, 0.9, 0.9)
            .with_surface_shader(7, [[0.0; 4], [0.0; 4], [0.0; 4], [0.0; 4]]),
    ));

    let sdr_img = renderer.render(&sdr_frame).expect("SDR + SurfaceShader");
    let mut no_probe = sdr_frame.clone();
    no_probe.reflection_probe = None;
    let sdr_no_probe = renderer.render(&no_probe).expect("SDR without probe");
    let diff = sdr_img.diff(&sdr_no_probe).expect("diff");
    assert!(
        diff.diff_pixels > 200,
        "SDR SurfaceShader sphere should pick up green reflection probe (changed={})",
        diff.diff_pixels
    );

    let mv_cfg = MultiviewConfig {
        selection: InstanceSelection::IdRange(1..=1),
        isolate: false,
        width: 160,
        height: 120,
        cols: 2,
        pad: 2,
        max_ticks: 2,
        views: vec![
            ViewSpec {
                name: "front".into(),
                camera: ViewCamera::Absolute(sdr_frame.camera.clone()),
            },
            ViewSpec {
                name: "side".into(),
                camera: ViewCamera::Absolute(Camera {
                    eye: Vec3::new(3.0, 1.2, 0.0),
                    target: Vec3::new(0.0, 0.8, 0.0),
                    up: Vec3::Y,
                    fov_y_deg: 50.0,
                    near: 0.05,
                    far: 40.0,
                }),
            },
        ],
    };
    let mut mv = MultiviewCapture::new(mv_cfg).expect("multiview init");
    mv.capture_frame(&mut renderer, &sdr_frame)
        .expect("multiview capture");
    let out = mv.finish().expect("multiview finish");
    assert_eq!(out.metadata.len(), 2);
    assert_ne!(out.metadata[0].pixel_hash, out.metadata[1].pixel_hash);

    // 3. Invalid bake spec or invalid frame fails cleanly with E-RENDER without touching stats.
    let stats_before = renderer.last_render_stats().cloned();
    let bad_spec = ReflectionProbeBakeSpec::new(Vec3::ZERO).with_face_size(4);
    assert_eq!(
        renderer
            .bake_reflection_probe(&sdr_frame, &bad_spec)
            .unwrap_err()
            .code,
        "E-RENDER"
    );
    let mut bad_frame = sdr_frame.clone();
    bad_frame.camera.near = 0.0;
    let ok_spec = ReflectionProbeBakeSpec::new(Vec3::ZERO)
        .with_face_size(16)
        .with_probe_size(16)
        .with_mip_levels(3);
    assert_eq!(
        renderer
            .bake_reflection_probe(&bad_frame, &ok_spec)
            .unwrap_err()
            .code,
        "E-RENDER"
    );
    assert_eq!(renderer.last_render_stats(), stats_before.as_ref());
}

#[test]
fn reflection_probe_coexists_with_planar_pass_0r_and_shadows() {
    let mut renderer = new_test_renderer(256, 192);
    assert!(renderer.hdr_supported());

    // Scene with directional shadows, a point light, an emissive wall, a polished planar floor,
    // and a curved metallic sphere reflected IN the floor (testing Pass 0r reading @binding(8)).
    let mut frame = issue_146_room_frame([6.0, 0.38, 0.05], 0.065);
    frame.sun.intensity = 1.2;
    frame.sun.casts_shadow = true;
    frame.camera.eye = Vec3::new(0.0, 1.8, 4.2);
    frame.camera.target = Vec3::new(0.0, 0.3, 0.0);

    let bake_spec = ReflectionProbeBakeSpec::new(Vec3::new(0.0, 0.8, 0.0))
        .with_face_size(32)
        .with_probe_size(32)
        .with_mip_levels(4)
        .with_exclude_ids([2]);
    let baked = renderer
        .bake_reflection_probe(&frame, &bake_spec)
        .expect("bake lit shadowed scene");

    let mut probed = frame.clone();
    probed.reflection_probe = Some(ReflectionProbeConfig::new(Vec3::new(0.0, 0.8, 0.0), baked));
    let img_base = renderer.render(&frame).expect("render base");
    let img_probed = renderer.render(&probed).expect("render probed");

    // Verify bottom half (floor planar reflection region, y >= 115) ALSO changes because Pass 0r
    // reads the immutable baked probe cleanly for the sphere's mirrored reflection in the floor!
    let floor_diff = count_rect_changed(&img_base, &img_probed, 70, 186, 115, 190);
    assert!(
        floor_diff > 100,
        "Pass 0r planar reflection should reflect the probed curved sphere cleanly (floor_diff={floor_diff})"
    );
}

#[test]
fn bake_reflection_probe_gpu_six_face_orientation_and_csm_planar_highlight_stripping() {
    use crate::ir::{DirectionalShadowCascadeConfig, OccludedHighlightConfig};

    let mut renderer = new_test_renderer(160, 120);
    assert!(renderer.hdr_supported());

    // 1. End-to-end GPU 6-face orientation & handedness check: place 6 uniquely colored emissive
    //    beacons along ±X, ±Y, ±Z plus an off-center (+X, +Y, +Z) beacon to verify right_s/up_u
    //    are un-mirrored through real GPU Camera::view_matrix + copy_texture_to_buffer readback.
    let mut beacon_frame = Frame {
        environment: Environment {
            sky_top: [0.0, 0.0, 0.0],
            sky_horizon: [0.0, 0.0, 0.0],
            ground_color: [0.0, 0.0, 0.0],
            ambient_intensity: 0.0,
            fog_density: 0.0,
            ..Environment::default()
        },
        sun: DirectionalLight {
            intensity: 0.0,
            casts_shadow: false,
            ..DirectionalLight::default()
        },
        ..Frame::default()
    };
    let beacons: [(u64, Vec3, [f32; 3]); 6] = [
        (1, Vec3::new(3.0, 0.0, 0.0), [8.0, 0.0, 0.0]), // +X: pure red
        (2, Vec3::new(-3.0, 0.0, 0.0), [0.0, 8.0, 0.0]), // -X: pure green
        (3, Vec3::new(0.0, 3.0, 0.0), [0.0, 0.0, 8.0]), // +Y: pure blue
        (4, Vec3::new(0.0, -3.0, 0.0), [8.0, 8.0, 0.0]), // -Y: yellow
        (5, Vec3::new(0.0, 0.0, 3.0), [0.0, 8.0, 8.0]), // +Z: cyan
        (6, Vec3::new(0.0, 0.0, -3.0), [8.0, 0.0, 8.0]), // -Z: magenta
    ];
    for (id, pos, em) in beacons {
        let mut mat = Material::matte(0.0, 0.0, 0.0, 1.0);
        mat.emissive = em;
        beacon_frame.instances.push(Instance::new(
            id,
            format!("beacon_{id}"),
            Primitive::Cube {
                half_extents: Vec3::splat(0.65),
            },
            pos,
            mat,
        ));
    }
    // Off-center beacon on +X face at (+3.0, +1.1, +1.3): positive right_s (+Z) and up_u (+Y).
    let mut off_mat = Material::matte(0.0, 0.0, 0.0, 1.0);
    off_mat.emissive = [5.0, 5.0, 5.0];
    beacon_frame.instances.push(Instance::new(
        7,
        "off_center_beacon",
        Primitive::Cube {
            half_extents: Vec3::splat(0.45),
        },
        Vec3::new(3.0, 1.1, 1.3),
        off_mat,
    ));

    let spec = ReflectionProbeBakeSpec::new(Vec3::ZERO)
        .with_clip(0.05, 20.0)
        .with_face_size(64)
        .with_probe_size(64)
        .with_mip_levels(1);
    let baked = renderer
        .bake_reflection_probe(&beacon_frame, &spec)
        .expect("bake 6-face beacons");

    for (id, pos, expected) in beacons {
        let s = baked.sample_linear(pos.normalize(), 0.04);
        for c in 0..3 {
            if expected[c] > 0.0 {
                assert!(
                    s[c] > 5.0,
                    "GPU cube face beacon {id} ({pos:?}) missing channel {c}: got {s:?}"
                );
            } else {
                assert!(
                    s[c] < 0.25,
                    "GPU cube face beacon {id} ({pos:?}) leaked channel {c}: got {s:?}"
                );
            }
        }
    }
    let off_hit = baked.sample_linear(Vec3::new(3.0, 1.1, 1.3).normalize(), 0.04);
    let off_mirror_z = baked.sample_linear(Vec3::new(3.0, 1.1, -1.3).normalize(), 0.04);
    let off_mirror_y = baked.sample_linear(Vec3::new(3.0, -1.1, 1.3).normalize(), 0.04);
    assert!(
        off_hit[0] > 3.0 && off_hit[1] > 3.0 && off_hit[2] > 3.0,
        "GPU off-center +X/+Y/+Z beacon missed: {off_hit:?}"
    );
    assert!(
        off_mirror_z[0] < 0.25 && off_mirror_y[0] < 0.25,
        "GPU cube face axis mirrored! z_mirror={off_mirror_z:?}, y_mirror={off_mirror_y:?}"
    );

    // 2. Interleaving bake_reflection_probe with 2-split CSM (`[2*s, s] -> [s, s] -> [2*s, s]`)
    //    and verifying bake strips `planar_reflection` and `occluded_highlight`.
    let mut csm_frame = issue_146_room_frame([6.0, 0.38, 0.05], 0.065);
    csm_frame.sun.intensity = 1.5;
    csm_frame.sun.casts_shadow = true;
    csm_frame.sun.shadow_cascade = Some(DirectionalShadowCascadeConfig::new(2.5));
    csm_frame.occluded_highlight = Some(OccludedHighlightConfig {
        ids: vec![3],
        color: [0.0, 1.0, 0.0],
        opacity: 0.9,
        depth_threshold: 0.01,
    });
    let csm_before = renderer.render(&csm_frame).expect("CSM render before bake");
    assert_eq!(renderer.last_shadow_diagnostics()[0].active_cascades, 2);

    let mut clean_for_bake = csm_frame.clone();
    clean_for_bake.planar_reflection = None;
    clean_for_bake.occluded_highlight = None;
    clean_for_bake.sun.shadow_cascade = None;

    let room_spec = ReflectionProbeBakeSpec::new(Vec3::new(0.0, 0.8, 0.0))
        .with_face_size(32)
        .with_probe_size(32)
        .with_mip_levels(4)
        .with_exclude_ids([2]);
    let baked_from_csm = renderer
        .bake_reflection_probe(&csm_frame, &room_spec)
        .expect("bake from CSM + planar + highlight frame");
    let baked_from_clean = renderer
        .bake_reflection_probe(&clean_for_bake, &room_spec)
        .expect("bake from stripped frame");
    assert_eq!(
        baked_from_csm.content_hash(),
        baked_from_clean.content_hash(),
        "bake_reflection_probe must strip planar_reflection, occluded_highlight, and shadow_cascade"
    );

    let csm_after = renderer.render(&csm_frame).expect("CSM render after bake");
    assert_eq!(renderer.last_shadow_diagnostics()[0].active_cascades, 2);
    assert_eq!(
        csm_before.rgba(),
        csm_after.rgba(),
        "2-split CSM render must remain bit-identical after intervening reflection probe bake"
    );
}
