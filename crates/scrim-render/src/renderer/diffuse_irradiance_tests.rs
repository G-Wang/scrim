use super::*;
use crate::ir::{
    Camera, DiffuseIrradianceL1, DirectionalLight, Environment, Frame, Instance, Material,
    PlanarReflectionConfig, PostFxConfig, Primitive, TextureData, TonemapMode,
};
use crate::surface_shader::SurfaceShaderData;
use scrim_math::glam::Vec3;

fn astro_control_frame(eye: Vec3, metallic: f32, irradiance: Option<DiffuseIrradianceL1>) -> Frame {
    let mut mat = Material::matte(0.56, 0.56, 0.56, 0.8);
    mat.metallic = metallic;
    let mut inst = Instance::new(1, "cube", Primitive::cube(0.4, 0.4, 0.4), Vec3::ZERO, mat)
        .with_cast_shadow(false);
    if let Some(irr) = irradiance {
        inst = inst.with_diffuse_irradiance(irr);
    }
    Frame {
        camera: Camera {
            eye,
            target: Vec3::ZERO,
            up: Vec3::Y,
            fov_y_deg: 45.0,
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
            direction: Vec3::Y,
            color: [0.0, 0.0, 0.0],
            intensity: 0.0,
            casts_shadow: false,
            shadow_bounds: None,
            shadow_bias: None,
            shadow_cascade: None,
            light_filter: None,
        },
        post_fx: PostFxConfig {
            hdr_pipeline: true,
            tonemap: TonemapMode::AgX,
            ..PostFxConfig::default()
        },
        instances: vec![inst],
        ..Frame::default()
    }
}

fn astro_hearth_window_field() -> DiffuseIrradianceL1 {
    DiffuseIrradianceL1::new(
        [0.0, 0.0, 0.19, 0.21],
        [0.0, 0.0, 0.0, 0.065],
        [0.0, 0.0, -0.19, 0.21],
    )
}

fn test_renderer(width: u32, height: u32) -> Renderer {
    Renderer::new(RenderConfig {
        width,
        height,
        shadow_size: 256,
        ..RenderConfig::default()
    })
    .expect("renderer")
}

#[test]
fn diffuse_irradiance_ir_hash_validation_and_serde_roundtrip() {
    let base = astro_control_frame(Vec3::new(0.0, 0.0, 3.0), 0.0, None);
    let json_default = serde_json::to_string(&base).expect("serialize default");
    assert!(
        !json_default.contains("diffuse_irradiance"),
        "None diffuse_irradiance must be omitted from JSON: {json_default}"
    );
    let inspect_default = base.to_inspect_json(64, 64).expect("inspect default");
    assert!(
        inspect_default["instances"][0]
            .get("diffuse_irradiance")
            .is_none()
    );
    let h_default = base.ir_hash().expect("default hash");

    // Negative directional and negative constant coefficients are valid.
    let field = DiffuseIrradianceL1::new(
        [-0.25, 0.1, 0.19, 0.21],
        [0.0, -0.3, 0.0, -0.05],
        [0.15, 0.0, -0.19, 0.21],
    );
    let with_l1 = astro_control_frame(Vec3::new(0.0, 0.0, 3.0), 0.0, Some(field));
    let h_l1 = with_l1.ir_hash().expect("l1 hash");
    assert_ne!(
        h_default, h_l1,
        "enabling diffuse_irradiance must change ir_hash"
    );

    // -0.0 canonicalizes identically to +0.0 in ir_hash.
    let neg_zero = astro_control_frame(
        Vec3::new(0.0, 0.0, 3.0),
        0.0,
        Some(DiffuseIrradianceL1::new(
            [-0.0, 0.0, 0.19, 0.21],
            [0.0, -0.0, 0.0, 0.065],
            [0.0, 0.0, -0.19, 0.21],
        )),
    );
    let pos_zero = astro_control_frame(
        Vec3::new(0.0, 0.0, 3.0),
        0.0,
        Some(astro_hearth_window_field()),
    );
    assert_eq!(
        neg_zero.ir_hash().expect("neg zero hash"),
        pos_zero.ir_hash().expect("pos zero hash")
    );

    // JSON round-trip and inspect JSON output.
    let rt_json = serde_json::to_string(&with_l1).expect("serialize l1");
    let decoded: Frame = serde_json::from_str(&rt_json).expect("deserialize l1");
    assert_eq!(decoded, with_l1);
    assert_eq!(decoded.ir_hash().expect("decoded hash"), h_l1);
    let inspect_l1 = with_l1.to_inspect_json(64, 64).expect("inspect l1");
    assert!(
        inspect_l1["instances"][0]
            .get("diffuse_irradiance")
            .is_some()
    );

    // Non-finite coefficients must fail validation with E-RENDER.
    for bad in [
        DiffuseIrradianceL1::new([f32::NAN, 0.0, 0.0, 0.0], [0.0; 4], [0.0; 4]),
        DiffuseIrradianceL1::new([0.0; 4], [0.0, f32::INFINITY, 0.0, 0.0], [0.0; 4]),
        DiffuseIrradianceL1::new([0.0; 4], [0.0; 4], [0.0, 0.0, 0.0, f32::NEG_INFINITY]),
    ] {
        let f = astro_control_frame(Vec3::new(0.0, 0.0, 3.0), 0.0, Some(bad));
        assert!(
            f.validate().is_err(),
            "non-finite diffuse_irradiance must be rejected: {bad:?}"
        );
    }
}

#[test]
fn astro_control_case_front_back_metal_and_rotation() {
    let mut renderer = test_renderer(161, 97);
    let field = astro_hearth_window_field();

    // 1. Dark control (no light).
    let dark = astro_control_frame(Vec3::new(0.0, 0.0, 3.0), 0.0, None);
    assert_eq!(
        renderer
            .frame_rendering_telemetry(&dark)
            .diffuse_irradiance_instances,
        0
    );
    let dark_img = renderer.render(&dark).expect("render dark");
    assert_eq!(dark_img.pixel(80, 48).unwrap(), [0, 0, 0, 255]);

    // 2. Front (+Z) shows warm hearth bounce (~146, 62, 33 with kd_env ~0.96).
    let front = astro_control_frame(Vec3::new(0.0, 0.0, 3.0), 0.0, Some(field));
    assert_eq!(
        renderer
            .frame_rendering_telemetry(&front)
            .diffuse_irradiance_instances,
        1
    );
    let front_img = renderer.render(&front).expect("render front");
    let fp = front_img.pixel(80, 48).unwrap();
    assert!(
        (130..=155).contains(&fp[0]) && (50..=72).contains(&fp[1]) && (20..=45).contains(&fp[2]),
        "front (+Z) expected warm hearth RGB near (146, 62, 33), got {fp:?}"
    );

    // 3. Back (-Z) shows cool window bounce (~40, 65, 143 with kd_env ~0.96).
    let back = astro_control_frame(Vec3::new(0.0, 0.0, -3.0), 0.0, Some(field));
    let back_img = renderer.render(&back).expect("render back");
    let bp = back_img.pixel(80, 48).unwrap();
    assert!(
        (28..=52).contains(&bp[0]) && (52..=76).contains(&bp[1]) && (128..=155).contains(&bp[2]),
        "back (-Z) expected cool window RGB near (40, 65, 143), got {bp:?}"
    );

    // 4. Pure metal (metallic = 1.0) receives exact (0, 0, 0).
    let metal = astro_control_frame(Vec3::new(0.0, 0.0, 3.0), 1.0, Some(field));
    let metal_img = renderer.render(&metal).expect("render metal");
    assert_eq!(
        metal_img.pixel(80, 48).unwrap(),
        [0, 0, 0, 255],
        "pure metal must receive zero L1 diffuse irradiance"
    );

    // 5. Rotating the cube 180 deg around +Y keeps world-space field fixed (front camera still sees +Z face -> warm).
    let mut rotated = front.clone();
    rotated.instances[0] =
        rotated.instances[0]
            .clone()
            .with_rotation(scrim_math::spatial::quat_from_rotation_y(
                std::f32::consts::PI,
            ));
    let rot_img = renderer.render(&rotated).expect("render rotated 180");
    let rp = rot_img.pixel(80, 48).unwrap();
    assert!(
        rp[0].abs_diff(fp[0]) <= 2 && rp[1].abs_diff(fp[1]) <= 2 && rp[2].abs_diff(fp[2]) <= 2,
        "world-space L1 field should stay fixed under symmetric 180 deg cube rotation: fp={fp:?} rp={rp:?}"
    );

    // 6. Rotating the field 180 deg (negating nz) swaps front to cool blue.
    let flipped_field = DiffuseIrradianceL1::new(
        [0.0, 0.0, -0.19, 0.21],
        [0.0, 0.0, 0.0, 0.065],
        [0.0, 0.0, 0.19, 0.21],
    );
    let flipped = astro_control_frame(Vec3::new(0.0, 0.0, 3.0), 0.0, Some(flipped_field));
    let flipped_img = renderer.render(&flipped).expect("render flipped");
    let flp = flipped_img.pixel(80, 48).unwrap();
    assert!(
        flp[0].abs_diff(bp[0]) <= 2 && flp[1].abs_diff(bp[1]) <= 2 && flp[2].abs_diff(bp[2]) <= 2,
        "swapping directional nz sign must match back face response: bp={bp:?} flp={flp:?}"
    );
}

#[test]
fn differently_lit_instances_coalesce_into_single_draw_and_preserve_surface_params() {
    let mut renderer = test_renderer(128, 64);

    // SurfaceShader uses ALL FOUR surface_params rows to tint albedo slightly, proving
    // L1 diffuse irradiance consumes zero surface_params rows.
    let shader = SurfaceShaderData::new(
        r#"
        fn eval_surface(in: SurfaceInput) -> SurfaceOutput {
            var o = surface_output_from_input(in);
            let gain = in.params[0].x + in.params[1].x + in.params[2].x + in.params[3].x;
            o.albedo = vec3<f32>(gain, gain, gain);
            return o;
        }
        "#,
    )
    .expect("valid surface shader");
    let shared_mat = Material::matte(0.5, 0.5, 0.5, 0.85).with_surface_shader(
        1,
        [
            [0.2, 0.0, 0.0, 0.0],
            [0.2, 0.0, 0.0, 0.0],
            [0.2, 0.0, 0.0, 0.0],
            [0.2, 0.0, 0.0, 0.0],
        ],
    );
    let warm = DiffuseIrradianceL1::new([0.0, 0.0, 0.0, 0.8], [0.0; 4], [0.0; 4]);
    let cool = DiffuseIrradianceL1::new([0.0; 4], [0.0; 4], [0.0, 0.0, 0.0, 0.8]);

    let mut frame = astro_control_frame(Vec3::new(0.0, 0.0, 3.6), 0.0, None);
    frame.surface_shaders.insert(1, shader);
    frame.instances = vec![
        Instance::new(
            1,
            "left_barrel",
            Primitive::cube(0.55, 0.55, 0.55),
            Vec3::new(-0.9, 0.0, 0.0),
            shared_mat,
        )
        .with_cast_shadow(false)
        .with_diffuse_irradiance(warm),
        Instance::new(
            2,
            "right_barrel",
            Primitive::cube(0.55, 0.55, 0.55),
            Vec3::new(0.9, 0.0, 0.0),
            shared_mat,
        )
        .with_cast_shadow(false)
        .with_diffuse_irradiance(cool),
    ];

    let img = renderer.render(&frame).expect("render instanced pair");
    assert_eq!(
        renderer.last_render_stats().unwrap().main_draws,
        1,
        "two differently lit instances sharing mesh + material must coalesce into 1 instanced draw"
    );
    assert_eq!(
        renderer
            .frame_rendering_telemetry(&frame)
            .diffuse_irradiance_instances,
        2
    );

    let left_px = img.pixel(36, 32).unwrap();
    let right_px = img.pixel(92, 32).unwrap();
    assert!(
        left_px[0] > 140 && left_px[0] > left_px[2].saturating_add(120),
        "left instance must show warm red L1 bounce with all 4 surface_params rows intact: {left_px:?}"
    );
    assert!(
        right_px[2] > 140 && right_px[2] > right_px[0].saturating_add(120),
        "right instance must show cool blue L1 bounce with all 4 surface_params rows intact: {right_px:?}"
    );
}

#[test]
fn diffuse_irradiance_evaluates_perturbed_normal_and_appears_in_planar_reflection() {
    let mut renderer = test_renderer(96, 96);

    // 1. Perturbed normal test: cube +Z face has geometric normal (0, 0, +1).
    // L1 field lights ONLY +X (red) and -X (blue), zero along Z.
    // A tangent-space normal map tilted strongly toward +X ([240, 128, 160, 255]) must light red!
    let x_field = DiffuseIrradianceL1::new([1.2, 0.0, 0.0, 0.0], [0.0; 4], [-1.2, 0.0, 0.0, 0.0]);
    let mut normal_frame = astro_control_frame(Vec3::new(0.0, 0.0, 2.5), 0.0, Some(x_field));
    let mut px = Vec::with_capacity(4 * 4 * 4);
    for _ in 0..16 {
        px.extend_from_slice(&[240, 128, 160, 255]);
    }
    normal_frame.textures.insert(
        1,
        TextureData::from_rgba_linear(4, 4, px).expect("linear normal map"),
    );
    let flat_img = renderer.render(&normal_frame).expect("render unperturbed");
    let flat_px = flat_img.pixel(48, 48).unwrap();
    assert!(
        flat_px[0] <= 2 && flat_px[2] <= 2,
        "unperturbed +Z normal should evaluate zero on pure +/-X field: {flat_px:?}"
    );

    normal_frame.instances[0].material = normal_frame.instances[0]
        .material
        .with_normal_texture(1, 1.0);
    let bumped_img = renderer.render(&normal_frame).expect("render perturbed");
    let bumped_px = bumped_img.pixel(48, 48).unwrap();
    assert!(
        bumped_px[0] > 140 && bumped_px[0] > bumped_px[2].saturating_add(120),
        "normal-mapped surface tilted +X must pick up red L1 bounce: {bumped_px:?}"
    );

    // 2. Planar reflection parity: moving object above y=0 with warm L1 bounce must show warm
    // illumination inside the glossy floor reflection pass (Pass 0r).
    let mut rf = astro_control_frame(Vec3::new(0.0, 1.0, 3.2), 0.0, None);
    rf.camera.target = Vec3::new(0.0, 0.2, 0.0);
    rf.planar_reflection = Some(PlanarReflectionConfig {
        plane_y: 0.0,
        resolution_scale: 0.5,
        clip_bias: 0.002,
        distortion_scale: 0.0,
        filter_mips: 0,
    });
    rf.instances = vec![
        Instance::new(
            1,
            "barrel",
            Primitive::cube(0.7, 0.7, 0.7),
            Vec3::new(0.0, 0.85, -0.4),
            Material::matte(0.9, 0.9, 0.9, 0.85),
        )
        .with_cast_shadow(false)
        .with_diffuse_irradiance(DiffuseIrradianceL1::new(
            [0.0, 0.0, 0.4, 0.8],
            [0.0, 0.0, 0.0, 0.1],
            [0.0, 0.0, 0.0, 0.05],
        )),
        Instance::new(
            2,
            "floor",
            Primitive::plane(4.0, 4.0),
            Vec3::ZERO,
            Material::matte(0.05, 0.05, 0.05, 0.06).with_reflection_strength(0.95),
        )
        .with_cast_shadow(false),
    ];
    let rf_img = renderer.render(&rf).expect("render planar reflection + L1");
    let refl_px = rf_img.pixel(48, 76).unwrap();
    assert!(
        refl_px[0] > 60 && refl_px[0] > refl_px[2].saturating_add(30),
        "planar reflection floor must reflect warm L1-lit moving object: {refl_px:?}"
    );
}
