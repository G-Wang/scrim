use super::{BackendPref, MAX_SURFACE_SHADER_CACHE_PIPELINES, RenderConfig, Renderer};
use crate::ir::{
    AreaLight, BloomConfig, Camera, DirectionalLight, Environment, Frame, Instance, Material,
    PlanarReflectionConfig, PostFxConfig, Primitive, SkinInfluenceData, SkinPaletteData,
    TextureData,
};
use crate::mesh::{SkinInfluence, build_cube};
use crate::surface_shader::{MAX_SURFACE_SHADER_BYTES, MAX_SURFACE_SHADERS, SurfaceShaderData};
use scrim_core::glam::{Mat4, Vec3};
use scrim_math::spatial;

fn headless_renderer(width: u32, height: u32) -> Renderer {
    Renderer::new(RenderConfig {
        width,
        height,
        shadow_size: 256,
        backend: if cfg!(target_os = "macos") {
            BackendPref::Auto
        } else {
            BackendPref::Software
        },
    })
    .expect("headless renderer should initialize")
}

fn flat_scene_frame() -> Frame {
    Frame {
        camera: Camera {
            eye: Vec3::new(0.0, 0.0, 3.0),
            target: Vec3::ZERO,
            up: Vec3::Y,
            fov_y_deg: 45.0,
            near: 0.1,
            far: 50.0,
        },
        environment: Environment {
            sky_top: [0.05, 0.08, 0.14],
            sky_horizon: [0.05, 0.08, 0.14],
            ground_color: [0.04, 0.04, 0.04],
            ambient_intensity: 0.4,
            fog_color: [0.0, 0.0, 0.0],
            fog_density: 0.0,
            transparent_background: false,
        },
        sun: DirectionalLight {
            direction: Vec3::new(-0.2, -0.6, -1.0).normalize(),
            color: [1.0, 1.0, 1.0],
            intensity: 2.5,
            casts_shadow: true,
            shadow_bounds: None,
            shadow_bias: None,
            shadow_cascade: None,
            light_filter: None,
        },
        ..Frame::default()
    }
}

fn px_rgba(img: &crate::RenderedImage, x: u32, y: u32) -> [u8; 4] {
    let idx = ((y * img.width() + x) * 4) as usize;
    let b = img.rgba();
    [b[idx], b[idx + 1], b[idx + 2], b[idx + 3]]
}

#[test]
fn surface_shader_ir_hash_invariance_sensitivity_and_serde_bounds() {
    let mut baseline = flat_scene_frame();
    baseline.instances.push(Instance::new(
        1,
        "box",
        Primitive::cube(0.5, 0.5, 0.5),
        Vec3::ZERO,
        Material::matte(0.5, 0.5, 0.5, 0.5),
    ));
    let base_hash = baseline.ir_hash().unwrap();

    // JSON round-trip omits default empty surface_shaders and zero surface_params.
    let json = serde_json::to_string(&baseline).unwrap();
    assert!(!json.contains("surface_shaders"));
    assert!(!json.contains("surface_shader"));
    assert!(!json.contains("surface_params"));

    let mut with_shader = baseline.clone();
    with_shader.surface_shaders.insert(
        1,
        SurfaceShaderData::new(
            "fn eval_surface(in: SurfaceInput) -> SurfaceOutput { return surface_output_from_input(in); }",
        )
        .unwrap(),
    );
    let reg_only_hash = with_shader.ir_hash().unwrap();
    assert_ne!(reg_only_hash, base_hash);

    with_shader.instances[0].material =
        Material::matte(0.5, 0.5, 0.5, 0.5).with_surface_shader(1, [[1.0, 2.0, -0.0, 0.0]; 4]);
    let bound_hash = with_shader.ir_hash().unwrap();
    assert_ne!(bound_hash, reg_only_hash);

    // -0.0 == +0.0 canonicalization across all 16 surface_params lanes.
    let mut canon_frame = with_shader.clone();
    canon_frame.instances[0].material.surface_params = [[1.0, 2.0, 0.0, 0.0]; 4];
    assert_eq!(bound_hash, canon_frame.ir_hash().unwrap());

    // Changing any lane of surface_params changes ir_hash.
    canon_frame.instances[0].material.surface_params[3][3] = 0.25;
    assert_ne!(bound_hash, canon_frame.ir_hash().unwrap());

    // Missing reference rejected by Frame::validate.
    let mut missing = baseline.clone();
    missing.instances[0].material.surface_shader = Some(999);
    assert!(missing.validate().is_err());

    // Non-finite surface_params rejected by Material::validate.
    let mut bad_param = with_shader.clone();
    bad_param.instances[0].material.surface_params[2][1] = f32::NAN;
    assert!(bad_param.validate().is_err());

    // Bounded serde rejects > MAX_SURFACE_SHADERS entries early.
    let mut entries = Vec::new();
    for i in 0..=MAX_SURFACE_SHADERS {
        entries.push(format!(
            "\"{i}\":{{\"source\":\"fn eval_surface(in: SurfaceInput) -> SurfaceOutput {{ return surface_output_from_input(in); }}\"}}"
        ));
    }
    let over_cap_json = format!(
        "{{\"tick\":0,\"elapsed_s\":0.0,\"camera\":{},\"environment\":{},\"sun\":{},\"point_lights\":[],\"custom_meshes\":{{}},\"instances\":[],\"surface_shaders\":{{{}}}}}",
        serde_json::to_string(&baseline.camera).unwrap(),
        serde_json::to_string(&baseline.environment).unwrap(),
        serde_json::to_string(&baseline.sun).unwrap(),
        entries.join(",")
    );
    let err = serde_json::from_str::<Frame>(&over_cap_json).unwrap_err();
    assert!(err.to_string().contains("MAX_SURFACE_SHADERS"), "{err}");

    // Bounded serde rejects oversized WGSL string early.
    let huge_src = format!(
        "{{\"source\":\"fn eval_surface(in: SurfaceInput) -> SurfaceOutput {{ /* {} */ return surface_output_from_input(in); }}\"}}",
        "x".repeat(MAX_SURFACE_SHADER_BYTES)
    );
    let err = serde_json::from_str::<SurfaceShaderData>(&huge_src).unwrap_err();
    assert!(
        err.to_string().contains("MAX_SURFACE_SHADER_BYTES"),
        "{err}"
    );
}

#[test]
fn surface_shader_procedural_stripes_fwidth_instanced_coalescing_and_baseline_invariance() {
    let mut renderer = headless_renderer(160, 120);

    // 1. Baseline frame with zero surface shaders: zero compiles, telemetry.surface_shaders == 0.
    let mut baseline = flat_scene_frame();
    baseline.instances.push(Instance::new(
        1,
        "cube",
        Primitive::cube(0.7, 0.7, 0.7),
        Vec3::ZERO,
        Material::matte(0.5, 0.5, 0.5, 0.5),
    ));
    let img_before = renderer.render(&baseline).unwrap();
    assert_eq!(renderer.surface_shader_cache_stats(), (0, 0, 0, 0));
    assert_eq!(
        renderer
            .frame_rendering_telemetry(&baseline)
            .surface_shaders,
        0
    );

    // 2. Two adjacent cubes sharing the SAME procedural SurfaceShader (using `fwidth`!)
    //    with DIFFERENT `surface_params` colors must coalesce into ONE single opaque draw call
    //    while rendering visibly different left (red) vs right (blue) stripes.
    let mut frame = flat_scene_frame();
    frame.surface_shaders.insert(
        10,
        SurfaceShaderData::new(
            r#"
const PI: f32 = 3.14159265;
fn eval_surface(in: SurfaceInput) -> SurfaceOutput {
    var out = surface_output_from_input(in);
    let phase = in.uv.x * in.params[0].x;
    let w = max(fwidth(phase), 1e-4);
    let s = smoothstep(0.5 - w, 0.5 + w, fract(phase));
    let tint_a = in.params[1].xyz;
    let tint_b = in.params[2].xyz;
    out.albedo = mix(tint_a, tint_b, s);
    out.roughness = 0.6;
    return out;
}
"#,
        )
        .unwrap(),
    );
    let left_mat = Material::matte(1.0, 1.0, 1.0, 0.5).with_surface_shader(
        10,
        [
            [4.0, 0.0, 0.0, 0.0],
            [0.95, 0.05, 0.05, 0.0],
            [0.35, 0.02, 0.02, 0.0],
            [0.0; 4],
        ],
    );
    let right_mat = Material::matte(1.0, 1.0, 1.0, 0.5).with_surface_shader(
        10,
        [
            [4.0, 0.0, 0.0, 0.0],
            [0.05, 0.15, 0.95, 0.0],
            [0.02, 0.05, 0.35, 0.0],
            [0.0; 4],
        ],
    );
    frame.instances.push(Instance::new(
        10,
        "left",
        Primitive::cube(0.55, 0.55, 0.55),
        Vec3::new(-0.75, 0.0, 0.0),
        left_mat,
    ));
    frame.instances.push(Instance::new(
        11,
        "right",
        Primitive::cube(0.55, 0.55, 0.55),
        Vec3::new(0.75, 0.0, 0.0),
        right_mat,
    ));

    assert_eq!(
        renderer.frame_rendering_telemetry(&frame).surface_shaders,
        1
    );
    let img = renderer.render(&frame).unwrap();
    let stats = renderer.last_render_stats().unwrap();
    assert_eq!(
        stats.opaque_draws, 1,
        "same SurfaceShader with differing surface_params must coalesce into 1 instanced draw"
    );
    assert_eq!(renderer.surface_shader_cache_stats(), (1, 1, 1, 1));

    // Verify left cube is strongly red-dominant and right cube is strongly blue-dominant,
    // and stripes vary spatially across the left cube's face.
    let left_px = px_rgba(&img, 48, 60);
    let right_px = px_rgba(&img, 112, 60);
    assert!(
        left_px[0] > left_px[2] + 60,
        "expected red-dominant left cube, got {left_px:?}"
    );
    assert!(
        right_px[2] > right_px[0] + 60,
        "expected blue-dominant right cube, got {right_px:?}"
    );
    let mut left_reds = Vec::new();
    for x in 36..62 {
        left_reds.push(px_rgba(&img, x, 60)[0]);
    }
    let min_r = *left_reds.iter().min().unwrap();
    let max_r = *left_reds.iter().max().unwrap();
    assert!(
        max_r.saturating_sub(min_r) >= 40,
        "expected visible procedural stripe contrast across left face, min={min_r} max={max_r}"
    );

    // 3. Re-rendering baseline after custom shader produces bit-exact identical pixels and zero extra compiles.
    let img_after = renderer.render(&baseline).unwrap();
    assert_eq!(img_before.rgba(), img_after.rgba());
    assert_eq!(renderer.surface_shader_cache_stats(), (1, 1, 1, 1));
}

#[test]
fn surface_shader_elapsed_time_seek_determinism_and_normal_perturbation() {
    let mut renderer = headless_renderer(128, 128);
    let mut frame = flat_scene_frame();
    frame.sun.direction = Vec3::new(-0.85, -0.25, -0.45).normalize();
    frame.surface_shaders.insert(
        20,
        SurfaceShaderData::new(
            r#"
fn eval_surface(in: SurfaceInput) -> SurfaceOutput {
    var out = surface_output_from_input(in);
    let pulse = 0.5 + 0.5 * sin(in.elapsed_s * 3.14159265);
    let ndotv = clamp(dot(in.world_normal, in.view_dir), 0.0, 1.0);
    out.albedo = vec3<f32>(0.15 + 0.75 * pulse * ndotv, 0.25, 0.85 - 0.7 * pulse);
    out.normal_offset = vec3<f32>(in.params[0].x, in.params[0].y, in.params[0].z);
    return out;
}
"#,
        )
        .unwrap(),
    );
    frame.instances.push(Instance::new(
        1,
        "panel",
        Primitive::cube(0.8, 0.8, 0.2),
        Vec3::ZERO,
        Material::matte(0.5, 0.5, 0.5, 0.6).with_surface_shader(20, [[0.0; 4]; 4]),
    ));

    frame.elapsed_s = 0.0;
    let img_t0_a = renderer.render(&frame).unwrap();
    frame.elapsed_s = 0.5;
    let img_t05_a = renderer.render(&frame).unwrap();
    frame.elapsed_s = 0.0;
    let img_t0_b = renderer.render(&frame).unwrap();
    frame.elapsed_s = 0.5;
    let img_t05_b = renderer.render(&frame).unwrap();

    assert_eq!(
        img_t0_a.rgba(),
        img_t0_b.rgba(),
        "seeking back to t=0 must be bit-exact"
    );
    assert_eq!(
        img_t05_a.rgba(),
        img_t05_b.rgba(),
        "seeking to t=0.5 must be bit-exact"
    );
    assert_ne!(
        px_rgba(&img_t0_a, 64, 64),
        px_rgba(&img_t05_a, 64, 64),
        "elapsed_s must drive visible shader output"
    );

    // Normal perturbation toward sun (+X) must brighten center pixel relative to tilting away (-X).
    frame.elapsed_s = 0.0;
    frame.instances[0].material.surface_params[0] = [1.5, 0.0, 0.0, 0.0];
    let img_toward = renderer.render(&frame).unwrap();
    frame.instances[0].material.surface_params[0] = [-1.5, 0.0, 0.0, 0.0];
    let img_away = renderer.render(&frame).unwrap();

    let c_toward = px_rgba(&img_toward, 64, 64);
    let c_away = px_rgba(&img_away, 64, 64);
    let lum_toward = u32::from(c_toward[0]) + u32::from(c_toward[1]) + u32::from(c_toward[2]);
    let lum_away = u32::from(c_away[0]) + u32::from(c_away[1]) + u32::from(c_away[2]);
    assert!(
        lum_toward > lum_away + 40,
        "normal_offset toward sun should be significantly brighter: toward={c_toward:?} away={c_away:?}"
    );
}

#[test]
fn surface_shader_sanitizes_nan_inf_and_respects_cutout_translucent_and_opaque_alpha() {
    let mut renderer = headless_renderer(128, 128);

    // 1. +qNaN/+Inf and -qNaN/-Inf + out-of-range outputs + exact zero-length normal fallback
    //    must match an exact finite fallback control across every sanitized channel.
    let mut base_mat = Material::matte(0.6, 0.4, 0.2, 0.5);
    base_mat.metallic = 0.35;
    base_mat.emissive = [0.25, 0.1, 0.05];

    let mut poison = flat_scene_frame();
    poison.surface_shaders.insert(
        30,
        SurfaceShaderData::new(
            r#"
fn eval_surface(in: SurfaceInput) -> SurfaceOutput {
    let sel = in.params[0].x;
    // Construct runtime quiet NaN / ±Inf via bitcast<f32> instead of `zero / zero` / `1.0 / zero`
    // so Metal fast-math cannot fold `zero / zero` to `1.0` (#303) and Naga cannot const-eval it.
    let nan_v = bitcast<f32>(select(0x7fc00000u, 0xffc00001u, sel < 0.0));
    let inf_v = bitcast<f32>(select(0x7f800000u, 0xff800000u, sel < 0.0));
    return SurfaceOutput(
        vec3<f32>(nan_v, inf_v, -5.0),
        nan_v,
        inf_v,
        vec3<f32>(nan_v, inf_v, -10.0),
        vec3<f32>(nan_v, inf_v, -1.0),
        nan_v,
    );
}
"#,
        )
        .unwrap(),
    );
    poison.instances.push(Instance::new(
        1,
        "cube",
        Primitive::cube(0.8, 0.8, 0.8),
        Vec3::ZERO,
        base_mat.with_surface_shader(30, [[0.0; 4]; 4]),
    ));

    let mut control = flat_scene_frame();
    control.surface_shaders.insert(
        39,
        SurfaceShaderData::new(
            r#"
fn eval_surface(in: SurfaceInput) -> SurfaceOutput {
    return SurfaceOutput(
        vec3<f32>(0.6, 0.4, 0.0),
        0.5,
        0.35,
        vec3<f32>(0.25, 0.1, 0.0),
        vec3<f32>(0.0, 0.0, 0.0),
        1.0,
    );
}
"#,
        )
        .unwrap(),
    );
    control.instances.push(Instance::new(
        1,
        "cube",
        Primitive::cube(0.8, 0.8, 0.8),
        Vec3::ZERO,
        base_mat.with_surface_shader(39, [[0.0; 4]; 4]),
    ));
    let control_img = renderer.render(&control).unwrap();
    let control_center = px_rgba(&control_img, 64, 64);
    assert!(
        control_center[0] > 40
            && control_center[1] > 40
            && control_center[2] < 80
            && control_center[3] == 255,
        "finite control center should be lit warm opaque with clamped blue channel, got {control_center:?}"
    );

    for (label, sel) in [("+qNaN/+Inf", 0.0_f32), ("-qNaN/-Inf", -1.0_f32)] {
        poison.instances[0].material.surface_params[0][0] = sel;
        let poison_img = renderer.render(&poison).unwrap();
        for y in 56..72 {
            for x in 56..72 {
                let p = px_rgba(&poison_img, x, y);
                let c = px_rgba(&control_img, x, y);
                assert_eq!(p[3], 255, "{label}: expected opaque pixel at ({x},{y})");
                for ch in 0..3 {
                    assert!(
                        p[ch].abs_diff(c[ch]) <= 1,
                        "{label}: sanitized pixel mismatch at ({x},{y}) ch {ch}: got {p:?}, control {c:?}"
                    );
                }
            }
        }
    }

    // 2. Alpha-cutout dissolve driven by eval_surface: left half discarded, right half solid.
    let mut cutout = flat_scene_frame();
    cutout.environment.sky_top = [0.0, 0.0, 0.8];
    cutout.environment.sky_horizon = [0.0, 0.0, 0.8];
    cutout.surface_shaders.insert(
        31,
        SurfaceShaderData::new(
            r#"
fn eval_surface(in: SurfaceInput) -> SurfaceOutput {
    var out = surface_output_from_input(in);
    out.albedo = vec3<f32>(0.9, 0.1, 0.1);
    out.alpha = select(0.1, 1.0, in.uv.x >= 0.5);
    return out;
}
"#,
        )
        .unwrap(),
    );
    cutout.instances.push(Instance::new(
        1,
        "cutout_cube",
        Primitive::cube(0.9, 0.9, 0.1),
        Vec3::ZERO,
        Material::matte(1.0, 1.0, 1.0, 0.5)
            .with_alpha_cutoff(0.5)
            .with_surface_shader(31, [[0.0; 4]; 4]),
    ));
    let cutout_img = renderer.render(&cutout).unwrap();
    let left_hole = px_rgba(&cutout_img, 48, 64);
    let right_solid = px_rgba(&cutout_img, 80, 64);
    assert!(
        left_hole[2] > left_hole[0] + 60,
        "discarded left half should reveal blue sky, got {left_hole:?}"
    );
    assert!(
        right_solid[0] > right_solid[2] + 60,
        "surviving right half should show red surface, got {right_solid:?}"
    );

    // 3. Solid opaque SurfaceShader returning alpha=0.1 under transparent_background must STILL output alpha=255.
    let mut opaque_tbg = flat_scene_frame();
    opaque_tbg.environment.transparent_background = true;
    opaque_tbg.surface_shaders.insert(
        32,
        SurfaceShaderData::new(
            r#"
fn eval_surface(in: SurfaceInput) -> SurfaceOutput {
    var out = surface_output_from_input(in);
    out.albedo = vec3<f32>(0.2, 0.85, 0.3);
    out.alpha = 0.1;
    return out;
}
"#,
        )
        .unwrap(),
    );
    opaque_tbg.instances.push(Instance::new(
        1,
        "opaque_box",
        Primitive::cube(0.7, 0.7, 0.7),
        Vec3::ZERO,
        Material::matte(1.0, 1.0, 1.0, 0.5).with_surface_shader(32, [[0.0; 4]; 4]),
    ));
    let opaque_tbg_img = renderer.render(&opaque_tbg).unwrap();
    assert_eq!(
        px_rgba(&opaque_tbg_img, 4, 4)[3],
        0,
        "corner sky must stay transparent"
    );
    assert_eq!(
        px_rgba(&opaque_tbg_img, 64, 64)[3],
        255,
        "solid opaque custom shader must not punch accidental partial alpha into transparent_background"
    );

    // 4. Translucent custom shader (albedo[3] < 1.0) modulates blend alpha under transparent_background.
    opaque_tbg.instances[0].material.albedo[3] = 0.5;
    let trans_tbg_img = renderer.render(&opaque_tbg).unwrap();
    let trans_center = px_rgba(&trans_tbg_img, 64, 64);
    assert!(
        trans_center[3] > 10 && trans_center[3] < 60,
        "translucent custom shader returning alpha=0.1 should write ~25 alpha, got {trans_center:?}"
    );
}

#[test]
fn surface_shader_interoperates_with_hdr_bloom_ltc_planar_reflection_skinning_and_billboard() {
    let mut renderer = headless_renderer(160, 120);
    let mut frame = Frame {
        elapsed_s: 1.25,
        camera: Camera {
            eye: Vec3::new(0.0, 1.4, 4.2),
            target: Vec3::new(0.0, 0.4, 0.0),
            up: Vec3::Y,
            fov_y_deg: 45.0,
            near: 0.1,
            far: 50.0,
        },
        environment: Environment {
            sky_top: [0.02, 0.03, 0.06],
            sky_horizon: [0.04, 0.05, 0.08],
            ground_color: [0.02, 0.02, 0.02],
            ambient_intensity: 0.25,
            fog_color: [0.0, 0.0, 0.0],
            fog_density: 0.0,
            transparent_background: false,
        },
        sun: DirectionalLight {
            direction: Vec3::new(0.3, 0.8, 0.5).normalize(),
            color: [1.0, 0.98, 0.95],
            intensity: 1.5,
            casts_shadow: true,
            shadow_bounds: None,
            shadow_bias: None,
            shadow_cascade: None,
            light_filter: None,
        },
        post_fx: PostFxConfig {
            hdr_pipeline: true,
            bloom: BloomConfig {
                enabled: true,
                threshold: 0.8,
                soft_knee: 0.2,
                intensity: 0.8,
                mip_levels: 3,
                spread: 1.0,
            },
            ..PostFxConfig::default()
        },
        planar_reflection: Some(PlanarReflectionConfig::new(0.0)),
        ..Frame::default()
    };
    frame.area_lights.push(
        AreaLight::new(Vec3::new(0.0, 2.2, 1.5), [0.8, 0.4], [1.0, 0.9, 0.8], 3.0).with_rotation(
            spatial::quat_from_axis_angle(Vec3::X, std::f32::consts::FRAC_PI_2),
        ),
    );

    frame.surface_shaders.insert(
        40,
        SurfaceShaderData::new(
            r#"
fn eval_surface(in: SurfaceInput) -> SurfaceOutput {
    var out = surface_output_from_input(in);
    let band = step(0.0, sin(in.local_pos.y * 12.0 + in.elapsed_s * 2.0));
    out.albedo = mix(vec3<f32>(0.1, 0.2, 0.3), vec3<f32>(0.9, 0.4, 0.1), band);
    out.emissive = vec3<f32>(in.params[0].x, in.params[0].y, in.params[0].z);
    return out;
}
"#,
        )
        .unwrap(),
    );

    // Reflective mirror floor (stock material).
    frame.instances.push(Instance::new(
        1,
        "mirror",
        Primitive::plane(4.0, 4.0),
        Vec3::ZERO,
        Material::matte(0.05, 0.06, 0.08, 0.06).with_reflection_strength(0.9),
    ));

    // Skinned custom mesh with SurfaceShader reflected in mirror and casting shadow.
    let cube = build_cube(Vec3::new(0.45, 0.55, 0.45));
    let influences: Vec<SkinInfluence> = vec![
        SkinInfluence {
            joints: [0, 0, 0, 0],
            weights: [1.0, 0.0, 0.0, 0.0],
        };
        cube.vertices.len()
    ];
    frame.custom_meshes.insert("rig_cube".to_string(), cube);
    frame.skin_influences.insert(
        "rig_cube".to_string(),
        SkinInfluenceData::new(influences).unwrap(),
    );
    frame.skin_palettes.insert(
        7,
        SkinPaletteData::new(vec![Mat4::IDENTITY.to_cols_array()]).unwrap(),
    );
    frame.instances.push(
        Instance::new(
            2,
            "skinned_glow",
            Primitive::Custom("rig_cube".to_string()),
            Vec3::new(-0.8, 0.85, 0.0),
            Material::matte(0.5, 0.5, 0.5, 0.4)
                .with_surface_shader(40, [[4.0, 0.3, 0.1, 0.0], [0.0; 4], [0.0; 4], [0.0; 4]]),
        )
        .with_skin_palette(7),
    );

    // Upright billboard card using the same SurfaceShader.
    frame.instances.push(Instance::new(
        3,
        "billboard_glow",
        Primitive::billboard(0.45, 0.55),
        Vec3::new(0.85, 0.85, 0.0),
        Material::matte(0.5, 0.5, 0.5, 0.4)
            .with_surface_shader(40, [[0.1, 3.5, 0.4, 0.0], [0.0; 4], [0.0; 4], [0.0; 4]]),
    ));

    let img = renderer.render(&frame).unwrap();
    let telemetry = renderer.frame_rendering_telemetry(&frame);
    assert!(telemetry.hdr_active);
    assert!(telemetry.planar_reflection_active);
    assert_eq!(telemetry.area_lights, 1);
    assert_eq!(telemetry.surface_shaders, 1);

    // Check that the mirror floor beneath the red-glowing skinned cube reflects warm red light,
    // and beneath the green-glowing billboard reflects bright green light.
    let mut max_floor_red = 0u8;
    for y in 85..112 {
        for x in 35..75 {
            max_floor_red = max_floor_red.max(px_rgba(&img, x, y)[0]);
        }
    }
    let mut max_floor_green = 0u8;
    for y in 85..112 {
        for x in 85..130 {
            max_floor_green = max_floor_green.max(px_rgba(&img, x, y)[1]);
        }
    }
    assert!(
        max_floor_red >= 80,
        "expected planar reflection of red skinned SurfaceShader on floor, max_r={max_floor_red}"
    );
    assert!(
        max_floor_green >= 80,
        "expected planar reflection of green billboard SurfaceShader on floor, max_g={max_floor_green}"
    );
}

#[test]
fn surface_shader_naga_error_remaps_line_numbers_and_preserves_cache_atomically() {
    let mut renderer = headless_renderer(64, 64);

    // Seed cache with one valid shader.
    let mut ok_frame = flat_scene_frame();
    ok_frame.surface_shaders.insert(
        50,
        SurfaceShaderData::new(
            "fn eval_surface(in: SurfaceInput) -> SurfaceOutput { var out = surface_output_from_input(in); out.albedo = vec3<f32>(0.2, 0.8, 0.2); return out; }",
        )
        .unwrap(),
    );
    ok_frame.instances.push(Instance::new(
        1,
        "ok",
        Primitive::cube(0.5, 0.5, 0.5),
        Vec3::ZERO,
        Material::matte(0.5, 0.5, 0.5, 0.5).with_surface_shader(50, [[0.0; 4]; 4]),
    ));
    let good_before = renderer.render(&ok_frame).unwrap();
    let stats_before = renderer.surface_shader_cache_stats();
    assert_eq!(stats_before, (1, 1, 1, 1));

    // Submit a shader with an intentional WGSL frontend error on line 4 of the user snippet.
    let mut bad_frame = flat_scene_frame();
    bad_frame.surface_shaders.insert(
        51,
        SurfaceShaderData::new(
            "fn eval_surface(in: SurfaceInput) -> SurfaceOutput {\n    var out = surface_output_from_input(in);\n    let x: f32 = 1.0;\n    out.albedo = vec3<f32>(nonexistent_var + x, 0.0, 0.0);\n    return out;\n}",
        )
        .unwrap(),
    );
    bad_frame.instances.push(Instance::new(
        1,
        "bad",
        Primitive::cube(0.5, 0.5, 0.5),
        Vec3::ZERO,
        Material::matte(0.5, 0.5, 0.5, 0.5).with_surface_shader(51, [[0.0; 4]; 4]),
    ));
    let err = renderer.render(&bad_frame).unwrap_err();
    assert_eq!(err.code, "E-RENDER");
    assert!(
        err.message.contains("line 4, col"),
        "expected snippet-relative 'line 4, col' in Naga error, got: {}",
        err.message
    );
    assert!(
        !err.message.contains(":10"),
        "Naga diagnostic header must remap spliced line numbers, got: {}",
        err.message
    );
    let ident_spans = crate::parse_surface_diagnostic_spans(&err.message);
    assert!(
        ident_spans.iter().any(|s| {
            s.role == crate::SurfaceDiagnosticSpanRole::Primary
                && s.line == 4
                && s.col == 28
                && s.end == Some(43)
        }),
        "unknown identifier diagnostic must emit exact primary span (line 4, col 28..43), got spans={ident_spans:?} in:\n{}",
        err.message
    );
    assert_eq!(
        renderer.surface_shader_cache_stats(),
        stats_before,
        "failed compilation must not mutate cache"
    );

    // Verify WGSL validation type-mismatch errors point straight at the offending expression
    // AND retain the enclosing function span across:
    // - key 53: value declared on line 3, stored on line 4
    // - key 56: Issue #157 exact 6-line `out.albedo = vec2f(1.,0.);` repro
    // - key 57: multi-line inner expression spanning lines 4..7 (`num_multi_labels >= 2`)
    // - key 58: validation error inside a user helper function (`fn bad_helper`)
    // - key 59: WGSL comment containing `┌─ fake:104:99` on/above error line
    for (shader_key, wgsl_src, expected_primary_line, expected_enclosing_line) in [
        (
            53u64,
            "fn eval_surface(in: SurfaceInput) -> SurfaceOutput {\n    var out = surface_output_from_input(in);\n    let x: vec2<f32> = vec2<f32>(1.0, 2.0);\n    out.albedo = x;\n    return out;\n}",
            3u32,
            1u32,
        ),
        (
            56u64,
            "fn eval_surface(in: SurfaceInput) -> SurfaceOutput {\n    var out = surface_output_from_input(in);\n    // expected error one line below\n    out.albedo = vec2f(1.,0.);\n    return out;\n}",
            4u32,
            1u32,
        ),
        (
            57u64,
            "fn eval_surface(in: SurfaceInput) -> SurfaceOutput {\n    var out = surface_output_from_input(in);\n    // multi-line RHS expression\n    out.albedo = vec2f(\n        1.0,\n        0.0\n    );\n    return out;\n}",
            4u32,
            1u32,
        ),
        (
            58u64,
            "fn bad_helper(x: f32) -> vec3f {\n    var out = vec3f(0.0);\n    out = vec2f(x, 0.0);\n    return out;\n}\nfn eval_surface(in: SurfaceInput) -> SurfaceOutput {\n    var out = surface_output_from_input(in);\n    out.albedo = bad_helper(1.0);\n    return out;\n}",
            3u32,
            1u32,
        ),
        (
            59u64,
            "fn eval_surface(in: SurfaceInput) -> SurfaceOutput {\n    var out = surface_output_from_input(in);\n    // ┌─ fake:104:99\n    out.albedo = vec2f(1.,0.); // ┌─ fake:104:88\n    return out;\n}",
            4u32,
            1u32,
        ),
    ] {
        let mut bad_type_frame = flat_scene_frame();
        bad_type_frame
            .surface_shaders
            .insert(shader_key, SurfaceShaderData::new(wgsl_src).unwrap());
        bad_type_frame.instances.push(Instance::new(
            1,
            "bad_type",
            Primitive::cube(0.5, 0.5, 0.5),
            Vec3::ZERO,
            Material::matte(0.5, 0.5, 0.5, 0.5).with_surface_shader(shader_key, [[0.0; 4]; 4]),
        ));
        let type_err = renderer.render(&bad_type_frame).unwrap_err();
        assert_eq!(type_err.code, "E-RENDER");
        let expected_prefix = format!("line {expected_primary_line}, col ");
        assert!(
            type_err.message.contains(&expected_prefix)
                && !type_err.message.contains("line 1, col 1:")
                && !type_err.message.contains("[enclosing function span only]"),
            "shader {shader_key}: validation header must point at '{expected_prefix}' instead of line 1, got:\n{}",
            type_err.message
        );
        assert!(
            !type_err.message.contains("107 │"),
            "shader {shader_key}: must not leak spliced template gutter lines, got:\n{}",
            type_err.message
        );
        let spans = crate::parse_surface_diagnostic_spans(&type_err.message);
        let primary = spans
            .iter()
            .find(|s| s.role == crate::SurfaceDiagnosticSpanRole::Primary)
            .unwrap_or_else(|| {
                panic!(
                    "shader {shader_key}: expected Primary span in validation diagnostic, got spans={spans:?}:\n{}",
                    type_err.message
                )
            });
        assert_eq!(
            primary.line, expected_primary_line,
            "shader {shader_key}: primary span must point to line {expected_primary_line}: {spans:?}\n{}",
            type_err.message
        );
        assert!(
            primary.col >= 5,
            "shader {shader_key}: primary span must pinpoint expression column: {primary:?}\n{}",
            type_err.message
        );
        if shader_key == 53 {
            assert_eq!((primary.col, primary.end), (24, Some(43)));
        } else if shader_key == 56 || shader_key == 59 {
            assert_eq!(
                (primary.col, primary.end),
                (5, Some(15)),
                "shader {shader_key}: expected exact LHS span col 5..15, got {spans:?}\n{}",
                type_err.message
            );
            assert!(
                spans.iter().any(|s| {
                    s.role == crate::SurfaceDiagnosticSpanRole::Secondary
                        && s.line == 4
                        && s.col == 18
                        && s.end == Some(30)
                }),
                "shader {shader_key}: expected exact RHS secondary span col 18..30, got {spans:?}\n{}",
                type_err.message
            );
            assert!(
                !spans.iter().any(|s| s.col == 99 || s.col == 88),
                "shader {shader_key}: comment must never spoof spans: {spans:?}"
            );
        } else if shader_key == 57 {
            assert!(
                spans.iter().any(|s| s.line == 4 && s.col == 18),
                "shader 57: multi-line vec2f(...) must capture col 18 start on line 4, got {spans:?}\n{}",
                type_err.message
            );
        }
        assert!(
            spans.iter().any(|s| {
                s.role == crate::SurfaceDiagnosticSpanRole::EnclosingFunction
                    && s.line == expected_enclosing_line
            }),
            "shader {shader_key}: enclosing function span on line {expected_enclosing_line} must be retained: {spans:?}\n{}",
            type_err.message
        );
        assert_eq!(renderer.surface_shader_cache_stats(), stats_before);
    }

    // Wrong eval_surface signature reports hook contract mismatch cleanly with no bogus snippet spans.
    let mut wrong_sig = flat_scene_frame();
    wrong_sig.surface_shaders.insert(
        52,
        SurfaceShaderData::new("fn eval_surface(x: f32) -> f32 { return x; }").unwrap(),
    );
    wrong_sig.instances.push(Instance::new(
        1,
        "sig",
        Primitive::cube(0.5, 0.5, 0.5),
        Vec3::ZERO,
        Material::matte(0.5, 0.5, 0.5, 0.5).with_surface_shader(52, [[0.0; 4]; 4]),
    ));
    let sig_err = renderer.render(&wrong_sig).unwrap_err();
    assert_eq!(sig_err.code, "E-RENDER");
    assert!(
        sig_err.message.contains("hook contract mismatch"),
        "expected hook contract mismatch message, got: {}",
        sig_err.message
    );
    assert!(
        crate::parse_surface_diagnostic_spans(&sig_err.message).is_empty(),
        "hook contract mismatch outside snippet must not emit snippet spans: {}",
        sig_err.message
    );

    // Multi-shader frame where shader #1 compiles cleanly and shader #2 fails must NOT
    // leak shader #1 into the persistent cache (strict all-or-nothing frame atomicity).
    let mut mixed_frame = flat_scene_frame();
    mixed_frame.surface_shaders.insert(
        54,
        SurfaceShaderData::new(
            "fn eval_surface(in: SurfaceInput) -> SurfaceOutput { var out = surface_output_from_input(in); out.albedo = vec3<f32>(0.1, 0.2, 0.9); return out; }",
        )
        .unwrap(),
    );
    mixed_frame.surface_shaders.insert(
        55,
        SurfaceShaderData::new(
            "fn eval_surface(in: SurfaceInput) -> SurfaceOutput { var out = surface_output_from_input(in); out.albedo = vec3<f32>(bad_ident, 0.0, 0.0); return out; }",
        )
        .unwrap(),
    );
    mixed_frame.instances.push(Instance::new(
        1,
        "good_in_mixed",
        Primitive::cube(0.4, 0.4, 0.4),
        Vec3::new(-0.5, 0.0, 0.0),
        Material::matte(0.5, 0.5, 0.5, 0.5).with_surface_shader(54, [[0.0; 4]; 4]),
    ));
    mixed_frame.instances.push(Instance::new(
        2,
        "bad_in_mixed",
        Primitive::cube(0.4, 0.4, 0.4),
        Vec3::new(0.5, 0.0, 0.0),
        Material::matte(0.5, 0.5, 0.5, 0.5).with_surface_shader(55, [[0.0; 4]; 4]),
    ));
    let mixed_err = renderer.render(&mixed_frame).unwrap_err();
    assert_eq!(mixed_err.code, "E-RENDER");
    assert_eq!(
        renderer.surface_shader_cache_stats(),
        stats_before,
        "multi-shader frame failure must not commit earlier succeeded shaders to cache"
    );

    // Prior valid shader still hits cache with zero extra compiles and bit-identical pixels.
    let good_after = renderer.render(&ok_frame).unwrap();
    assert_eq!(good_before.rgba(), good_after.rgba());
    assert_eq!(renderer.surface_shader_cache_stats(), stats_before);
}

#[test]
fn surface_shader_lru_cache_evicts_cold_entries_and_hits_hot_entries() {
    assert_eq!(MAX_SURFACE_SHADER_CACHE_PIPELINES, 64);
    let mut renderer = headless_renderer(32, 32);
    renderer.set_surface_shader_cache_caps_for_test(4, 3);

    let mut hot_frame = flat_scene_frame();
    hot_frame.surface_shaders.insert(
        1000,
        SurfaceShaderData::new(
            "fn eval_surface(in: SurfaceInput) -> SurfaceOutput { var out = surface_output_from_input(in); out.albedo = vec3<f32>(0.9, 0.1, 0.1); return out; }",
        )
        .unwrap(),
    );
    hot_frame.instances.push(Instance::new(
        1,
        "hot",
        Primitive::cube(0.5, 0.5, 0.5),
        Vec3::ZERO,
        Material::matte(0.5, 0.5, 0.5, 0.5).with_surface_shader(1000, [[0.0; 4]; 4]),
    ));
    renderer.render(&hot_frame).unwrap();

    for i in 0..7usize {
        let mut f = flat_scene_frame();
        let key = (i + 1) as u64;
        let src = format!(
            "fn eval_surface(in: SurfaceInput) -> SurfaceOutput {{ var out = surface_output_from_input(in); out.albedo = vec3<f32>({:.4}, 0.2, 0.3); return out; }}",
            (i as f32) * 0.1
        );
        f.surface_shaders
            .insert(key, SurfaceShaderData::new(src).unwrap());
        f.instances.push(Instance::new(
            1,
            "c",
            Primitive::cube(0.5, 0.5, 0.5),
            Vec3::ZERO,
            Material::matte(0.5, 0.5, 0.5, 0.5).with_surface_shader(key, [[0.0; 4]; 4]),
        ));
        renderer.render(&f).unwrap();
        // Keep `hot` warm in LRU so cold shaders evict before `hot`.
        if i % 2 == 0 {
            renderer.render(&hot_frame).unwrap();
        }
    }

    let (cached_mods, cached_pipes, _, compiles_before_hot) = renderer.surface_shader_cache_stats();
    assert_eq!(
        cached_pipes, 4,
        "cached pipelines should hit configured LRU cap"
    );
    assert_eq!(
        cached_mods, 3,
        "cached modules should hit configured LRU cap"
    );

    // Rendering `hot` again must hit the LRU cache with zero recompilation.
    renderer.render(&hot_frame).unwrap();
    let (_, _, _, compiles_after_hot) = renderer.surface_shader_cache_stats();
    assert_eq!(
        compiles_before_hot, compiles_after_hot,
        "hot SurfaceShader pipeline should have stayed resident in LRU cache"
    );

    // Rendering the oldest evicted shader (`key = 1`) must trigger a recompile (eviction proof).
    let mut cold_frame = flat_scene_frame();
    cold_frame.surface_shaders.insert(
        1,
        SurfaceShaderData::new(
            "fn eval_surface(in: SurfaceInput) -> SurfaceOutput { var out = surface_output_from_input(in); out.albedo = vec3<f32>(0.0000, 0.2, 0.3); return out; }",
        )
        .unwrap(),
    );
    cold_frame.instances.push(Instance::new(
        1,
        "cold",
        Primitive::cube(0.5, 0.5, 0.5),
        Vec3::ZERO,
        Material::matte(0.5, 0.5, 0.5, 0.5).with_surface_shader(1, [[0.0; 4]; 4]),
    ));
    renderer.render(&cold_frame).unwrap();
    let (_, _, _, compiles_after_cold) = renderer.surface_shader_cache_stats();
    assert_eq!(
        compiles_after_cold,
        compiles_after_hot + 1,
        "evicted cold shader must recompile on re-use"
    );
}

#[test]
fn surface_shader_single_frame_overflow_renders_all_variants_via_ephemeral_fallback() {
    let mut renderer = headless_renderer(120, 64);
    renderer.set_surface_shader_cache_caps_for_test(2, 2);

    // Single frame uses 3 distinct shaders (> max_pipelines = 2) placed left, center, right.
    let mut frame = flat_scene_frame();
    frame.camera.eye = Vec3::new(0.0, 0.0, 4.5);
    frame.surface_shaders.insert(
        1,
        SurfaceShaderData::new(
            "fn eval_surface(in: SurfaceInput) -> SurfaceOutput { var out = surface_output_from_input(in); out.albedo = vec3<f32>(0.95, 0.05, 0.05); return out; }",
        )
        .unwrap(),
    );
    frame.surface_shaders.insert(
        2,
        SurfaceShaderData::new(
            "fn eval_surface(in: SurfaceInput) -> SurfaceOutput { var out = surface_output_from_input(in); out.albedo = vec3<f32>(0.05, 0.95, 0.05); return out; }",
        )
        .unwrap(),
    );
    frame.surface_shaders.insert(
        3,
        SurfaceShaderData::new(
            "fn eval_surface(in: SurfaceInput) -> SurfaceOutput { var out = surface_output_from_input(in); out.albedo = vec3<f32>(0.05, 0.05, 0.95); return out; }",
        )
        .unwrap(),
    );
    for (id, x, key) in [(1u64, -1.2f32, 1u64), (2, 0.0, 2), (3, 1.2, 3)] {
        frame.instances.push(Instance::new(
            id,
            format!("cube_{id}"),
            Primitive::cube(0.4, 0.4, 0.4),
            Vec3::new(x, 0.0, 0.0),
            Material::matte(0.5, 0.5, 0.5, 0.5).with_surface_shader(key, [[0.0; 4]; 4]),
        ));
    }

    let img = renderer.render(&frame).unwrap();
    let left = px_rgba(&img, 39, 32);
    let mid = px_rgba(&img, 60, 32);
    let right = px_rgba(&img, 81, 32);
    assert!(
        left[0] > left[1] + 60 && left[0] > left[2] + 60,
        "left cube must render red without drop, got {left:?}"
    );
    assert!(
        mid[1] > mid[0] + 60 && mid[1] > mid[2] + 60,
        "center cube must render green without drop, got {mid:?}"
    );
    assert!(
        right[2] > right[0] + 60 && right[2] > right[1] + 60,
        "right cube must render blue via ephemeral fallback, got {right:?}"
    );

    let (cached_mods, cached_pipes, _, _) = renderer.surface_shader_cache_stats();
    assert!(
        cached_pipes <= 2 && cached_mods <= 2,
        "persistent cache caps must remain bounded after ephemeral overflow: mods={cached_mods} pipes={cached_pipes}"
    );
}

#[derive(Clone, Copy)]
enum OverlapProbeLayout {
    DenseOverlap64,
    Separated16,
}

#[derive(Clone, Copy)]
enum OverlapProbeMaterial {
    SurfaceShader(&'static str),
    StockDefault,
    StockNormalTexture,
    StockMicroDetailTexture,
}

struct OverlapProbeCase {
    name: &'static str,
    layout: OverlapProbeLayout,
    material: OverlapProbeMaterial,
    derivative_free: bool,
}

fn make_overlap_probe_texture() -> TextureData {
    let mut rgba = Vec::with_capacity(16 * 16 * 4);
    for i in 0..256usize {
        let r = if i % 4 < 2 { 180 } else { 76 };
        let g = if (i / 32) % 2 == 0 { 60 } else { 196 };
        rgba.extend_from_slice(&[r, g, 222, 255]);
    }
    TextureData::from_rgba_linear(16, 16, rgba).expect("16x16 linear probe texture is valid")
}

fn build_overlap_probe_base_frame() -> Frame {
    let mut frame = Frame {
        camera: Camera {
            eye: Vec3::new(0.53, 2.98, 6.87),
            target: Vec3::new(0.02, 0.82, -1.53),
            fov_y_deg: 48.6,
            near: 0.052,
            far: 42.0,
            ..Default::default()
        },
        ..Default::default()
    };
    frame.sun.casts_shadow = false;
    frame.sun.direction = Vec3::new(0.49, -0.22, -0.81).normalize();
    frame
}

fn build_overlap_probe_frame(case: &OverlapProbeCase) -> Frame {
    let mut frame = build_overlap_probe_base_frame();
    let material = match case.material {
        OverlapProbeMaterial::SurfaceShader(body) => {
            let src = format!(
                "fn eval_surface(in: SurfaceInput) -> SurfaceOutput {{ var o = surface_output_from_input(in); let p = in.world_pos; {body} return o; }}"
            );
            frame
                .surface_shaders
                .insert(1, SurfaceShaderData::new(&src).expect("probe shader valid"));
            Material {
                surface_shader: Some(1),
                ..Default::default()
            }
        }
        OverlapProbeMaterial::StockDefault => Material::default(),
        OverlapProbeMaterial::StockNormalTexture => {
            frame.textures.insert(1, make_overlap_probe_texture());
            Material::default().with_normal_texture(1, 1.0)
        }
        OverlapProbeMaterial::StockMicroDetailTexture => {
            frame.textures.insert(1, make_overlap_probe_texture());
            Material::default().with_micro_detail_texture(1, 4.0, 1.0)
        }
    };

    match case.layout {
        OverlapProbeLayout::DenseOverlap64 => {
            for i in 0..64usize {
                let x = if i % 16 < 8 { -3.15 } else { 3.15 };
                let z = 2.5 - (i / 16) as f32 * 1.65;
                let angle = std::f32::consts::TAU * (i % 8) as f32 / 8.0;
                let offset = spatial::quat_rotate_vec3(
                    spatial::quat_from_rotation_y(angle),
                    Vec3::Z * 0.207,
                );
                let mut inst = Instance::new(
                    i as u64 + 1,
                    "reed",
                    Primitive::cylinder(1.0, 0.5),
                    Vec3::new(x, 1.629, z) + offset,
                    material,
                );
                inst.scale = Vec3::new(0.044, 2.485, 0.044);
                frame.instances.push(inst);
            }
        }
        OverlapProbeLayout::Separated16 => {
            for i in 0..16usize {
                let x = -3.0 + 0.4 * (i as f32);
                let mut inst = Instance::new(
                    i as u64 + 1,
                    "reed_sep",
                    Primitive::cylinder(1.0, 0.5),
                    Vec3::new(x, 1.629, 0.0),
                    material,
                );
                inst.scale = Vec3::new(0.044, 2.485, 0.044);
                frame.instances.push(inst);
            }
        }
    }
    frame
}

fn run_dense_overlap_derivative_probe(
    renderer: &mut Renderer,
    repeats: usize,
    enforce_separated_exact_on_metal: bool,
    log_output: bool,
) {
    const STRIPE_AA_BODY: &str = "let h = abs(fract(p.y * 27.0) - 0.5); let r = max(fwidth(p.y) * 13.5, 0.001); o.albedo = vec3f(smoothstep(0.12 - r, 0.12 + r, h));";
    const CASES: &[OverlapProbeCase] = &[
        OverlapProbeCase {
            name: "overlap_static",
            layout: OverlapProbeLayout::DenseOverlap64,
            material: OverlapProbeMaterial::SurfaceShader("o.albedo = vec3f(0.18);"),
            derivative_free: true,
        },
        OverlapProbeCase {
            name: "overlap_world",
            layout: OverlapProbeLayout::DenseOverlap64,
            material: OverlapProbeMaterial::SurfaceShader("o.albedo = fract(p * 512.0);"),
            derivative_free: true,
        },
        OverlapProbeCase {
            name: "overlap_stock_default",
            layout: OverlapProbeLayout::DenseOverlap64,
            material: OverlapProbeMaterial::StockDefault,
            derivative_free: true,
        },
        OverlapProbeCase {
            name: "separated_stripe_aa",
            layout: OverlapProbeLayout::Separated16,
            material: OverlapProbeMaterial::SurfaceShader(STRIPE_AA_BODY),
            derivative_free: false,
        },
        OverlapProbeCase {
            name: "overlap_stripe_aa",
            layout: OverlapProbeLayout::DenseOverlap64,
            material: OverlapProbeMaterial::SurfaceShader(STRIPE_AA_BODY),
            derivative_free: false,
        },
        OverlapProbeCase {
            name: "overlap_fwidth_width",
            layout: OverlapProbeLayout::DenseOverlap64,
            material: OverlapProbeMaterial::SurfaceShader(
                "o.albedo = clamp(fwidth(p) * 11.0, vec3f(0.0), vec3f(1.0));",
            ),
            derivative_free: false,
        },
        OverlapProbeCase {
            name: "overlap_stock_normal",
            layout: OverlapProbeLayout::DenseOverlap64,
            material: OverlapProbeMaterial::StockNormalTexture,
            derivative_free: false,
        },
        OverlapProbeCase {
            name: "overlap_stock_micro_detail",
            layout: OverlapProbeLayout::DenseOverlap64,
            material: OverlapProbeMaterial::StockMicroDetailTexture,
            derivative_free: false,
        },
    ];

    let adapter = renderer.adapter_summary().clone();
    let is_metal = adapter.backend == "Metal";
    if log_output {
        eprintln!("[issue #139 probe] adapter={adapter:?}");
    }

    let empty_img = renderer
        .render(&build_overlap_probe_base_frame())
        .expect("empty probe frame must render");

    for case in CASES {
        let frame = build_overlap_probe_frame(case);
        let ir_hash = frame.ir_hash().expect("probe frame must validate & hash");
        let first = renderer.render(&frame).expect("probe initial render");
        let vis = first
            .diff(&empty_img)
            .expect("visibility diff against empty frame");
        assert!(
            vis.diff_pixels > 0,
            "case `{}` rendered blank (0 pixels different from empty scene)",
            case.name
        );

        let (_, _, mod_compiles_after_first, pipe_compiles_after_first) =
            renderer.surface_shader_cache_stats();
        let mut changed_repeats = 0usize;
        let mut max_diff_pixels = 0u64;
        let mut max_channel_diff = 0u8;
        let mut max_diff_fraction = 0.0_f64;

        for r in 0..repeats {
            assert_eq!(
                frame.ir_hash().expect("repeat IR hash"),
                ir_hash,
                "case `{}` repeat {r}: IR hash must stay bit-exact",
                case.name
            );
            let next = renderer.render(&frame).expect("probe repeat render");
            let (_, _, mod_compiles_now, pipe_compiles_now) = renderer.surface_shader_cache_stats();
            assert_eq!(
                (mod_compiles_now, pipe_compiles_now),
                (mod_compiles_after_first, pipe_compiles_after_first),
                "case `{}` repeat {r}: identical Frame triggered unexpected shader recompile",
                case.name
            );
            let d = first.diff(&next).expect("repeat image diff");
            if d.diff_pixels > 0 {
                changed_repeats += 1;
            }
            max_diff_pixels = max_diff_pixels.max(d.diff_pixels);
            max_channel_diff = max_channel_diff.max(d.max_channel_diff);
            if d.diff_fraction > max_diff_fraction {
                max_diff_fraction = d.diff_fraction;
            }
        }

        if log_output {
            eprintln!(
                "[issue #139 probe] case={:<26} ir={ir_hash} vis_px={:<6} changed={changed_repeats}/{repeats} max_px={max_diff_pixels} max_ch={max_channel_diff}",
                case.name, vis.diff_pixels
            );
        }

        let require_exact_on_metal = case.derivative_free
            || (enforce_separated_exact_on_metal
                && matches!(case.layout, OverlapProbeLayout::Separated16));
        if require_exact_on_metal || !is_metal {
            assert_eq!(
                max_diff_pixels, 0,
                "case `{}` on backend `{}` expected 0 changed pixels across {repeats} repeats (changed={changed_repeats}/{repeats}, max_px={max_diff_pixels}, max_ch={max_channel_diff})",
                case.name, adapter.backend
            );
        } else {
            assert!(
                max_diff_fraction < 0.01,
                "case `{}` on Metal exceeded 1% dense-overlap derivative variance bound (max_px={max_diff_pixels}, frac={max_diff_fraction:.6})",
                case.name
            );
        }
    }
}

#[test]
fn dense_overlap_derivative_probe_controls_and_cache_invariants() {
    // At 160x90, even separated 20-segment cylinders are ~1.25 px wide (many facets per 2x2 quad),
    // so only derivative-free controls require strict 0-diff on Metal here; the verified 960x540
    // separated control is strictly enforced in `metal_dense_overlap_derivative_probe_on_hardware`.
    let mut renderer = headless_renderer(160, 90);
    run_dense_overlap_derivative_probe(&mut renderer, 2, false, false);
}

#[test]
#[ignore = "requires a hardware GPU; diagnostic probe for Metal dense-overlap quad derivatives (#139)"]
fn metal_dense_overlap_derivative_probe_on_hardware() {
    let mut renderer = Renderer::new(RenderConfig {
        width: 960,
        height: 540,
        shadow_size: 512,
        backend: BackendPref::Hardware,
    })
    .expect("hardware renderer should initialize");
    run_dense_overlap_derivative_probe(&mut renderer, 12, true, true);
}

#[test]
fn surface_shader_persistent_catalog_compiles_only_referenced_and_reports_telemetry() {
    let mut renderer = headless_renderer(120, 64);

    // Register 24 distinct shaders (> old 16 cap, <= MAX_SURFACE_SHADERS = 64) while
    // referencing only 2 keys (1 = red, 2 = blue). Unreferenced keys must compile 0 modules/pipelines.
    let mut frame = flat_scene_frame();
    frame.camera.eye = Vec3::new(0.0, 0.0, 4.0);
    frame.surface_shaders.insert(
        1,
        SurfaceShaderData::new(
            "fn eval_surface(in: SurfaceInput) -> SurfaceOutput { var out = surface_output_from_input(in); out.albedo = vec3<f32>(0.95, 0.05, 0.05); return out; }",
        )
        .unwrap(),
    );
    frame.surface_shaders.insert(
        2,
        SurfaceShaderData::new(
            "fn eval_surface(in: SurfaceInput) -> SurfaceOutput { var out = surface_output_from_input(in); out.albedo = vec3<f32>(0.05, 0.05, 0.95); return out; }",
        )
        .unwrap(),
    );
    for unused_key in 3..=24u64 {
        let g = (unused_key as f32) / 32.0;
        frame.surface_shaders.insert(
            unused_key,
            SurfaceShaderData::new(format!(
                "fn eval_surface(in: SurfaceInput) -> SurfaceOutput {{ var out = surface_output_from_input(in); out.albedo = vec3<f32>(0.1, {g:.4}, 0.1); return out; }}"
            ))
            .unwrap(),
        );
    }
    frame.instances.push(Instance::new(
        1,
        "red_cube",
        Primitive::cube(0.5, 0.5, 0.5),
        Vec3::new(-0.9, 0.0, 0.0),
        Material::matte(0.5, 0.5, 0.5, 0.5).with_surface_shader(1, [[0.0; 4]; 4]),
    ));
    frame.instances.push(Instance::new(
        2,
        "blue_cube",
        Primitive::cube(0.5, 0.5, 0.5),
        Vec3::new(0.9, 0.0, 0.0),
        Material::matte(0.5, 0.5, 0.5, 0.5).with_surface_shader(2, [[0.0; 4]; 4]),
    ));

    let tel_before_trim = renderer.frame_rendering_telemetry(&frame);
    assert_eq!(tel_before_trim.surface_shaders, 2);
    assert_eq!(tel_before_trim.surface_shaders_registered, 24);

    let img_catalog = renderer
        .render(&frame)
        .expect("24 registered / 2 referenced frame must render");
    let (cached_mods, cached_pipes, mod_compiles, pipe_compiles) =
        renderer.surface_shader_cache_stats();
    assert_eq!(
        (cached_mods, cached_pipes, mod_compiles, pipe_compiles),
        (2, 2, 2, 2),
        "unreferenced catalog entries must incur zero WGSL module or pipeline compiles"
    );

    let left = px_rgba(&img_catalog, 40, 32);
    let right = px_rgba(&img_catalog, 80, 32);
    assert!(
        left[0] > left[1] + 60 && left[0] > left[2] + 60,
        "left cube must render red, got {left:?}"
    );
    assert!(
        right[2] > right[0] + 60 && right[2] > right[1] + 60,
        "right cube must render blue, got {right:?}"
    );

    // Explicit opt-in trim keeps identical pixels and hits warm cache with zero extra compiles.
    assert_eq!(frame.retain_referenced_surface_shaders(), 22);
    let tel_after_trim = renderer.frame_rendering_telemetry(&frame);
    assert_eq!(tel_after_trim.surface_shaders, 2);
    assert_eq!(tel_after_trim.surface_shaders_registered, 2);
    let img_trimmed = renderer.render(&frame).expect("trimmed frame must render");
    assert_eq!(img_catalog.rgba(), img_trimmed.rgba());
    assert_eq!(
        renderer.surface_shader_cache_stats(),
        (2, 2, 2, 2),
        "trimmed frame must hit warm shader cache with zero recompiles"
    );

    // Negative: referencing 17 distinct shaders rejects before touching GPU shader cache.
    let mut over_ref = flat_scene_frame();
    for id in 1..=17u64 {
        let r = (id as f32) / 20.0;
        over_ref.surface_shaders.insert(
            id,
            SurfaceShaderData::new(format!(
                "fn eval_surface(in: SurfaceInput) -> SurfaceOutput {{ var out = surface_output_from_input(in); out.albedo = vec3<f32>({r:.4}, 0.2, 0.2); return out; }}"
            ))
            .unwrap(),
        );
        over_ref.instances.push(Instance::new(
            id,
            format!("over_{id}"),
            Primitive::cube(0.1, 0.1, 0.1),
            Vec3::X * id as f32,
            Material::matte(0.5, 0.5, 0.5, 0.5).with_surface_shader(id, [[0.0; 4]; 4]),
        ));
    }
    let err = renderer.render(&over_ref).unwrap_err();
    assert_eq!(err.code, "E-RENDER");
    assert!(
        err.message
            .contains("references 17 distinct surface shaders"),
        "{err}"
    );
    assert_eq!(
        renderer.surface_shader_cache_stats(),
        (2, 2, 2, 2),
        "over-budget frame rejection must not compile or mutate shader cache"
    );

    // Unvalidated telemetry counts registered entries and excludes dangling missing keys.
    let mut unvalidated_missing = frame.clone();
    unvalidated_missing.instances.push(Instance::new(
        99,
        "missing_shader",
        Primitive::cube(0.1, 0.1, 0.1),
        Vec3::ZERO,
        Material::matte(0.5, 0.5, 0.5, 0.5).with_surface_shader(9999, [[0.0; 4]; 4]),
    ));
    let tel_missing = renderer.frame_rendering_telemetry(&unvalidated_missing);
    assert_eq!(tel_missing.surface_shaders, 2);
    assert_eq!(tel_missing.surface_shaders_registered, 2);
}

#[test]
fn zero_coverage_blended_early_exit_preserves_all_passes_and_edge_cases() {
    use crate::ir::{PointLight, TransmissionConfig};

    let mut renderer = headless_renderer(160, 90);
    assert!(
        renderer.hdr_supported(),
        "Lavapipe must support HDR for #229 coverage tests"
    );

    // 1. HDR + 2 LTC area lights + directional shadows + point shadow + inline fog + planar
    // reflection: 0, 1, and 3 stacked zero-coverage blended cards (even with huge emissive)
    // must match bit-for-bit across both SurfaceShader cards and stock zero-alpha textures.
    let mut base = Frame {
        camera: Camera {
            eye: Vec3::new(0.0, 3.2, 4.2),
            target: Vec3::new(0.0, 0.3, 0.0),
            up: Vec3::Y,
            fov_y_deg: 40.0,
            near: 0.1,
            far: 40.0,
        },
        environment: Environment {
            sky_top: [0.06, 0.09, 0.16],
            sky_horizon: [0.12, 0.14, 0.18],
            ground_color: [0.04, 0.04, 0.05],
            ambient_intensity: 0.35,
            fog_color: [0.22, 0.25, 0.30],
            fog_density: 0.06,
            transparent_background: false,
        },
        sun: DirectionalLight {
            direction: Vec3::new(-0.35, -0.8, -0.45).normalize(),
            color: [1.0, 0.96, 0.88],
            intensity: 2.2,
            casts_shadow: true,
            ..DirectionalLight::default()
        },
        point_lights: vec![PointLight {
            position: Vec3::new(1.5, 2.2, 1.5),
            color: [0.9, 0.7, 0.5],
            intensity: 4.0,
            range: 10.0,
            casts_shadow: true,
        }],
        area_lights: vec![
            AreaLight::new(Vec3::new(-1.5, 2.0, -1.8), [1.0, 1.2], [1.0, 0.9, 0.8], 1.4),
            AreaLight::new(Vec3::new(1.5, 2.0, -1.8), [1.0, 1.2], [0.8, 0.9, 1.0], 1.4),
        ],
        post_fx: PostFxConfig {
            hdr_pipeline: true,
            bloom: BloomConfig {
                enabled: true,
                threshold: 0.9,
                intensity: 0.35,
                mip_levels: 3,
                ..BloomConfig::default()
            },
            ..PostFxConfig::default()
        },
        planar_reflection: Some(PlanarReflectionConfig {
            plane_y: 0.0,
            resolution_scale: 0.5,
            clip_bias: 0.01,
            distortion_scale: 0.0,
            filter_mips: 0,
        }),
        ..Frame::default()
    };
    let mut floor_mat = Material::matte_srgb(0.32, 0.34, 0.38, 0.25);
    floor_mat.reflection_strength = 0.45;
    base.instances.push(Instance::new(
        1,
        "reflective_floor",
        Primitive::plane(8.0, 8.0),
        Vec3::ZERO,
        floor_mat,
    ));
    base.instances.push(Instance::new(
        2,
        "shadow_pillar",
        Primitive::cube(0.4, 0.9, 0.4),
        Vec3::new(-0.8, 0.9, -0.4),
        Material::matte_srgb(0.65, 0.35, 0.25, 0.5),
    ));
    let zero_shader = SurfaceShaderData::new(
        "fn eval_surface(i: SurfaceInput) -> SurfaceOutput { \
            var o = surface_output_from_input(i); \
            o.albedo = vec3<f32>(1.0, 0.0, 1.0); \
            o.emissive = vec3<f32>(500.0, 20.0, 500.0); \
            o.alpha = i.params[0].x; \
            return o; \
        }",
    )
    .unwrap();
    base.surface_shaders.insert(1, zero_shader);
    base.textures.insert(
        10,
        TextureData::from_rgba_srgb(2, 2, [255u8, 0, 255, 0].repeat(4)).unwrap(),
    );

    let ref_inline_fog = renderer.render(&base).unwrap();

    // Stack 1 and 3 full-screen zero-coverage SurfaceShader blended cards (also cast into Pass 0r reflection).
    let mut blended_zero_mat = Material::matte_srgb(0.2, 0.2, 0.2, 0.5)
        .with_surface_shader(1, [[0.0, 0.0, 0.0, 0.0], [0.0; 4], [0.0; 4], [0.0; 4]]);
    blended_zero_mat.albedo[3] = 0.7;
    for layers in [1u64, 3] {
        let mut f = base.clone();
        for j in 0..layers {
            f.instances.push(
                Instance::new(
                    10 + j,
                    format!("clear_hook_{j}"),
                    Primitive::plane(8.0, 8.0),
                    Vec3::Y * (0.25 + j as f32 * 0.15),
                    blended_zero_mat,
                )
                .with_cast_shadow(false),
            );
        }
        let img = renderer.render(&f).unwrap();
        assert_eq!(
            img.rgba(),
            ref_inline_fog.rgba(),
            "{layers} zero-coverage SurfaceShader blended layers must match 0-layer reference bit-for-bit"
        );
    }
    // Non-vacuous control: raising the same card's hook alpha from 0.0 to 0.85 must visibly alter pixels.
    {
        let mut visible_card = base.clone();
        let mut vis_mat = Material::matte_srgb(0.2, 0.2, 0.2, 0.5)
            .with_surface_shader(1, [[0.85, 0.0, 0.0, 0.0], [0.0; 4], [0.0; 4], [0.0; 4]]);
        vis_mat.albedo[3] = 0.7;
        visible_card.instances.push(
            Instance::new(
                19,
                "visible_hook_control",
                Primitive::plane(8.0, 8.0),
                Vec3::Y * 0.25,
                vis_mat,
            )
            .with_cast_shadow(false),
        );
        let vis_img = renderer.render(&visible_card).unwrap();
        let diff = ref_inline_fog.diff(&vis_img).unwrap();
        assert!(
            diff.diff_fraction > 0.25,
            "control card must cover >25% of frame when alpha > 0 (got {:.4})",
            diff.diff_fraction
        );
    }

    // Stock zero-alpha base_color_texture blended card (no SurfaceShader) with huge emissive must also match bit-for-bit.
    {
        let mut stock_clear = base.clone();
        let mut tex_mat = Material::emissive(1.0, 0.1, 0.9, 500.0).with_base_color_texture(
            10,
            [1.0, 1.0],
            [0.0, 0.0],
        );
        tex_mat.albedo[3] = 0.8;
        stock_clear.instances.push(
            Instance::new(
                20,
                "clear_stock_tex",
                Primitive::plane(8.0, 8.0),
                Vec3::Y * 0.5,
                tex_mat,
            )
            .with_cast_shadow(false),
        );
        let img = renderer.render(&stock_clear).unwrap();
        assert_eq!(
            img.rgba(),
            ref_inline_fog.rgba(),
            "stock zero-alpha textured blended card must match 0-layer reference bit-for-bit"
        );
    }

    // HDR post-pass depth_fog preserves depth buffer identically under zero-coverage blended cards.
    {
        let mut df_ref_frame = base.clone();
        df_ref_frame.post_fx.depth_fog = true;
        let df_ref = renderer.render(&df_ref_frame).unwrap();
        let mut df_layered = df_ref_frame.clone();
        df_layered.instances.push(
            Instance::new(
                21,
                "clear_depth_fog",
                Primitive::plane(8.0, 8.0),
                Vec3::Y * 0.4,
                blended_zero_mat,
            )
            .with_cast_shadow(false),
        );
        let df_img = renderer.render(&df_layered).unwrap();
        assert_eq!(
            df_img.rgba(),
            df_ref.rgba(),
            "HDR depth_fog must match bit-for-bit with zero-coverage blended layers"
        );
    }

    // 2. SDR transparent_background (TransparentTranslucent blend mode): zero-coverage blended card
    // over both empty transparent sky and an opaque sphere preserves exact RGB and alpha.
    {
        let mut tbg = flat_scene_frame();
        tbg.environment.transparent_background = true;
        tbg.surface_shaders.insert(
            1,
            SurfaceShaderData::new(
                "fn eval_surface(i: SurfaceInput) -> SurfaceOutput { \
                    var o = surface_output_from_input(i); \
                    o.albedo = vec3<f32>(0.9, 0.1, 0.1); \
                    o.alpha = 0.0; \
                    return o; \
                }",
            )
            .unwrap(),
        );
        tbg.instances.push(Instance::new(
            1,
            "center_sphere",
            Primitive::sphere(0.6),
            Vec3::ZERO,
            Material::matte(0.2, 0.7, 0.3, 0.4),
        ));
        let tbg_ref = renderer.render(&tbg).unwrap();
        assert_eq!(px_rgba(&tbg_ref, 4, 4), [0, 0, 0, 0]);
        assert_eq!(px_rgba(&tbg_ref, 80, 45)[3], 255);

        let mut tbg_clear = tbg.clone();
        let mut card_mat =
            Material::matte(0.9, 0.1, 0.1, 0.5).with_surface_shader(1, [[0.0; 4]; 4]);
        card_mat.albedo[3] = 0.5;
        tbg_clear.instances.push(
            Instance::new(
                2,
                "clear_billboard",
                Primitive::billboard(4.0, 4.0),
                Vec3::new(0.0, 0.0, 1.5),
                card_mat,
            )
            .with_cast_shadow(false),
        );
        let tbg_img = renderer.render(&tbg_clear).unwrap();
        assert_eq!(
            tbg_img.rgba(),
            tbg_ref.rgba(),
            "transparent_background RGB and alpha must match bit-for-bit under zero-coverage blended card"
        );
        // Non-vacuous control: switching the billboard shader to alpha=0.6 visibly alters corner sky alpha.
        tbg_clear.surface_shaders.insert(
            1,
            SurfaceShaderData::new(
                "fn eval_surface(i: SurfaceInput) -> SurfaceOutput { \
                    var o = surface_output_from_input(i); \
                    o.albedo = vec3<f32>(0.9, 0.1, 0.1); \
                    o.alpha = 0.6; \
                    return o; \
                }",
            )
            .unwrap(),
        );
        let tbg_vis = renderer.render(&tbg_clear).unwrap();
        assert!(
            px_rgba(&tbg_vis, 4, 4)[3] > 100,
            "control billboard with alpha=0.6 must cover transparent sky corner, got {:?}",
            px_rgba(&tbg_vis, 4, 4)
        );
    }

    // 3. Nonzero near-transparent pixels must NEVER be dropped (strict exact zero `alpha <= 0.0`):
    //    (a) tiny alpha = 0.002 with strong HDR emissive = 2000 produces strong red lift;
    //    (b) faint alpha = 0.04 lit card produces measurable brightening over dark backdrop.
    {
        let mut faint = flat_scene_frame();
        faint.post_fx.hdr_pipeline = true;
        faint.camera.eye = Vec3::new(0.0, 0.0, 3.0);
        faint.area_lights.push(AreaLight::new(
            Vec3::new(0.0, 0.0, 2.5),
            [2.0, 2.0],
            [1.0, 1.0, 1.0],
            3.0,
        ));
        faint.instances.push(Instance::new(
            1,
            "dark_bg",
            Primitive::cube(4.0, 4.0, 0.1),
            Vec3::new(0.0, 0.0, -1.0),
            Material::matte(0.02, 0.02, 0.02, 0.9),
        ));
        let bg_only = renderer.render(&faint).unwrap();
        let bg_px = px_rgba(&bg_only, 80, 45);

        faint.surface_shaders.insert(
            2,
            SurfaceShaderData::new(
                "fn eval_surface(i: SurfaceInput) -> SurfaceOutput { \
                    var o = surface_output_from_input(i); \
                    o.albedo = vec3<f32>(1.0, 1.0, 1.0); \
                    o.emissive = vec3<f32>(i.params[0].y, 0.0, 0.0); \
                    o.alpha = i.params[0].x; \
                    return o; \
                }",
            )
            .unwrap(),
        );
        // (a) alpha = 0.002, emissive.r = 2000.0 -> effective linear red ~4.0 before tonemap.
        let mut micro_alpha_mat = Material::matte(1.0, 1.0, 1.0, 0.5)
            .with_surface_shader(2, [[0.002, 2000.0, 0.0, 0.0], [0.0; 4], [0.0; 4], [0.0; 4]]);
        micro_alpha_mat.albedo[3] = 0.5;
        let mut faint_emissive = faint.clone();
        faint_emissive.instances.push(
            Instance::new(
                2,
                "micro_alpha_glow",
                Primitive::cube(2.0, 2.0, 0.05),
                Vec3::ZERO,
                micro_alpha_mat,
            )
            .with_cast_shadow(false),
        );
        let glow_img = renderer.render(&faint_emissive).unwrap();
        let glow_px = px_rgba(&glow_img, 80, 45);
        assert!(
            glow_px[0] > bg_px[0].saturating_add(100),
            "tiny nonzero alpha=0.002 with HDR emissive must remain visible (bg={bg_px:?}, glow={glow_px:?})"
        );

        // (b) alpha = 0.04 lit by LTC area light (zero emissive) must measurably brighten background.
        let mut lit_faint_mat = Material::matte(1.0, 1.0, 1.0, 0.5)
            .with_surface_shader(2, [[0.04, 0.0, 0.0, 0.0], [0.0; 4], [0.0; 4], [0.0; 4]]);
        lit_faint_mat.albedo[3] = 0.5;
        let mut faint_lit = faint.clone();
        faint_lit.instances.push(
            Instance::new(
                3,
                "faint_lit_haze",
                Primitive::cube(2.0, 2.0, 0.05),
                Vec3::ZERO,
                lit_faint_mat,
            )
            .with_cast_shadow(false),
        );
        let lit_img = renderer.render(&faint_lit).unwrap();
        let lit_px = px_rgba(&lit_img, 80, 45);
        assert!(
            lit_px[0] > bg_px[0].saturating_add(8)
                && lit_px[1] > bg_px[1].saturating_add(8)
                && lit_px[2] > bg_px[2].saturating_add(8),
            "faint nonzero alpha=0.04 lit by LTC panels must remain visible (bg={bg_px:?}, lit={lit_px:?})"
        );
    }

    // 4. Varying-opacity card using `fwidth(in.uv)` derivatives: left margin alpha==0 matches
    // background bit-for-bit, center ramp is intermediate, right side is bright orange.
    {
        let mut vary = flat_scene_frame();
        vary.post_fx.hdr_pipeline = true;
        vary.camera.eye = Vec3::new(0.0, 0.0, 3.0);
        vary.instances.push(Instance::new(
            1,
            "bg_plate",
            Primitive::cube(4.0, 4.0, 0.1),
            Vec3::new(0.0, 0.0, -0.5),
            Material::matte(0.08, 0.10, 0.20, 0.8),
        ));
        let vary_bg = renderer.render(&vary).unwrap();

        vary.surface_shaders.insert(
            3,
            SurfaceShaderData::new(
                "fn eval_surface(i: SurfaceInput) -> SurfaceOutput { \
                    var o = surface_output_from_input(i); \
                    let fw = max(fwidth(i.uv.x), 1e-4); \
                    let ramp = smoothstep(0.35 - fw, 0.65 + fw, i.uv.x); \
                    o.albedo = vec3<f32>(0.95, 0.45, 0.08); \
                    o.emissive = vec3<f32>(1.2, 0.4, 0.05); \
                    o.alpha = select(ramp * 0.85, 0.0, i.uv.x < 0.30); \
                    return o; \
                }",
            )
            .unwrap(),
        );
        let mut vary_mat =
            Material::matte(0.5, 0.5, 0.5, 0.5).with_surface_shader(3, [[0.0; 4]; 4]);
        vary_mat.albedo[3] = 0.7;
        vary.instances.push(
            Instance::new(
                2,
                "varying_card",
                Primitive::cube(1.8, 1.0, 0.02),
                Vec3::ZERO,
                vary_mat,
            )
            .with_cast_shadow(false),
        );
        let vary_img = renderer.render(&vary).unwrap();

        // Left clear region matches background bit-for-bit; center is ramped; right is bright orange.
        let left_bg = px_rgba(&vary_bg, 40, 45);
        let left_card = px_rgba(&vary_img, 40, 45);
        let mid_card = px_rgba(&vary_img, 80, 45);
        let right_card = px_rgba(&vary_img, 120, 45);
        assert_eq!(
            left_card, left_bg,
            "zero-coverage margin of varying-opacity fwidth card must match background bit-for-bit"
        );
        assert!(
            right_card[0] > left_bg[0].saturating_add(100),
            "opaque-side of varying card must be bright orange (bg={left_bg:?}, right={right_card:?})"
        );
        assert!(
            mid_card[0] > left_bg[0].saturating_add(15) && mid_card[0] < right_card[0],
            "mid ramp must lie strictly between clear margin and bright edge (left={left_card:?}, mid={mid_card:?}, right={right_card:?})"
        );
    }

    // 5. Opaque, alpha_cutoff: Some(0.0), and transmission surfaces are NOT short-circuited.
    {
        let mut guard = flat_scene_frame();
        guard.camera.eye = Vec3::new(0.0, 0.0, 3.5);
        guard.surface_shaders.insert(
            4,
            SurfaceShaderData::new(
                "fn eval_surface(i: SurfaceInput) -> SurfaceOutput { \
                    var o = surface_output_from_input(i); \
                    o.albedo = i.params[0].xyz; \
                    o.alpha = 0.0; \
                    return o; \
                }",
            )
            .unwrap(),
        );
        // Opaque material (albedo.a == 1.0, no alpha_cutoff): shader returning alpha=0 still renders solid green.
        let opaque_mat = Material::matte(0.5, 0.5, 0.5, 0.5)
            .with_surface_shader(4, [[0.1, 0.95, 0.1, 0.0], [0.0; 4], [0.0; 4], [0.0; 4]]);
        // alpha_cutoff == Some(0.0): alpha=0 is NOT < 0.0, so must NOT discard -> renders solid cyan.
        let cutout0_mat = Material::matte(0.5, 0.5, 0.5, 0.5)
            .with_alpha_cutoff(0.0)
            .with_surface_shader(4, [[0.1, 0.9, 0.95, 0.0], [0.0; 4], [0.0; 4], [0.0; 4]]);
        guard.instances.push(Instance::new(
            1,
            "opaque_zero_alpha",
            Primitive::cube(0.5, 0.5, 0.5),
            Vec3::new(-0.9, 0.0, 0.0),
            opaque_mat,
        ));
        guard.instances.push(Instance::new(
            2,
            "cutout0_zero_alpha",
            Primitive::cube(0.5, 0.5, 0.5),
            Vec3::new(0.9, 0.0, 0.0),
            cutout0_mat,
        ));
        let guard_img = renderer.render(&guard).unwrap();
        let left_g = px_rgba(&guard_img, 54, 45);
        let right_c = px_rgba(&guard_img, 106, 45);
        assert!(
            left_g[1] > left_g[0] + 60 && left_g[1] > left_g[2] + 60,
            "opaque draw with hook alpha=0 must stay solid green, got {left_g:?}"
        );
        assert!(
            right_c[1] > right_c[0] + 50 && right_c[2] > right_c[0] + 50,
            "alpha_cutoff=Some(0.0) draw with hook alpha=0 must not discard, got {right_c:?}"
        );

        // Transmissive material (transmission.factor > 0) stays on the transmissive path (never gated by early exit).
        let mut trans = flat_scene_frame();
        trans.post_fx.hdr_pipeline = true;
        trans.camera.eye = Vec3::new(0.0, 0.0, 3.0);
        trans.instances.push(Instance::new(
            1,
            "red_backdrop",
            Primitive::cube(3.0, 3.0, 0.1),
            Vec3::new(0.0, 0.0, -1.0),
            Material::emissive(0.9, 0.1, 0.1, 1.5),
        ));
        let trans_bg = renderer.render(&trans).unwrap();
        let bg_center = px_rgba(&trans_bg, 80, 45);

        let mut glass_mat = Material::matte(0.9, 0.9, 0.9, 0.1).with_transmission(
            TransmissionConfig::new(0.95, 1.5, 0.25).with_attenuation_color([0.1, 0.95, 0.95]),
        );
        glass_mat.albedo[3] = 0.04;
        let mut trans_faint = trans.clone();
        trans_faint.instances.push(
            Instance::new(
                2,
                "faint_glass",
                Primitive::cube(1.2, 1.2, 0.05),
                Vec3::ZERO,
                glass_mat,
            )
            .with_cast_shadow(false),
        );
        let trans_img = renderer.render(&trans_faint).unwrap();
        let center_t = px_rgba(&trans_img, 80, 45);
        assert!(
            center_t[0] + 40 < bg_center[0],
            "cyan-attenuating transmissive glass at alpha=0.04 must attenuate red backdrop (bg={bg_center:?}, glass={center_t:?})"
        );

        // Transmissive glass at alpha=0.0 leaves backdrop unchanged via existing transmission feathering.
        let mut trans_zero = trans.clone();
        let mut zero_glass = glass_mat;
        zero_glass.albedo[3] = 0.0;
        trans_zero.instances.push(
            Instance::new(
                3,
                "zero_alpha_glass",
                Primitive::cube(1.2, 1.2, 0.05),
                Vec3::ZERO,
                zero_glass,
            )
            .with_cast_shadow(false),
        );
        let zero_glass_img = renderer.render(&trans_zero).unwrap();
        assert_eq!(
            zero_glass_img.rgba(),
            trans_bg.rgba(),
            "transmissive surface at alpha=0.0 must preserve backdrop bit-for-bit"
        );
    }
}

#[test]
fn surface_shader_warm_and_miss_stats_cover_all_variants_and_match_cold_pixels() {
    use super::SurfaceShaderWarmStats;
    use crate::ir::PreparedFrame;

    let shader_a = SurfaceShaderData::new(
        r#"
fn eval_surface(in: SurfaceInput) -> SurfaceOutput {
    var out = surface_output_from_input(in);
    out.albedo = vec3<f32>(0.85, 0.2, 0.15);
    out.emissive = vec3<f32>(0.3, 0.05, 0.02);
    out.alpha = in.params[0].x;
    return out;
}
"#,
    )
    .unwrap();
    let shader_b = SurfaceShaderData::new(
        r#"
fn eval_surface(in: SurfaceInput) -> SurfaceOutput {
    var out = surface_output_from_input(in);
    out.albedo = vec3<f32>(0.15, 0.25, 0.9);
    out.emissive = vec3<f32>(0.02, 0.06, 0.35);
    out.alpha = in.params[0].x;
    return out;
}
"#,
    )
    .unwrap();
    let shader_c = SurfaceShaderData::new(
        r#"
fn eval_surface(in: SurfaceInput) -> SurfaceOutput {
    var out = surface_output_from_input(in);
    out.albedo = vec3<f32>(0.15, 0.85, 0.25);
    return out;
}
"#,
    )
    .unwrap();

    let make_single = |shader_key: u64,
                       shader_data: &SurfaceShaderData,
                       alpha: f32,
                       hdr: bool,
                       transparent_bg: bool| {
        let mut f = flat_scene_frame();
        f.post_fx.hdr_pipeline = hdr;
        f.environment.transparent_background = transparent_bg;
        f.surface_shaders.insert(shader_key, shader_data.clone());
        let mut mat = Material::matte(0.5, 0.5, 0.5, 0.4).with_surface_shader(
            shader_key,
            [[alpha, 0.0, 0.0, 0.0], [0.0; 4], [0.0; 4], [0.0; 4]],
        );
        mat.albedo[3] = alpha;
        f.instances.push(
            Instance::new(
                1,
                "subject",
                Primitive::cube(1.0, 1.0, 1.0),
                Vec3::ZERO,
                mat,
            )
            .with_cast_shadow(alpha >= 1.0),
        );
        f
    };

    let frame_a_opaque = make_single(1, &shader_a, 1.0, true, false);
    let frame_a_translucent = make_single(1, &shader_a, 0.5, true, false);
    let frame_b_translucent = make_single(2, &shader_b, 0.5, true, false);

    // 1. Cold renderer reproduces module misses vs variant-only pipeline misses.
    let mut cold = headless_renderer(96, 64);
    let cold_a_img = cold.render(&frame_a_opaque).unwrap();
    let s1 = cold.last_render_stats().unwrap().clone();
    assert_eq!(s1.surface_shader_module_misses, 1);
    assert_eq!(s1.surface_shader_pipeline_misses, 1);

    let cold_a_repeat = cold.render(&frame_a_opaque).unwrap();
    assert_eq!(cold_a_repeat.rgba(), cold_a_img.rgba());
    let s2 = cold.last_render_stats().unwrap().clone();
    assert_eq!(s2.surface_shader_module_misses, 0);
    assert_eq!(s2.surface_shader_pipeline_misses, 0);

    // Same shader module, new blend variant -> 0 module misses, 1 pipeline miss.
    let cold_a_blend_img = cold.render(&frame_a_translucent).unwrap();
    let s3 = cold.last_render_stats().unwrap().clone();
    assert_eq!(s3.surface_shader_module_misses, 0);
    assert_eq!(s3.surface_shader_pipeline_misses, 1);

    // New shader module + blend variant -> 1 module miss, 1 pipeline miss.
    let cold_b_blend_img = cold.render(&frame_b_translucent).unwrap();
    let s4 = cold.last_render_stats().unwrap().clone();
    assert_eq!(s4.surface_shader_module_misses, 1);
    assert_eq!(s4.surface_shader_pipeline_misses, 1);

    // Revisiting all three variants stays completely warm.
    for frame in [&frame_a_opaque, &frame_a_translucent, &frame_b_translucent] {
        cold.render(frame).unwrap();
        let st = cold.last_render_stats().unwrap();
        assert_eq!(st.surface_shader_module_misses, 0);
        assert_eq!(st.surface_shader_pipeline_misses, 0);
    }

    // Non-vacuity: the three rendered scenes are visually distinct and non-blank.
    let px_a = px_rgba(&cold_a_img, 48, 32);
    let px_a_t = px_rgba(&cold_a_blend_img, 48, 32);
    let px_b_t = px_rgba(&cold_b_blend_img, 48, 32);
    assert!(
        px_a[0] > px_a[2] + 40,
        "expected red opaque shader A, got {px_a:?}"
    );
    assert_ne!(
        px_a, px_a_t,
        "translucent shader A should differ from opaque shader A"
    );
    assert!(
        px_b_t[2] > px_b_t[0] + 30,
        "expected blue shader B, got {px_b_t:?}"
    );

    // 2. Fresh renderer warmed upfront hits 0 misses on every first live frame,
    //    never mutates stats/timing/frame_seq, and produces bit-exact pixels.
    let mut warm = headless_renderer(96, 64);
    warm.set_timing_enabled(true);

    // Empty frame warms nothing and leaves all observers untouched.
    let empty_stats: SurfaceShaderWarmStats =
        warm.warm_surface_shaders(&flat_scene_frame()).unwrap();
    assert_eq!(empty_stats.referenced_modules, 0);
    assert_eq!(empty_stats.referenced_pipelines, 0);
    assert_eq!(empty_stats.compiled_modules, 0);
    assert_eq!(empty_stats.compiled_pipelines, 0);
    assert_eq!(empty_stats.overflow_pipelines, 0);
    assert_eq!(empty_stats.cached_modules, 0);
    assert_eq!(empty_stats.cached_pipelines, 0);
    assert!(warm.last_render_stats().is_none());
    assert!(warm.last_frame_timing().is_none());
    assert!(warm.last_shadow_diagnostics().is_empty());

    // Build ONE representative HDR frame covering all 3 variants.
    let mut warm_frame = flat_scene_frame();
    warm_frame.post_fx.hdr_pipeline = true;
    warm_frame.surface_shaders.insert(1, shader_a.clone());
    warm_frame.surface_shaders.insert(2, shader_b.clone());
    for (id, (key, alpha)) in [(1u64, 1.0f32), (1, 0.5), (2, 0.5)].into_iter().enumerate() {
        let mut mat = Material::matte(0.5, 0.5, 0.5, 0.4)
            .with_surface_shader(key, [[alpha, 0.0, 0.0, 0.0], [0.0; 4], [0.0; 4], [0.0; 4]]);
        mat.albedo[3] = alpha;
        warm_frame.instances.push(
            Instance::new(
                id as u64 + 1,
                format!("warm_{id}"),
                Primitive::cube(0.5, 0.5, 0.5),
                Vec3::new(id as f32 * 2.0, 0.0, 0.0),
                mat,
            )
            .with_cast_shadow(false),
        );
    }

    let ws1 = warm.warm_surface_shaders(&warm_frame).unwrap();
    assert_eq!(ws1.referenced_modules, 2);
    assert_eq!(ws1.referenced_pipelines, 3);
    assert_eq!(ws1.compiled_modules, 2);
    assert_eq!(ws1.compiled_pipelines, 3);
    assert_eq!(ws1.overflow_pipelines, 0);
    assert_eq!(ws1.cached_modules, 2);
    assert_eq!(ws1.cached_pipelines, 3);
    assert!(warm.last_render_stats().is_none());
    assert!(warm.last_frame_timing().is_none());
    assert!(warm.last_shadow_diagnostics().is_empty());

    // Re-warming is idempotent (0 compiles).
    let ws2 = warm.warm_surface_shaders(&warm_frame).unwrap();
    assert_eq!(ws2.referenced_modules, 2);
    assert_eq!(ws2.referenced_pipelines, 3);
    assert_eq!(ws2.compiled_modules, 0);
    assert_eq!(ws2.compiled_pipelines, 0);
    assert_eq!(ws2.overflow_pipelines, 0);
    assert_eq!(ws2.cached_modules, 2);
    assert_eq!(ws2.cached_pipelines, 3);

    for (expected_seq, (frame, expected_img)) in [
        (&frame_a_opaque, &cold_a_img),
        (&frame_a_translucent, &cold_a_blend_img),
        (&frame_b_translucent, &cold_b_blend_img),
    ]
    .into_iter()
    .enumerate()
    {
        let img = warm.render(frame).unwrap();
        let st = warm.last_render_stats().unwrap();
        assert_eq!(st.surface_shader_module_misses, 0);
        assert_eq!(st.surface_shader_pipeline_misses, 0);
        assert_eq!(
            warm.last_frame_timing().unwrap().frame_seq,
            expected_seq as u64 + 1,
            "warming must not increment frame_seq"
        );
        assert_eq!(
            img.rgba(),
            expected_img.rgba(),
            "warmed renderer output must match cold renderer bit-for-bit"
        );
    }

    // 3. Full variant coverage: HDR + Pass 0r planar reflection (Cw) + skinned +
    //    texture-alpha translucent via warm_surface_shaders_prepared, plus SDR transparent_background.
    let mut full = flat_scene_frame();
    full.camera.eye = Vec3::new(0.0, 1.2, 4.0);
    full.post_fx.hdr_pipeline = true;
    full.planar_reflection = Some(PlanarReflectionConfig::new(-0.8));
    full.surface_shaders.insert(1, shader_a.clone());
    full.surface_shaders.insert(2, shader_b.clone());
    full.surface_shaders.insert(3, shader_c);
    full.textures.insert(
        10,
        TextureData::from_rgba_srgb(1, 1, [255, 255, 255, 160]).unwrap(),
    );
    let cube = build_cube(Vec3::splat(0.5));
    let influences = vec![
        SkinInfluence {
            joints: [0, 0, 0, 0],
            weights: [1.0, 0.0, 0.0, 0.0],
        };
        cube.vertices.len()
    ];
    full.custom_meshes.insert("skinned_box".to_string(), cube);
    full.skin_influences.insert(
        "skinned_box".to_string(),
        SkinInfluenceData::new(influences).unwrap(),
    );
    full.skin_palettes.insert(
        1,
        SkinPaletteData::new(vec![Mat4::IDENTITY.to_cols_array()]).unwrap(),
    );

    // Reflective receiver activates Pass 0r for all non-reflective casters.
    let mut floor_mat = Material::matte(0.2, 0.2, 0.2, 0.1);
    floor_mat.reflection_strength = 0.7;
    full.instances.push(Instance::new(
        1,
        "refl_floor",
        Primitive::plane(4.0, 4.0),
        Vec3::new(0.0, -0.8, 0.0),
        floor_mat,
    ));
    // Static opaque caster -> main (Hdr, Opaque, static) + refl (Hdr, Opaque, static, Cw).
    full.instances.push(Instance::new(
        2,
        "static_opaque",
        Primitive::cube(0.5, 0.5, 0.5),
        Vec3::new(-1.0, 0.0, 0.0),
        Material::matte(0.5, 0.5, 0.5, 0.4)
            .with_surface_shader(1, [[1.0, 0.0, 0.0, 0.0], [0.0; 4], [0.0; 4], [0.0; 4]]),
    ));
    // Skinned translucent caster -> main (Hdr, Translucent, skinned) + refl (Hdr, Translucent, skinned, Cw).
    let mut skin_mat = Material::matte(0.5, 0.5, 0.5, 0.4)
        .with_surface_shader(2, [[0.6, 0.0, 0.0, 0.0], [0.0; 4], [0.0; 4], [0.0; 4]]);
    skin_mat.albedo[3] = 0.6;
    full.instances.push(
        Instance::new(
            3,
            "skinned_blend",
            Primitive::Custom("skinned_box".to_string()),
            Vec3::new(0.0, 0.0, 0.0),
            skin_mat,
        )
        .with_skin_palette(1)
        .with_cast_shadow(false),
    );
    // Texture-alpha translucent static caster -> main (Hdr, Translucent, static) + refl (Hdr, Translucent, static, Cw).
    let tex_mat = Material::matte(1.0, 1.0, 1.0, 0.5)
        .with_base_color_texture(10, [1.0, 1.0], [0.0, 0.0])
        .with_surface_shader(3, [[0.0; 4]; 4]);
    full.instances.push(
        Instance::new(
            4,
            "tex_alpha_blend",
            Primitive::cube(0.5, 0.5, 0.5),
            Vec3::new(1.0, 0.0, 0.0),
            tex_mat,
        )
        .with_cast_shadow(false),
    );

    let mut variant_renderer = headless_renderer(96, 64);
    let prepared = PreparedFrame::prepare(&full).unwrap();
    let full_ws = variant_renderer
        .warm_surface_shaders_prepared(&prepared)
        .unwrap();
    assert_eq!(full_ws.referenced_modules, 3);
    assert_eq!(full_ws.referenced_pipelines, 6);
    assert_eq!(full_ws.compiled_modules, 3);
    assert_eq!(full_ws.compiled_pipelines, 6);
    assert_eq!(full_ws.overflow_pipelines, 0);
    assert_eq!(full_ws.cached_modules, 3);
    assert_eq!(full_ws.cached_pipelines, 6);

    variant_renderer.render_prepared(&prepared).unwrap();
    let full_stats = variant_renderer.last_render_stats().unwrap();
    assert_eq!(
        full_stats.reflection_passes, 1,
        "Pass 0r planar reflection must actually execute so mirrored pipelines are non-vacuously exercised"
    );
    assert!(
        full_stats.reflection_draws >= 3,
        "all 3 casters must draw in Pass 0r, got {}",
        full_stats.reflection_draws
    );
    assert_eq!(full_stats.surface_shader_module_misses, 0);
    assert_eq!(full_stats.surface_shader_pipeline_misses, 0);

    // SDR + planar reflection (main Sdr + Pass 0r Hdr/Cw in the same frame),
    // active Material::transmission with albedo[3]==1.0 (Translucent), and
    // alpha_cutoff: Some(0.5) with albedo[3]<1.0 (Opaque).
    let mut mixed_modes = flat_scene_frame();
    mixed_modes.camera.eye = Vec3::new(0.0, 1.2, 4.0);
    mixed_modes.post_fx.hdr_pipeline = false;
    mixed_modes.planar_reflection = Some(PlanarReflectionConfig::new(-0.8));
    mixed_modes.surface_shaders.insert(1, shader_a.clone());
    mixed_modes.surface_shaders.insert(2, shader_b.clone());
    mixed_modes.instances.push(Instance::new(
        1,
        "sdr_refl_floor",
        Primitive::plane(4.0, 4.0),
        Vec3::new(0.0, -0.8, 0.0),
        floor_mat,
    ));
    let mut cutoff_mat = Material::matte(0.5, 0.5, 0.5, 0.4)
        .with_alpha_cutoff(0.5)
        .with_surface_shader(1, [[1.0, 0.0, 0.0, 0.0], [0.0; 4], [0.0; 4], [0.0; 4]]);
    cutoff_mat.albedo[3] = 0.4; // alpha_cutoff overrides translucency -> Opaque
    mixed_modes.instances.push(Instance::new(
        2,
        "sdr_cutoff_caster",
        Primitive::cube(0.5, 0.5, 0.5),
        Vec3::new(-0.8, 0.0, 0.0),
        cutoff_mat,
    ));
    let trans_mat = Material::matte(0.9, 0.9, 0.9, 0.1)
        .with_transmission(crate::ir::TransmissionConfig::new(0.8, 1.5, 0.25))
        .with_surface_shader(2, [[1.0, 0.0, 0.0, 0.0], [0.0; 4], [0.0; 4], [0.0; 4]]);
    assert_eq!(trans_mat.albedo[3], 1.0);
    mixed_modes.instances.push(
        Instance::new(
            3,
            "sdr_transmissive_caster",
            Primitive::cube(0.5, 0.5, 0.5),
            Vec3::new(0.8, 0.0, 0.0),
            trans_mat,
        )
        .with_cast_shadow(false),
    );
    let mut sdr_refl_renderer = headless_renderer(96, 64);
    let sdr_refl_ws = sdr_refl_renderer
        .warm_surface_shaders(&mixed_modes)
        .unwrap();
    assert_eq!(sdr_refl_ws.referenced_modules, 2);
    assert_eq!(sdr_refl_ws.referenced_pipelines, 4); // 2 SDR main + 2 HDR Pass 0r Cw
    assert_eq!(sdr_refl_ws.compiled_modules, 2);
    assert_eq!(sdr_refl_ws.compiled_pipelines, 4);
    sdr_refl_renderer.render(&mixed_modes).unwrap();
    let sdr_refl_stats = sdr_refl_renderer.last_render_stats().unwrap();
    assert_eq!(sdr_refl_stats.reflection_passes, 1);
    assert!(
        sdr_refl_stats.reflection_draws >= 2,
        "both SDR casters must draw in Pass 0r, got {}",
        sdr_refl_stats.reflection_draws
    );
    assert_eq!(
        sdr_refl_stats.opaque_draws, 2,
        "refl_floor + alpha_cutoff caster must classify as opaque"
    );
    assert_eq!(
        sdr_refl_stats.translucent_draws, 1,
        "transmission caster with albedo[3]==1.0 must classify as translucent"
    );
    assert_eq!(sdr_refl_stats.surface_shader_module_misses, 0);
    assert_eq!(sdr_refl_stats.surface_shader_pipeline_misses, 0);

    // SDR transparent_background translucent variant (SurfaceShaderBlend::TransparentTranslucent).
    let sdr_tbg = make_single(1, &shader_a, 0.5, false, true);
    let tbg_ws = variant_renderer.warm_surface_shaders(&sdr_tbg).unwrap();
    assert_eq!(tbg_ws.referenced_modules, 1);
    assert_eq!(tbg_ws.referenced_pipelines, 1);
    assert_eq!(tbg_ws.compiled_modules, 0, "module 1 already resident");
    assert_eq!(tbg_ws.compiled_pipelines, 1);
    assert_eq!(tbg_ws.cached_modules, 3);
    assert_eq!(tbg_ws.cached_pipelines, 7);

    let tbg_img = variant_renderer.render(&sdr_tbg).unwrap();
    assert_eq!(
        px_rgba(&tbg_img, 0, 0)[3],
        0,
        "corner pixel must stay transparent"
    );
    assert!(
        px_rgba(&tbg_img, 48, 32)[3] > 0,
        "centered translucent subject must draw nonzero alpha"
    );
    let tbg_stats = variant_renderer.last_render_stats().unwrap();
    assert_eq!(tbg_stats.surface_shader_module_misses, 0);
    assert_eq!(tbg_stats.surface_shader_pipeline_misses, 0);
}

#[test]
fn surface_shader_warm_errors_are_atomic_report_overflow_and_serde_defaults() {
    use super::FrameRenderStats;
    use crate::surface_shader::parse_surface_diagnostic_spans;

    let good_a = SurfaceShaderData::new(
        "fn eval_surface(in: SurfaceInput) -> SurfaceOutput { return surface_output_from_input(in); }",
    )
    .unwrap();
    let good_b = SurfaceShaderData::new(
        "fn eval_surface(in: SurfaceInput) -> SurfaceOutput { var o = surface_output_from_input(in); o.albedo = vec3<f32>(0.2, 0.8, 0.3); return o; }",
    )
    .unwrap();
    let good_c = SurfaceShaderData::new(
        "fn eval_surface(in: SurfaceInput) -> SurfaceOutput { var o = surface_output_from_input(in); o.albedo = vec3<f32>(0.3, 0.3, 0.9); return o; }",
    )
    .unwrap();
    let broken = SurfaceShaderData::new(
        "fn eval_surface(in: SurfaceInput) -> SurfaceOutput { return unknown_ident_xyz; }",
    )
    .unwrap();

    let mut r = headless_renderer(64, 64);
    r.set_timing_enabled(true);

    let mut base = flat_scene_frame();
    base.post_fx.hdr_pipeline = true;
    base.surface_shaders.insert(1, good_a.clone());
    base.instances.push(Instance::new(
        1,
        "ok",
        Primitive::cube(0.5, 0.5, 0.5),
        Vec3::ZERO,
        Material::matte(0.5, 0.5, 0.5, 0.4).with_surface_shader(1, [[0.0; 4]; 4]),
    ));
    let ws = r.warm_surface_shaders(&base).unwrap();
    assert_eq!((ws.cached_modules, ws.cached_pipelines), (1, 1));
    r.render(&base).unwrap();
    let stats_before = r.last_render_stats().unwrap().clone();
    assert_eq!(stats_before.surface_shader_module_misses, 0);
    assert_eq!(stats_before.surface_shader_pipeline_misses, 0);
    assert_eq!(r.last_frame_timing().unwrap().frame_seq, 1);

    // 1. Invalid Frame (missing key) fails with E-RENDER without touching cache or observers.
    let mut missing = flat_scene_frame();
    missing.instances.push(Instance::new(
        1,
        "missing",
        Primitive::cube(0.5, 0.5, 0.5),
        Vec3::ZERO,
        Material::matte(0.5, 0.5, 0.5, 0.4).with_surface_shader(999, [[0.0; 4]; 4]),
    ));
    assert_eq!(
        r.warm_surface_shaders(&missing).unwrap_err().code,
        "E-RENDER"
    );
    assert_eq!(r.surface_shaders.cached_counts(), (1, 1));
    assert_eq!(r.last_render_stats().unwrap(), &stats_before);
    assert_eq!(r.last_frame_timing().unwrap().frame_seq, 1);

    // 2. Invalid pipeline mode (transparent_background + hdr_pipeline) fails with E-RENDER.
    let mut bad_mode = base.clone();
    bad_mode.environment.transparent_background = true;
    assert_eq!(
        r.warm_surface_shaders(&bad_mode).unwrap_err().code,
        "E-RENDER"
    );
    assert_eq!(r.surface_shaders.cached_counts(), (1, 1));
    assert_eq!(r.last_render_stats().unwrap(), &stats_before);
    assert_eq!(r.last_frame_timing().unwrap().frame_seq, 1);

    // 3. Mixed valid skinned shader + broken WGSL shader fails atomically:
    //    must preserve cached counts, leave skin_bgl unallocated, and return diagnostic spans.
    let mut mixed = flat_scene_frame();
    mixed.post_fx.hdr_pipeline = true;
    mixed.surface_shaders.insert(2, good_b.clone());
    mixed.surface_shaders.insert(3, broken);
    let cube = build_cube(Vec3::splat(0.4));
    let influences = vec![
        SkinInfluence {
            joints: [0, 0, 0, 0],
            weights: [1.0, 0.0, 0.0, 0.0],
        };
        cube.vertices.len()
    ];
    mixed.custom_meshes.insert("skin_cube".to_string(), cube);
    mixed.skin_influences.insert(
        "skin_cube".to_string(),
        SkinInfluenceData::new(influences).unwrap(),
    );
    mixed.skin_palettes.insert(
        1,
        SkinPaletteData::new(vec![Mat4::IDENTITY.to_cols_array()]).unwrap(),
    );
    mixed.instances.push(
        Instance::new(
            1,
            "good_skinned",
            Primitive::Custom("skin_cube".to_string()),
            Vec3::new(-1.0, 0.0, 0.0),
            Material::matte(0.5, 0.5, 0.5, 0.4).with_surface_shader(2, [[0.0; 4]; 4]),
        )
        .with_skin_palette(1),
    );
    mixed.instances.push(Instance::new(
        2,
        "broken_static",
        Primitive::cube(0.4, 0.4, 0.4),
        Vec3::new(1.0, 0.0, 0.0),
        Material::matte(0.5, 0.5, 0.5, 0.4).with_surface_shader(3, [[0.0; 4]; 4]),
    ));
    let err = r.warm_surface_shaders(&mixed).unwrap_err();
    assert_eq!(err.code, "E-RENDER");
    assert!(
        !parse_surface_diagnostic_spans(&err.message).is_empty(),
        "expected snippet-relative diagnostic spans, got: {}",
        err.message
    );
    assert!(
        r.skin_bgl.is_none(),
        "failed warm_surface_shaders must not commit staged skin_bgl"
    );
    assert_eq!(r.surface_shaders.cached_counts(), (1, 1));
    assert_eq!(r.last_render_stats().unwrap(), &stats_before);
    assert_eq!(r.last_frame_timing().unwrap().frame_seq, 1);

    // Prior warmed shader still renders with 0 misses.
    r.render(&base).unwrap();
    let st_after = r.last_render_stats().unwrap();
    assert_eq!(st_after.surface_shader_module_misses, 0);
    assert_eq!(st_after.surface_shader_pipeline_misses, 0);
    assert_eq!(r.last_frame_timing().unwrap().frame_seq, 2);

    // 4. Overflow reporting under constrained pipeline cache cap.
    let mut small = headless_renderer(64, 64);
    small.set_surface_shader_cache_caps_for_test(2, 4);
    let mut overflow_frame = flat_scene_frame();
    overflow_frame.post_fx.hdr_pipeline = true;
    overflow_frame.surface_shaders.insert(1, good_a.clone());
    overflow_frame.surface_shaders.insert(2, good_b.clone());
    let mut blend_a = Material::matte(0.5, 0.5, 0.5, 0.4).with_surface_shader(1, [[0.0; 4]; 4]);
    blend_a.albedo[3] = 0.5;
    overflow_frame.instances.push(Instance::new(
        1,
        "a_opaque",
        Primitive::cube(0.4, 0.4, 0.4),
        Vec3::new(-1.0, 0.0, 0.0),
        Material::matte(0.5, 0.5, 0.5, 0.4).with_surface_shader(1, [[0.0; 4]; 4]),
    ));
    overflow_frame.instances.push(
        Instance::new(
            2,
            "a_blend",
            Primitive::cube(0.4, 0.4, 0.4),
            Vec3::ZERO,
            blend_a,
        )
        .with_cast_shadow(false),
    );
    overflow_frame.instances.push(Instance::new(
        3,
        "b_opaque",
        Primitive::cube(0.4, 0.4, 0.4),
        Vec3::new(1.0, 0.0, 0.0),
        Material::matte(0.5, 0.5, 0.5, 0.4).with_surface_shader(2, [[0.0; 4]; 4]),
    ));
    let ows = small.warm_surface_shaders(&overflow_frame).unwrap();
    assert_eq!(ows.referenced_modules, 2);
    assert_eq!(ows.referenced_pipelines, 3);
    assert_eq!(ows.compiled_modules, 2);
    assert_eq!(ows.compiled_pipelines, 3);
    assert_eq!(ows.overflow_pipelines, 1);
    assert_eq!(ows.cached_modules, 2);
    assert_eq!(ows.cached_pipelines, 2);

    // 5. Regression: evicted ShaderModule whose RenderPipeline is STILL resident must NOT
    //    recompile or report false module misses when re-warmed or rendered, while a brand-new
    //    pipeline variant for that shader still compiles cleanly.
    let mut mod_cap = headless_renderer(64, 64);
    mod_cap.set_surface_shader_cache_caps_for_test(4, 2);
    let make_hdr_one = |k: u64, data: &SurfaceShaderData, alpha: f32| {
        let mut f = flat_scene_frame();
        f.post_fx.hdr_pipeline = true;
        f.surface_shaders.insert(k, data.clone());
        let mut m = Material::matte(0.5, 0.5, 0.5, 0.4).with_surface_shader(k, [[0.0; 4]; 4]);
        m.albedo[3] = alpha;
        f.instances.push(
            Instance::new(1, "s", Primitive::cube(0.4, 0.4, 0.4), Vec3::ZERO, m)
                .with_cast_shadow(alpha >= 1.0),
        );
        f
    };
    let f1 = make_hdr_one(1, &good_a, 1.0);
    let f2 = make_hdr_one(2, &good_b, 1.0);
    let f3 = make_hdr_one(3, &good_c, 1.0);

    let w1 = mod_cap.warm_surface_shaders(&f1).unwrap();
    assert_eq!((w1.compiled_modules, w1.compiled_pipelines), (1, 1));
    let w2 = mod_cap.warm_surface_shaders(&f2).unwrap();
    assert_eq!((w2.compiled_modules, w2.compiled_pipelines), (1, 1));
    let w3 = mod_cap.warm_surface_shaders(&f3).unwrap();
    assert_eq!(w3.overflow_pipelines, 0);
    assert_eq!(w3.cached_pipelines, 3);
    assert_eq!(
        w3.cached_modules, 2,
        "shader 1 module evicted while its pipeline stays resident"
    );

    // Re-warming and rendering shader 1 must hit 0 module misses and 0 pipeline misses!
    let rewarm1 = mod_cap.warm_surface_shaders(&f1).unwrap();
    assert_eq!(rewarm1.compiled_modules, 0);
    assert_eq!(rewarm1.compiled_pipelines, 0);
    assert_eq!(rewarm1.cached_pipelines, 3);
    assert_eq!(rewarm1.cached_modules, 2);

    mod_cap.render(&f1).unwrap();
    let st1 = mod_cap.last_render_stats().unwrap();
    assert_eq!(st1.surface_shader_module_misses, 0);
    assert_eq!(st1.surface_shader_pipeline_misses, 0);

    // Requesting a genuinely new translucent pipeline variant for shader 1 recompiles its module + pipeline.
    let f1_blend = make_hdr_one(1, &good_a, 0.5);
    mod_cap.render(&f1_blend).unwrap();
    let st1_b = mod_cap.last_render_stats().unwrap();
    assert_eq!(st1_b.surface_shader_module_misses, 1);
    assert_eq!(st1_b.surface_shader_pipeline_misses, 1);

    // 6. FrameRenderStats serde backward compatibility (#[serde(default)]).
    let mut legacy_val = serde_json::to_value(FrameRenderStats::default()).unwrap();
    let obj = legacy_val.as_object_mut().unwrap();
    assert!(obj.remove("surface_shader_module_misses").is_some());
    assert!(obj.remove("surface_shader_pipeline_misses").is_some());
    let decoded: FrameRenderStats = serde_json::from_value(legacy_val).unwrap();
    assert_eq!(decoded.surface_shader_module_misses, 0);
    assert_eq!(decoded.surface_shader_pipeline_misses, 0);

    let mut roundtrip = decoded;
    roundtrip.surface_shader_module_misses = 2;
    roundtrip.surface_shader_pipeline_misses = 5;
    let re = serde_json::to_string(&roundtrip).unwrap();
    let decoded2: FrameRenderStats = serde_json::from_str(&re).unwrap();
    assert_eq!(decoded2.surface_shader_module_misses, 2);
    assert_eq!(decoded2.surface_shader_pipeline_misses, 5);
}

#[test]
fn surface_shader_miss_report_sorting_truncation_and_serde() {
    use super::{
        MAX_SURFACE_SHADER_MISS_DIAGNOSTICS, SurfaceShaderBlend, SurfaceShaderMissReport,
        SurfaceShaderPipelineMiss, SurfaceShaderTarget,
    };

    assert_eq!(
        MAX_SURFACE_SHADER_MISS_DIAGNOSTICS,
        MAX_SURFACE_SHADER_CACHE_PIPELINES
    );

    // Empty report must not allocate heap storage.
    let empty = SurfaceShaderMissReport::from_misses(0, Vec::new(), 64);
    assert!(empty.is_empty());
    assert!(!empty.is_truncated());
    assert_eq!(empty.pipelines.capacity(), 0);
    assert_eq!(empty.overflow_pipelines, 0);

    // Unsorted misses across multiple keys, targets, blends, skinned, reflection_cw, and sample_count.
    let m1 = SurfaceShaderPipelineMiss {
        shader_key: 7,
        shader_hash: [0x11, 0x22],
        target: SurfaceShaderTarget::Hdr,
        blend: SurfaceShaderBlend::Translucent,
        skinned: false,
        reflection_cw: true,
        sample_count: 1,
        module_compiled: false,
    };
    let m2 = SurfaceShaderPipelineMiss {
        shader_key: 2,
        shader_hash: [0xaa, 0xbb],
        target: SurfaceShaderTarget::Hdr,
        blend: SurfaceShaderBlend::Translucent,
        skinned: false,
        reflection_cw: true,
        sample_count: 1,
        module_compiled: true,
    };
    let m3 = SurfaceShaderPipelineMiss {
        shader_key: 2,
        shader_hash: [0xaa, 0xbb],
        target: SurfaceShaderTarget::Hdr,
        blend: SurfaceShaderBlend::Translucent,
        skinned: false,
        reflection_cw: false,
        sample_count: 4,
        module_compiled: true,
    };
    let m4 = SurfaceShaderPipelineMiss {
        shader_key: 2,
        shader_hash: [0xaa, 0xbb],
        target: SurfaceShaderTarget::Sdr,
        blend: SurfaceShaderBlend::TransparentTranslucent,
        skinned: true,
        reflection_cw: false,
        sample_count: 1,
        module_compiled: true,
    };

    // Full unbounded report sorts deterministically by shader_key first, then target/blend/etc.
    let full = SurfaceShaderMissReport::from_misses(1, vec![m1, m2, m3, m4], 64);
    assert!(!full.is_empty());
    assert!(!full.is_truncated());
    assert_eq!(full.module_misses, 1);
    assert_eq!(full.pipeline_misses, 4);
    assert_eq!(full.overflow_pipelines, 0);
    assert_eq!(full.pipelines, vec![m4, m3, m2, m1]);

    // Truncation keeps lexicographically smallest prefix, shrinks capacity, and preserves sum.
    let capped = SurfaceShaderMissReport::from_misses(1, vec![m1, m2, m3, m4], 2);
    assert!(capped.is_truncated());
    assert_eq!(capped.pipeline_misses, 4);
    assert_eq!(capped.overflow_pipelines, 2);
    assert_eq!(capped.pipelines.len() + capped.overflow_pipelines, 4);
    assert_eq!(capped.pipelines.capacity(), 2);
    assert_eq!(capped.pipelines, vec![m4, m3]);

    // Zero cap still preserves exact counts, zero capacity, and overflow sum.
    let zero_cap = SurfaceShaderMissReport::from_misses(1, vec![m1, m2], 0);
    assert!(zero_cap.is_truncated());
    assert!(zero_cap.pipelines.is_empty());
    assert_eq!(zero_cap.pipelines.capacity(), 0);
    assert_eq!(zero_cap.overflow_pipelines, 2);
    assert_eq!(zero_cap.pipeline_misses, 2);

    // Non-zero module_misses alone is non-empty.
    let mod_only = SurfaceShaderMissReport::from_misses(1, Vec::new(), 64);
    assert!(!mod_only.is_empty());
    assert!(!mod_only.is_truncated());
    assert_eq!(mod_only.module_misses, 1);
    assert_eq!(mod_only.pipeline_misses, 0);
    assert_eq!(mod_only.overflow_pipelines, 0);
    assert_eq!(mod_only.pipelines.capacity(), 0);

    // Lossless JSON serde round-trip with snake_case enum tags (including "opaque").
    let json = serde_json::to_string(&capped).unwrap();
    assert!(json.contains("\"sdr\""));
    assert!(json.contains("\"hdr\""));
    assert!(json.contains("\"transparent_translucent\""));
    assert!(json.contains("\"translucent\""));
    let roundtrip: SurfaceShaderMissReport = serde_json::from_str(&json).unwrap();
    assert_eq!(roundtrip, capped);
    let opaque_json = serde_json::to_string(&SurfaceShaderBlend::Opaque).unwrap();
    assert_eq!(opaque_json, "\"opaque\"");
    let opaque_back: SurfaceShaderBlend = serde_json::from_str(&opaque_json).unwrap();
    assert_eq!(opaque_back, SurfaceShaderBlend::Opaque);
}

#[test]
fn issue_332_surface_shader_miss_report_attribution_and_invariants() {
    use super::{SurfaceShaderBlend, SurfaceShaderTarget};

    // 1. Exact Issue #332 reproducer: two cubes (keys 2 and 3) + reflecting plane under HDR.
    let mut r = headless_renderer(128, 72);
    assert!(
        r.last_surface_shader_misses().is_none(),
        "before first render, last_surface_shader_misses must be None"
    );

    let make_repro_frame = || {
        let mut f = flat_scene_frame();
        f.post_fx.hdr_pipeline = true;
        f.planar_reflection = Some(PlanarReflectionConfig::new(0.0));
        let mut plane_mat = Material::matte(0.5, 0.5, 0.5, 0.4);
        plane_mat.reflection_strength = 0.5;
        f.instances.push(Instance::new(
            1,
            "plane",
            Primitive::plane(8.0, 8.0),
            Vec3::ZERO,
            plane_mat,
        ));
        for k in [2u64, 3u64] {
            let src = format!(
                "fn eval_surface(in: SurfaceInput) -> SurfaceOutput {{\n\
                 var o = surface_output_from_input(in);\n\
                 o.roughness = 0.{k};\n\
                 return o;\n\
                 }}"
            );
            f.surface_shaders
                .insert(k, SurfaceShaderData::new(src).unwrap());
            f.instances.push(Instance::new(
                k,
                "cube",
                Primitive::cube(1.0, 1.0, 1.0),
                Vec3::new(k as f32 - 2.5, 1.0, 0.0),
                Material::matte(0.6, 0.7, 0.5, 0.5).with_surface_shader(k, [[0.0; 4]; 4]),
            ));
        }
        f
    };

    let mut f = make_repro_frame();
    let hash_2 = f.surface_shaders[&2].content_hash();
    let hash_3 = f.surface_shaders[&3].content_hash();
    assert_ne!(hash_2, hash_3);

    // Pre-warming must NOT mutate last_surface_shader_misses.
    r.warm_surface_shaders(&f).unwrap();
    assert!(r.last_surface_shader_misses().is_none());

    // Frame 0: (1.0, 1.0) — warm opaque draws -> empty report, zero heap allocation.
    let _img_warm = r.render(&f).unwrap();
    let stats_0 = r.last_render_stats().unwrap();
    assert_eq!(stats_0.surface_shader_module_misses, 0);
    assert_eq!(stats_0.surface_shader_pipeline_misses, 0);
    let rep_0 = r.last_surface_shader_misses().unwrap();
    assert!(rep_0.is_empty());
    assert!(!rep_0.is_truncated());
    assert!(rep_0.pipelines.is_empty());
    assert_eq!(rep_0.pipelines.capacity(), 0);
    assert_eq!(rep_0.overflow_pipelines, 0);

    // Frame 1: (0.5, 1.0) — key 2 transitions to translucent -> main + reflection misses for key 2.
    f.instances[1].material.albedo[3] = 0.5;
    let ir_hash_before = f.ir_hash();
    let img_key2 = r.render(&f).unwrap();
    assert_eq!(
        f.ir_hash(),
        ir_hash_before,
        "diagnostics must never alter Frame::ir_hash"
    );
    let stats_1 = r.last_render_stats().unwrap().clone();
    assert_eq!(stats_1.surface_shader_module_misses, 0);
    assert_eq!(stats_1.surface_shader_pipeline_misses, 2);
    let rep_1 = r.last_surface_shader_misses().unwrap().clone();
    assert_eq!(rep_1.module_misses, 0);
    assert_eq!(rep_1.pipeline_misses, 2);
    assert_eq!(rep_1.overflow_pipelines, 0);
    assert_eq!(rep_1.pipelines.len(), 2);
    for (idx, expected_refl_cw) in [(0, false), (1, true)] {
        let m = &rep_1.pipelines[idx];
        assert_eq!(m.shader_key, 2);
        assert_eq!(m.shader_hash, hash_2);
        assert_eq!(m.target, SurfaceShaderTarget::Hdr);
        assert_eq!(m.blend, SurfaceShaderBlend::Translucent);
        assert!(!m.skinned);
        assert_eq!(m.reflection_cw, expected_refl_cw);
        assert_eq!(m.sample_count, 1);
        assert!(!m.module_compiled);
    }

    // Pixel parity against a separately pre-warmed renderer (zero visual perturbation).
    let mut prewarmed = headless_renderer(128, 72);
    prewarmed.warm_surface_shaders(&f).unwrap();
    let img_key2_warm = prewarmed.render(&f).unwrap();
    assert_eq!(
        img_key2.rgba(),
        img_key2_warm.rgba(),
        "miss attribution must produce bit-identical pixels vs pre-warmed render"
    );
    assert!(prewarmed.last_surface_shader_misses().unwrap().is_empty());

    // Rejected frame (missing shader key + invalid WGSL) must preserve rep_1 and stats_1 verbatim!
    let mut missing_key_frame = f.clone();
    missing_key_frame.instances[1].material.surface_shader = Some(999);
    assert!(r.render(&missing_key_frame).is_err());
    assert_eq!(r.last_surface_shader_misses(), Some(&rep_1));
    assert_eq!(r.last_render_stats(), Some(&stats_1));

    let mut bad_wgsl_frame = f.clone();
    bad_wgsl_frame.surface_shaders.insert(
        77,
        SurfaceShaderData::new(
            "fn eval_surface(in: SurfaceInput) -> SurfaceOutput { return does_not_exist; }",
        )
        .unwrap(),
    );
    bad_wgsl_frame.instances[1].material.surface_shader = Some(77);
    assert!(r.render(&bad_wgsl_frame).is_err());
    assert_eq!(r.last_surface_shader_misses(), Some(&rep_1));
    assert_eq!(r.last_render_stats(), Some(&stats_1));

    // Auxiliary renderer operations (including compiling brand-new cold passes and shaders!)
    // must preserve last_surface_shader_misses and last_render_stats unchanged.
    let mut cold_pass_f = f.clone();
    cold_pass_f.point_lights.push(crate::PointLight {
        position: Vec3::new(1.5, 2.0, 1.5),
        color: [1.0, 0.85, 0.6],
        intensity: 4.0,
        range: 12.0,
        casts_shadow: true,
    });
    let pw = r.warm_passes(&cold_pass_f).unwrap();
    assert!(
        !pw.is_noop(),
        "warm_passes isolation check must exercise cold built-in pass setup"
    );
    assert_eq!(r.last_surface_shader_misses(), Some(&rep_1));
    assert_eq!(r.last_render_stats(), Some(&stats_1));

    let aux_cold_shader = SurfaceShaderData::new(
        "fn eval_surface(in: SurfaceInput) -> SurfaceOutput { var o = surface_output_from_input(in); o.albedo = vec3<f32>(0.2, 0.8, 0.4); return o; }",
    )
    .unwrap();
    let mut aux_warm_f = flat_scene_frame();
    aux_warm_f.post_fx.hdr_pipeline = true;
    aux_warm_f.surface_shaders.insert(88, aux_cold_shader);
    aux_warm_f.instances.push(Instance::new(
        1,
        "aux_warm",
        Primitive::cube(0.5, 0.5, 0.5),
        Vec3::ZERO,
        Material::matte(0.5, 0.5, 0.5, 0.4).with_surface_shader(88, [[0.0; 4]; 4]),
    ));
    let aux_ws = r.warm_surface_shaders(&aux_warm_f).unwrap();
    assert_eq!(aux_ws.compiled_modules, 1);
    assert_eq!(aux_ws.compiled_pipelines, 1);
    assert_eq!(r.last_surface_shader_misses(), Some(&rep_1));
    assert_eq!(r.last_render_stats(), Some(&stats_1));

    let _ = r.pick_visible_instance(&f, 64, 36).unwrap();
    assert_eq!(r.last_surface_shader_misses(), Some(&rep_1));

    let probe_cold_shader = SurfaceShaderData::new(
        "fn eval_surface(in: SurfaceInput) -> SurfaceOutput { var o = surface_output_from_input(in); o.albedo = vec3<f32>(0.8, 0.2, 0.6); return o; }",
    )
    .unwrap();
    let mut probe_cold_f = flat_scene_frame();
    probe_cold_f.surface_shaders.insert(89, probe_cold_shader);
    probe_cold_f.instances.push(Instance::new(
        89,
        "probe_cold",
        Primitive::cube(0.4, 0.4, 0.4),
        Vec3::new(0.0, 1.0, -2.0),
        Material::matte(0.5, 0.5, 0.5, 0.4).with_surface_shader(89, [[0.0; 4]; 4]),
    ));
    let probe_spec = crate::ReflectionProbeBakeSpec::new(Vec3::new(0.0, 1.5, 0.0))
        .with_face_size(32)
        .with_probe_size(16)
        .with_mip_levels(2);
    let ss_before_probe = r.surface_shader_cache_stats();
    let _ = r.bake_reflection_probe(&probe_cold_f, &probe_spec).unwrap();
    let ss_after_probe = r.surface_shader_cache_stats();
    assert_eq!(
        ss_after_probe.2,
        ss_before_probe.2 + 1,
        "bake_reflection_probe must actually compile cold shader 89 module"
    );
    assert_eq!(
        ss_after_probe.3,
        ss_before_probe.3 + 1,
        "bake_reflection_probe must actually compile cold shader 89 pipeline"
    );
    assert_eq!(r.last_surface_shader_misses(), Some(&rep_1));
    assert_eq!(r.last_render_stats(), Some(&stats_1));

    // Frame 2: (1.0, 0.5) — key 3 transitions to translucent -> exact pair for key 3.
    f.instances[1].material.albedo[3] = 1.0;
    f.instances[2].material.albedo[3] = 0.5;
    r.render(&f).unwrap();
    let stats_2 = r.last_render_stats().unwrap();
    assert_eq!(stats_2.surface_shader_module_misses, 0);
    assert_eq!(stats_2.surface_shader_pipeline_misses, 2);
    let rep_2 = r.last_surface_shader_misses().unwrap();
    assert_ne!(rep_2.pipelines, rep_1.pipelines);
    assert_eq!(rep_2.module_misses, 0);
    assert_eq!(rep_2.pipeline_misses, 2);
    assert_eq!(rep_2.pipelines.len(), 2);
    for (idx, expected_refl_cw) in [(0, false), (1, true)] {
        let m = &rep_2.pipelines[idx];
        assert_eq!(m.shader_key, 3);
        assert_eq!(m.shader_hash, hash_3);
        assert_eq!(m.target, SurfaceShaderTarget::Hdr);
        assert_eq!(m.blend, SurfaceShaderBlend::Translucent);
        assert!(!m.skinned);
        assert_eq!(m.reflection_cw, expected_refl_cw);
        assert_eq!(m.sample_count, 1);
        assert!(!m.module_compiled);
    }

    // Frame 3: (0.5, 0.5) — both translucent variants already cached -> empty report!
    f.instances[1].material.albedo[3] = 0.5;
    r.render(&f).unwrap();
    let rep_3 = r.last_surface_shader_misses().unwrap();
    assert!(rep_3.is_empty());
    assert!(rep_3.pipelines.is_empty());
    assert_eq!(rep_3.overflow_pipelines, 0);

    // 2. Cold module compile + bounded overflow cap on live GPU path.
    let mut cap_r = headless_renderer(64, 64);
    cap_r.set_surface_shader_miss_diagnostics_cap_for_test(1);
    let mut cold_f = flat_scene_frame();
    cold_f.post_fx.hdr_pipeline = true;
    cold_f.planar_reflection = Some(PlanarReflectionConfig::new(0.0));
    let mut mirror = Material::matte(0.5, 0.5, 0.5, 0.4);
    mirror.reflection_strength = 0.5;
    cold_f.instances.push(Instance::new(
        1,
        "mirror",
        Primitive::plane(4.0, 4.0),
        Vec3::ZERO,
        mirror,
    ));
    let cold_shader = SurfaceShaderData::new(
        "fn eval_surface(in: SurfaceInput) -> SurfaceOutput { var o = surface_output_from_input(in); o.metallic = 0.8; return o; }",
    )
    .unwrap();
    let cold_hash = cold_shader.content_hash();
    cold_f.surface_shaders.insert(5, cold_shader.clone());
    cold_f.instances.push(Instance::new(
        2,
        "cold_cube",
        Primitive::cube(0.5, 0.5, 0.5),
        Vec3::new(0.0, 1.0, 0.0),
        Material::matte(0.6, 0.6, 0.6, 0.4).with_surface_shader(5, [[0.0; 4]; 4]),
    ));
    cap_r.render(&cold_f).unwrap();
    let cap_rep = cap_r.last_surface_shader_misses().unwrap();
    assert_eq!(cap_rep.module_misses, 1);
    assert_eq!(cap_rep.pipeline_misses, 2);
    assert!(cap_rep.is_truncated());
    assert_eq!(cap_rep.overflow_pipelines, 1);
    assert_eq!(cap_rep.pipelines.len(), 1);
    assert_eq!(cap_rep.pipelines.capacity(), 1);
    assert_eq!(cap_rep.pipelines[0].shader_key, 5);
    assert_eq!(cap_rep.pipelines[0].shader_hash, cold_hash);
    assert_eq!(cap_rep.pipelines[0].target, SurfaceShaderTarget::Hdr);
    assert_eq!(cap_rep.pipelines[0].blend, SurfaceShaderBlend::Opaque);
    assert!(!cap_rep.pipelines[0].skinned);
    assert!(!cap_rep.pipelines[0].reflection_cw);
    assert_eq!(cap_rep.pipelines[0].sample_count, 1);
    assert!(cap_rep.pipelines[0].module_compiled);

    // 3. Aliased content_hash across distinct shader keys must attribute the exact requesting
    //    key (both lower-than-warm and higher-than-warm!), deterministic min key when multiple
    //    aliased keys miss the same variant, AND exact cold key on evicted-module recompile.
    let mut alias_r = headless_renderer(64, 64);
    let mut alias_warm = flat_scene_frame();
    alias_warm.post_fx.hdr_pipeline = true;
    alias_warm.surface_shaders.insert(10, cold_shader.clone());
    alias_warm.instances.push(Instance::new(
        1,
        "warm_10",
        Primitive::cube(0.4, 0.4, 0.4),
        Vec3::new(-0.8, 0.0, 0.0),
        Material::matte(0.5, 0.5, 0.5, 0.4).with_surface_shader(10, [[0.0; 4]; 4]),
    ));
    alias_r.warm_surface_shaders(&alias_warm).unwrap();

    // 3a. Key 10 warm opaque first + key 2 cold translucent second -> reports shader_key == 2.
    let mut alias_f = alias_warm.clone();
    alias_f.surface_shaders.insert(2, cold_shader.clone());
    let mut m_trans_2 = Material::matte(0.5, 0.5, 0.5, 0.4).with_surface_shader(2, [[0.0; 4]; 4]);
    m_trans_2.albedo[3] = 0.5;
    alias_f.instances.push(
        Instance::new(
            2,
            "cold_2_trans",
            Primitive::cube(0.4, 0.4, 0.4),
            Vec3::new(0.8, 0.0, 0.0),
            m_trans_2,
        )
        .with_cast_shadow(false),
    );
    alias_r.render(&alias_f).unwrap();
    let alias_rep = alias_r.last_surface_shader_misses().unwrap();
    assert_eq!(alias_rep.module_misses, 0);
    assert_eq!(alias_rep.pipeline_misses, 1);
    assert_eq!(alias_rep.pipelines[0].shader_key, 2);
    assert_eq!(alias_rep.pipelines[0].shader_hash, cold_hash);
    assert_eq!(
        alias_rep.pipelines[0].blend,
        SurfaceShaderBlend::Translucent
    );
    assert!(!alias_rep.pipelines[0].module_compiled);

    // 3b. Reverse discriminating alias test + evicted-module recompile (P1 #1 / P1 #2):
    //     First verify non-evicted reverse alias (warm key 2 opaque, cold key 10 translucent ->
    //     shader_key == 10, NOT 2). Then evict module `cold_hash` while keeping key 2's opaque
    //     pipeline resident and verify BOTH module compile attribution AND pipeline miss report
    //     name shader_key == 10.
    let mut rev_alias_r = headless_renderer(64, 64);
    let mut warm_2_f = flat_scene_frame();
    warm_2_f.post_fx.hdr_pipeline = true;
    warm_2_f.surface_shaders.insert(2, cold_shader.clone());
    warm_2_f.instances.push(Instance::new(
        1,
        "warm_2",
        Primitive::cube(0.4, 0.4, 0.4),
        Vec3::new(-0.8, 0.0, 0.0),
        Material::matte(0.5, 0.5, 0.5, 0.4).with_surface_shader(2, [[0.0; 4]; 4]),
    ));
    rev_alias_r.warm_surface_shaders(&warm_2_f).unwrap();

    let mut rev_alias_f = warm_2_f.clone();
    rev_alias_f.surface_shaders.insert(10, cold_shader.clone());
    let mut m_trans_10 = Material::matte(0.5, 0.5, 0.5, 0.4).with_surface_shader(10, [[0.0; 4]; 4]);
    m_trans_10.albedo[3] = 0.5;
    rev_alias_f.instances.push(
        Instance::new(
            2,
            "cold_10_trans",
            Primitive::cube(0.4, 0.4, 0.4),
            Vec3::new(0.8, 0.0, 0.0),
            m_trans_10,
        )
        .with_cast_shadow(false),
    );
    rev_alias_r.render(&rev_alias_f).unwrap();
    let rev_rep = rev_alias_r.last_surface_shader_misses().unwrap();
    assert_eq!(rev_rep.module_misses, 0);
    assert_eq!(rev_rep.pipeline_misses, 1);
    assert_eq!(rev_rep.pipelines[0].shader_key, 10);
    assert_eq!(rev_rep.pipelines[0].shader_hash, cold_hash);
    assert_eq!(rev_rep.pipelines[0].blend, SurfaceShaderBlend::Translucent);
    assert!(!rev_rep.pipelines[0].module_compiled);

    // Evict module `cold_hash` via an unrelated shader (cap = 1 module, 4 pipelines) while
    // keeping key 2's HDR opaque pipeline resident, then render key 2 (warm opaque) + key 10
    // (aliased hash, cold translucent).
    let mut evict_mod_r = headless_renderer(64, 64);
    evict_mod_r.set_surface_shader_cache_caps_for_test(4, 1);
    evict_mod_r.warm_surface_shaders(&warm_2_f).unwrap();
    let evictor_shader = SurfaceShaderData::new(
        "fn eval_surface(in: SurfaceInput) -> SurfaceOutput { var o = surface_output_from_input(in); o.roughness = 0.91; return o; }",
    )
    .unwrap();
    let mut evictor_f = flat_scene_frame();
    evictor_f.post_fx.hdr_pipeline = true;
    evictor_f.surface_shaders.insert(99, evictor_shader);
    evictor_f.instances.push(Instance::new(
        1,
        "evictor",
        Primitive::cube(0.4, 0.4, 0.4),
        Vec3::ZERO,
        Material::matte(0.5, 0.5, 0.5, 0.4).with_surface_shader(99, [[0.0; 4]; 4]),
    ));
    let ev_ws = evict_mod_r.warm_surface_shaders(&evictor_f).unwrap();
    assert_eq!(ev_ws.cached_modules, 1);
    assert_eq!(ev_ws.cached_pipelines, 2);

    // Key 2's opaque pipeline is STILL resident; key 10 (aliased hash) triggers module recompile
    // + translucent pipeline compile. Compiled module key MUST be 10 (not warm lower key 2).
    evict_mod_r.render(&rev_alias_f).unwrap();
    let ev_rep = evict_mod_r.last_surface_shader_misses().unwrap();
    assert_eq!(ev_rep.module_misses, 1);
    assert_eq!(ev_rep.pipeline_misses, 1);
    assert_eq!(ev_rep.pipelines[0].shader_key, 10);
    assert_eq!(ev_rep.pipelines[0].shader_hash, cold_hash);
    assert_eq!(ev_rep.pipelines[0].blend, SurfaceShaderBlend::Translucent);
    assert!(ev_rep.pipelines[0].module_compiled);
    assert_eq!(
        evict_mod_r.last_compiled_surface_module_keys(),
        &[(cold_hash, 10)],
        "evicted-module recompile must attribute to the cold requesting key 10, not warm key 2"
    );

    // 3c. When both key 10 and key 2 request the same brand-new SDR opaque variant (with 10 first),
    //     shader_key must deterministically report min(10, 2) == 2 regardless of instance order
    //     (both on a warm module and on a brand-new cold module!).
    let mut alias_sdr = flat_scene_frame();
    alias_sdr.surface_shaders.insert(10, cold_shader.clone());
    alias_sdr.surface_shaders.insert(2, cold_shader.clone());
    alias_sdr.instances.push(Instance::new(
        1,
        "alias_10_first",
        Primitive::cube(0.4, 0.4, 0.4),
        Vec3::new(-0.8, 0.0, 0.0),
        Material::matte(0.5, 0.5, 0.5, 0.4).with_surface_shader(10, [[0.0; 4]; 4]),
    ));
    alias_sdr.instances.push(Instance::new(
        2,
        "alias_2_second",
        Primitive::cube(0.4, 0.4, 0.4),
        Vec3::new(0.8, 0.0, 0.0),
        Material::matte(0.5, 0.5, 0.5, 0.4).with_surface_shader(2, [[0.0; 4]; 4]),
    ));
    alias_r.render(&alias_sdr).unwrap();
    let alias_sdr_rep = alias_r.last_surface_shader_misses().unwrap();
    assert_eq!(alias_sdr_rep.module_misses, 0);
    assert_eq!(alias_sdr_rep.pipeline_misses, 1);
    assert_eq!(alias_sdr_rep.pipelines[0].shader_key, 2);
    assert_eq!(alias_sdr_rep.pipelines[0].target, SurfaceShaderTarget::Sdr);
    assert_eq!(alias_sdr_rep.pipelines[0].blend, SurfaceShaderBlend::Opaque);
    assert!(!alias_sdr_rep.pipelines[0].module_compiled);

    let mut cold_alias_r = headless_renderer(64, 64);
    cold_alias_r.render(&alias_sdr).unwrap();
    let cold_alias_rep = cold_alias_r.last_surface_shader_misses().unwrap();
    assert_eq!(cold_alias_rep.module_misses, 1);
    assert_eq!(cold_alias_rep.pipeline_misses, 1);
    assert_eq!(cold_alias_rep.pipelines[0].shader_key, 2);
    assert!(cold_alias_rep.pipelines[0].module_compiled);
    assert_eq!(
        cold_alias_r.last_compiled_surface_module_keys(),
        &[(cold_hash, 2)]
    );

    // 4. SDR + TransparentTranslucent + skinned + 4x MSAA (when supported) variant fields.
    let mut var_r = headless_renderer(64, 64);
    let mut var_f = flat_scene_frame();
    var_f.environment.transparent_background = true;
    var_f.surface_shaders.insert(42, cold_shader.clone());
    let cube_mesh = build_cube(Vec3::splat(0.4));
    let infs = vec![SkinInfluence::rigid(0); cube_mesh.vertices.len()];
    var_f.custom_meshes.insert("skinned_cube".into(), cube_mesh);
    var_f
        .skin_influences
        .insert("skinned_cube".into(), SkinInfluenceData::new(infs).unwrap());
    var_f.skin_palettes.insert(
        1,
        SkinPaletteData::new(vec![Mat4::IDENTITY.to_cols_array()]).unwrap(),
    );
    let mut tbg_mat = Material::matte(0.5, 0.6, 0.7, 0.4).with_surface_shader(42, [[0.0; 4]; 4]);
    tbg_mat.albedo[3] = 0.5;
    var_f.instances.push(
        Instance::new(
            1,
            "skinned_tbg",
            Primitive::Custom("skinned_cube".into()),
            Vec3::ZERO,
            tbg_mat,
        )
        .with_skin_palette(1)
        .with_cast_shadow(false),
    );
    var_r.render(&var_f).unwrap();
    let var_rep = var_r.last_surface_shader_misses().unwrap();
    assert_eq!(var_rep.module_misses, 1);
    assert_eq!(var_rep.pipeline_misses, 1);
    let vm = &var_rep.pipelines[0];
    assert_eq!(vm.shader_key, 42);
    assert_eq!(vm.target, SurfaceShaderTarget::Sdr);
    assert_eq!(vm.blend, SurfaceShaderBlend::TransparentTranslucent);
    assert!(vm.skinned);
    assert!(!vm.reflection_cw);
    assert_eq!(vm.sample_count, 1);
    assert!(vm.module_compiled);

    if var_r.msaa_4x_supported(true) {
        let mut msaa_f = flat_scene_frame();
        msaa_f.post_fx.hdr_pipeline = true;
        msaa_f.post_fx.msaa_samples = 4;
        msaa_f.planar_reflection = Some(PlanarReflectionConfig::new(0.0));
        let mut floor_m = Material::matte(0.5, 0.5, 0.5, 0.4);
        floor_m.reflection_strength = 0.5;
        msaa_f.instances.push(Instance::new(
            1,
            "floor",
            Primitive::plane(4.0, 4.0),
            Vec3::ZERO,
            floor_m,
        ));
        msaa_f.surface_shaders.insert(42, cold_shader.clone());
        msaa_f.instances.push(Instance::new(
            2,
            "msaa_cube",
            Primitive::cube(0.5, 0.5, 0.5),
            Vec3::new(0.0, 1.0, 0.0),
            Material::matte(0.5, 0.5, 0.5, 0.4).with_surface_shader(42, [[0.0; 4]; 4]),
        ));
        var_r.render(&msaa_f).unwrap();
        let msaa_rep = var_r.last_surface_shader_misses().unwrap();
        assert_eq!(msaa_rep.module_misses, 0, "module 42 already resident");
        assert_eq!(msaa_rep.pipeline_misses, 2);
        for (idx, expected_refl_cw, expected_samples) in [(0, false, 4u32), (1, true, 1u32)] {
            let m = &msaa_rep.pipelines[idx];
            assert_eq!(m.shader_key, 42);
            assert_eq!(m.shader_hash, cold_hash);
            assert_eq!(m.target, SurfaceShaderTarget::Hdr);
            assert_eq!(m.blend, SurfaceShaderBlend::Opaque);
            assert!(!m.skinned);
            assert_eq!(m.reflection_cw, expected_refl_cw);
            assert_eq!(m.sample_count, expected_samples);
            assert!(!m.module_compiled);
        }
    }

    // 5. MultiviewCapture::capture_frame populates last_surface_shader_misses cleanly.
    let mut mv_r = headless_renderer(64, 64);
    let mut mv_f = flat_scene_frame();
    mv_f.surface_shaders.insert(9, cold_shader);
    mv_f.instances.push(Instance::new(
        1,
        "mv_cube",
        Primitive::cube(0.5, 0.5, 0.5),
        Vec3::ZERO,
        Material::matte(0.5, 0.5, 0.5, 0.4).with_surface_shader(9, [[0.0; 4]; 4]),
    ));
    let mv_cfg = crate::MultiviewConfig {
        selection: crate::InstanceSelection::Ids(vec![1]),
        isolate: false,
        views: vec![crate::ViewSpec {
            name: "front".into(),
            camera: crate::ViewCamera::Absolute(mv_f.camera.clone()),
        }],
        max_ticks: 1,
        width: 64,
        height: 64,
        cols: 1,
        pad: 0,
    };
    let mut cap = crate::MultiviewCapture::new(mv_cfg).unwrap();
    cap.capture_frame(&mut mv_r, &mv_f).unwrap();
    let mv_rep = mv_r.last_surface_shader_misses().unwrap();
    assert_eq!(mv_rep.module_misses, 1);
    assert_eq!(mv_rep.pipeline_misses, 1);
    assert_eq!(mv_rep.pipelines[0].shader_key, 9);
    assert_eq!(mv_rep.pipelines[0].target, SurfaceShaderTarget::Sdr);
    assert_eq!(mv_rep.pipelines[0].blend, SurfaceShaderBlend::Opaque);
    assert!(mv_rep.pipelines[0].module_compiled);

    // 6. render_to_view populates last_surface_shader_misses, and pre-draw_views rejections
    //    (target_config mismatch and PreparedFrame::prepare error) preserve it verbatim.
    let host_tex = mv_r.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("issue-332-host-target"),
        size: wgpu::Extent3d {
            width: 64,
            height: 64,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: mv_r.target_format(),
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let host_view = host_tex.create_view(&wgpu::TextureViewDescriptor::default());
    let rtv_shader = SurfaceShaderData::new(
        "fn eval_surface(in: SurfaceInput) -> SurfaceOutput { var o = surface_output_from_input(in); o.albedo = vec3<f32>(0.4, 0.5, 0.9); return o; }",
    )
    .unwrap();
    let rtv_hash = rtv_shader.content_hash();
    let mut rtv_f = flat_scene_frame();
    rtv_f.surface_shaders.insert(17, rtv_shader);
    rtv_f.instances.push(Instance::new(
        1,
        "rtv_cube",
        Primitive::cube(0.5, 0.5, 0.5),
        Vec3::ZERO,
        Material::matte(0.5, 0.5, 0.5, 0.4).with_surface_shader(17, [[0.0; 4]; 4]),
    ));
    mv_r.render_to_view(&rtv_f, &host_view, 64, 64).unwrap();
    let rtv_rep = mv_r.last_surface_shader_misses().unwrap().clone();
    assert_eq!(rtv_rep.module_misses, 1);
    assert_eq!(rtv_rep.pipeline_misses, 1);
    assert_eq!(rtv_rep.pipelines[0].shader_key, 17);
    assert_eq!(rtv_rep.pipelines[0].shader_hash, rtv_hash);
    assert_eq!(rtv_rep.pipelines[0].target, SurfaceShaderTarget::Sdr);
    assert_eq!(rtv_rep.pipelines[0].blend, SurfaceShaderBlend::Opaque);
    assert!(rtv_rep.pipelines[0].module_compiled);

    // Rejected in target_config (dimension mismatch before draw_views): must preserve rtv_rep.
    assert!(mv_r.render_to_view(&rtv_f, &host_view, 32, 32).is_err());
    assert_eq!(mv_r.last_surface_shader_misses(), Some(&rtv_rep));

    // Rejected in PreparedFrame::prepare (NaN albedo before draw_views): must preserve rtv_rep.
    let mut invalid_f = rtv_f.clone();
    invalid_f.instances[0].material.albedo[0] = f32::NAN;
    assert!(mv_r.render_to_view(&invalid_f, &host_view, 64, 64).is_err());
    assert_eq!(mv_r.last_surface_shader_misses(), Some(&rtv_rep));
}
