use super::*;
use crate::SkinInfluence;
use crate::image::RenderedImage;
use crate::ir::{
    Camera, DirectionalLight, Environment, Frame, Instance, MAX_TRANSMISSION_ATTENUATION_DISTANCE,
    MIN_TRANSMISSION_ATTENUATION_DISTANCE, Material, PlanarReflectionConfig, PostFxConfig,
    Primitive, ReflectionProbeBakeSpec, ReflectionProbeConfig, SkinInfluenceData, SkinPaletteData,
    TonemapMode, TransmissionConfig,
};
use crate::multiview::{
    InstanceSelection, MultiviewCapture, MultiviewConfig, ViewCamera, ViewSpec,
};
use crate::surface_shader::SurfaceShaderData;
use scrim_core::glam::{Mat4, Vec3};

fn new_test_renderer(width: u32, height: u32) -> Renderer {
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
    .expect("renderer init")
}

/// Exact Issue #168 minimal probe fixture (640×360, HDR + AgX, black environment,
/// zero direct/ambient lighting, background card at z = 0 RGB 0.005, left-half card
/// at z = 0.08 RGB 1.0 ending at x = 0, black alpha 0.34 box at z = 0.176 with
/// `eval_surface` writing `normal_offset = vec3f(params[0].x, 0, 0)`).
fn issue_168_red_card_frame(
    normal_x_slope: f32,
    transmission: Option<TransmissionConfig>,
) -> Frame {
    let mut frame = Frame {
        camera: Camera {
            eye: Vec3::new(0.0, 0.0, 0.55),
            target: Vec3::ZERO,
            up: Vec3::Y,
            fov_y_deg: 40.0,
            near: 0.01,
            far: 10.0,
        },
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
        post_fx: PostFxConfig {
            hdr_pipeline: true,
            tonemap: TonemapMode::AgX,
            ..PostFxConfig::default()
        },
        ..Frame::default()
    };

    // Card 1: full-screen dark backdrop at z = 0 (linear RGB 0.005).
    frame.instances.push(Instance::new(
        1,
        "bg_card",
        Primitive::Cube {
            half_extents: Vec3::new(1.0, 1.0, 0.001),
        },
        Vec3::new(0.0, 0.0, -0.001),
        Material::emissive(0.005, 0.005, 0.005, 1.0),
    ));

    // Card 2: left-half bright red card at z = 0.08 ending cleanly at x = 0 (linear RGB 1.0, 0, 0).
    frame.instances.push(Instance::new(
        2,
        "left_red_card",
        Primitive::Cube {
            half_extents: Vec3::new(0.5, 1.0, 0.001),
        },
        Vec3::new(-0.5, 0.0, 0.08),
        Material::emissive(1.0, 0.0, 0.0, 1.0),
    ));

    // Optional sheet: black alpha 0.34 box at z = 0.176 with Issue #168 SurfaceShader.
    if let Some(trans) = transmission {
        let shader = SurfaceShaderData::new(
            r#"
fn eval_surface(in: SurfaceInput) -> SurfaceOutput {
    var o = surface_output_from_input(in);
    o.normal_offset = vec3f(in.params[0].x, 0.0, 0.0);
    return o;
}
"#,
        )
        .expect("valid Issue #168 surface shader");
        frame.surface_shaders.insert(1, shader);

        let mut sheet_mat = Material::matte(0.0, 0.0, 0.0, 0.1);
        sheet_mat.albedo[3] = 0.34;
        sheet_mat.surface_shader = Some(1);
        sheet_mat.surface_params[0][0] = normal_x_slope;
        sheet_mat.transmission = trans;
        frame.instances.push(Instance::new(
            3,
            "water_sheet",
            Primitive::Cube {
                half_extents: Vec3::new(0.175, 0.104, 0.001),
            },
            Vec3::new(0.0, 0.0, 0.176),
            sheet_mat,
        ));
    }
    frame
}

fn measure_row_180_edge(img: &RenderedImage) -> (u8, u8, u32) {
    let y = 180u32;
    let red_left = img.pixel(220, y).unwrap()[0];
    let red_right = img.pixel(419, y).unwrap()[0];
    let mid = ((u16::from(red_left) + u16::from(red_right)) / 2) as u8;
    let mut edge = 419u32;
    for x in 220..=419 {
        if img.pixel(x, y).unwrap()[0] < mid {
            edge = x;
            break;
        }
    }
    (red_left, red_right, edge)
}

#[test]
fn issue_168_red_card_fixture_bends_opposite_slopes_and_pins_zero_thickness_or_unit_ior() {
    let mut renderer = new_test_renderer(640, 360);

    // 1. Baseline without transmission: edge stays pinned at x = 320 for all slopes, zero copies/passes.
    let mut default_zero_img = None;
    for slope in [0.0_f32, -0.8, 0.8] {
        let f = issue_168_red_card_frame(slope, Some(TransmissionConfig::DEFAULT));
        let img = renderer.render(&f).expect("render legacy baseline");
        let stats = renderer.last_render_stats().expect("stats present");
        assert_eq!(stats.refraction_passes, 0);
        assert!(
            !renderer.hdr.as_ref().unwrap().has_refraction_targets(),
            "non-refractive frames must not allocate refraction snapshot targets"
        );
        let tele = renderer.frame_rendering_telemetry(&f);
        assert!(!tele.refraction_active);
        assert_eq!(tele.refractive_instances, 0);
        assert_eq!(tele.refraction_fallback_reason, None);
        let (rl, rr, edge) = measure_row_180_edge(&img);
        assert!(rl > 120 && rr < 30, "unexpected contrast: rl={rl} rr={rr}");
        assert!(
            (319..=321).contains(&edge),
            "baseline edge drifted for slope={slope}: edge={edge}"
        );
        if slope == 0.0 {
            default_zero_img = Some(img);
        }
    }

    // 1b. Inactive (`factor == 0.0`) with non-default ior/thickness/tint must STILL allocate
    //     zero refraction targets, run zero refraction passes, report inactive telemetry, and
    //     produce bit-identical pixels to TransmissionConfig::DEFAULT.
    let inactive_custom =
        TransmissionConfig::new(0.0, 1.333, 0.25).with_attenuation_color([0.5, 0.8, 1.0]);
    let f_inactive = issue_168_red_card_frame(0.0, Some(inactive_custom));
    let tele_inactive = renderer.frame_rendering_telemetry(&f_inactive);
    assert!(!tele_inactive.refraction_active);
    assert_eq!(tele_inactive.refractive_instances, 0);
    assert_eq!(tele_inactive.refraction_fallback_reason, None);
    let img_inactive = renderer
        .render(&f_inactive)
        .expect("render factor=0 non-default transmission");
    assert_eq!(renderer.last_render_stats().unwrap().refraction_passes, 0);
    assert!(
        !renderer.hdr.as_ref().unwrap().has_refraction_targets(),
        "factor == 0.0 with custom ior/thickness must not allocate refraction snapshot targets"
    );
    assert_eq!(
        img_inactive.rgba(),
        default_zero_img.unwrap().rgba(),
        "factor == 0.0 with custom ior/thickness must render bit-identically to DEFAULT"
    );

    // 2. Active transmission (IOR 1.5, thickness 0.15): opposite slopes shift edge in opposite directions.
    let trans = TransmissionConfig::new(1.0, 1.5, 0.15);
    let f_zero = issue_168_red_card_frame(0.0, Some(trans));
    let f_neg = issue_168_red_card_frame(-0.8, Some(trans));
    let f_pos = issue_168_red_card_frame(0.8, Some(trans));

    let tele = renderer.frame_rendering_telemetry(&f_pos);
    assert!(tele.refraction_active);
    assert_eq!(tele.refractive_instances, 1);
    assert_eq!(tele.refraction_fallback_reason, None);

    let img_zero = renderer.render(&f_zero).expect("render slope 0");
    assert_eq!(renderer.last_render_stats().unwrap().refraction_passes, 1);
    let img_neg = renderer.render(&f_neg).expect("render slope -0.8");
    assert_eq!(renderer.last_render_stats().unwrap().refraction_passes, 1);
    let img_pos = renderer.render(&f_pos).expect("render slope +0.8");
    assert_eq!(renderer.last_render_stats().unwrap().refraction_passes, 1);

    let (rl0, rr0, edge0) = measure_row_180_edge(&img_zero);
    let (rln, rrn, edge_neg) = measure_row_180_edge(&img_neg);
    let (rlp, rrp, edge_pos) = measure_row_180_edge(&img_pos);

    assert!(
        rl0 > 150 && rr0 < 30 && rln > 150 && rrn < 30 && rlp > 150 && rrp < 30,
        "high contrast must survive refraction without ghosting: 0=({rl0},{rr0}) neg=({rln},{rrn}) pos=({rlp},{rrp})"
    );
    assert!(
        (319..=321).contains(&edge0),
        "flat normal must pin edge near 320, got {edge0}"
    );
    assert!(
        edge_neg + 10 <= edge0,
        "negative slope (-0.8) must shift red edge strictly left: edge_neg={edge_neg}, edge0={edge0}"
    );
    assert!(
        edge_pos >= edge0 + 10,
        "positive slope (+0.8) must shift red edge strictly right: edge_pos={edge_pos}, edge0={edge0}"
    );
    let shift_left = edge0 - edge_neg;
    let shift_right = edge_pos - edge0;
    assert!(
        shift_left.abs_diff(shift_right) <= 4,
        "opposite slopes must bend symmetrically: shift_left={shift_left}, shift_right={shift_right}"
    );

    // 3. Zero thickness pins edge at 320 even under steep +/-0.8 normal slopes.
    for slope in [-0.8_f32, 0.8] {
        let f = issue_168_red_card_frame(slope, Some(TransmissionConfig::new(1.0, 1.5, 0.0)));
        let img = renderer.render(&f).expect("render zero thickness");
        let (_, _, edge) = measure_row_180_edge(&img);
        assert!(
            (319..=321).contains(&edge),
            "thickness=0 must pin edge near 320 for slope={slope}, got {edge}"
        );
    }

    // 4. Unit IOR (1.0) pins edge at 320 even with non-zero thickness and steep normal slopes.
    for slope in [-0.8_f32, 0.8] {
        let f = issue_168_red_card_frame(slope, Some(TransmissionConfig::new(1.0, 1.0, 0.15)));
        let img = renderer.render(&f).expect("render unit IOR");
        let (_, _, edge) = measure_row_180_edge(&img);
        assert!(
            (319..=321).contains(&edge),
            "ior=1.0 must pin edge near 320 for slope={slope}, got {edge}"
        );
    }

    // 5. Attenuation tint absorbs red inside the sheet while leaving background outside untouched.
    let tinted = TransmissionConfig::new(1.0, 1.5, 0.0).with_attenuation_color([0.25, 1.0, 1.0]);
    let f_tint = issue_168_red_card_frame(0.0, Some(tinted));
    let img_tint = renderer.render(&f_tint).expect("render tinted glass");
    let inside_red = img_tint.pixel(260, 180).unwrap()[0];
    let outside_red = img_tint.pixel(60, 180).unwrap()[0];
    assert!(
        outside_red > 150 && inside_red + 40 < outside_red,
        "attenuation_color=[0.25,1,1] must darken red inside sheet: inside={inside_red}, outside={outside_red}"
    );

    // 6. Zero-alpha feathered regions remain 100% invisible (zero refraction/tint pop),
    //    and mid-feather alpha in (0, 0.05) transitions smoothly and monotonically.
    let mut zero_alpha = issue_168_red_card_frame(0.8, Some(tinted));
    zero_alpha.instances[2].material.albedo[3] = 0.0;
    let img_zero_alpha = renderer.render(&zero_alpha).expect("render zero alpha");
    let img_no_sheet = renderer
        .render(&issue_168_red_card_frame(0.0, None))
        .expect("render bare cards");
    assert_eq!(
        img_zero_alpha.rgba(),
        img_no_sheet.rgba(),
        "alpha=0 transmissive sheet must stay completely invisible"
    );

    let dark_tint = TransmissionConfig::new(1.0, 1.5, 0.0).with_attenuation_color([0.08, 1.0, 1.0]);
    let mut f_mid_alpha = issue_168_red_card_frame(0.0, Some(dark_tint));
    f_mid_alpha.instances[2].material.albedo[3] = 0.025;
    let mut f_full_alpha = issue_168_red_card_frame(0.0, Some(dark_tint));
    f_full_alpha.instances[2].material.albedo[3] = 0.34;
    let r_zero_a = img_no_sheet.pixel(260, 180).unwrap()[0];
    let r_mid_a = renderer
        .render(&f_mid_alpha)
        .expect("render mid-feather alpha")
        .pixel(260, 180)
        .unwrap()[0];
    let r_full_a = renderer
        .render(&f_full_alpha)
        .expect("render full-coverage alpha")
        .pixel(260, 180)
        .unwrap()[0];
    assert!(
        r_zero_a > r_mid_a + 15 && r_mid_a > r_full_a + 15,
        "feathered alpha in (0, 0.05) must ramp monotonically: alpha0={r_zero_a}, alpha0.025={r_mid_a}, alpha0.34={r_full_a}"
    );

    // 6b. Pure metallic (`metallic = 1.0`) with sub-1.0 alpha (`0.34`) and `transmission.factor = 1.0`
    //     must transmit ZERO refracted background (`trans_atten == 0`, no `(1 - alpha)` leak).
    let mut f_metal = issue_168_red_card_frame(0.0, Some(TransmissionConfig::new(1.0, 1.5, 0.15)));
    f_metal.instances[2].material.metallic = 1.0;
    let img_metal = renderer.render(&f_metal).expect("render metallic sheet");
    let metal_red = img_metal.pixel(260, 180).unwrap()[0];
    assert!(
        metal_red <= 10,
        "metallic=1.0 with alpha=0.34 must transmit zero refracted red, got r={metal_red}"
    );

    // 6c. Grazing-angle dielectric Fresnel attenuation on sub-1.0 alpha (`0.34`, `factor = 1.0`,
    //     `ior = 1.5`, `thickness = 0.0`): true grazing normal (`n_dot_v ~ 0.02`, Fresnel ~ 0.90)
    //     strongly attenuates transmitted red with zero `(1 - alpha)` leak.
    let clear_flat = TransmissionConfig::new(1.0, 1.5, 0.0);
    let r_normal_inc = renderer
        .render(&issue_168_red_card_frame(0.0, Some(clear_flat)))
        .expect("render normal incidence")
        .pixel(260, 180)
        .unwrap()[0];
    let mut f_grazing = issue_168_red_card_frame(0.0, Some(clear_flat));
    f_grazing.surface_shaders.insert(
        2,
        SurfaceShaderData::new(
            r#"
fn eval_surface(in: SurfaceInput) -> SurfaceOutput {
    var o = surface_output_from_input(in);
    o.normal_offset = vec3f(0.0, 4.0, -0.95);
    return o;
}
"#,
        )
        .expect("valid grazing shader"),
    );
    f_grazing.instances[2].material.surface_shader = Some(2);
    let r_grazing_inc = renderer
        .render(&f_grazing)
        .expect("render grazing incidence")
        .pixel(260, 180)
        .unwrap()[0];
    assert!(
        u16::from(r_grazing_inc) + 80 < u16::from(r_normal_inc),
        "grazing Fresnel must strongly attenuate transmitted radiance on alpha=0.34: normal={r_normal_inc}, grazing={r_grazing_inc}"
    );

    // 7. Device-only capability probe (`Renderer::from_device` path) also detects refraction support.
    let dev_caps = post_fx::HdrCaps::from_device(&renderer.device);
    assert!(
        dev_caps.refraction_supported(),
        "guaranteed WebGPU Rgba16Float + Depth32Float features must support refraction on from_device"
    );
}

#[test]
fn refraction_rejects_foreground_opaque_bleed_and_clamps_offscreen_uvs() {
    let mut renderer = new_test_renderer(320, 180);

    // 1. Foreground bleed rejection: dark red backdrop behind a sloped refractive sheet, with a
    //    blazing bright green opaque pillar STRICTLY IN FRONT OF the sheet right where the
    //    refracted rays would otherwise sample.
    let mut frame = Frame {
        camera: Camera {
            eye: Vec3::new(0.0, 0.0, 0.55),
            target: Vec3::ZERO,
            up: Vec3::Y,
            fov_y_deg: 40.0,
            near: 0.01,
            far: 10.0,
        },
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
        post_fx: PostFxConfig {
            hdr_pipeline: true,
            tonemap: TonemapMode::AgX,
            ..PostFxConfig::default()
        },
        ..Frame::default()
    };

    // Dark red backdrop at z = 0 (RGB [0.25, 0.0, 0.0] -> zero green).
    frame.instances.push(Instance::new(
        1,
        "bg",
        Primitive::Cube {
            half_extents: Vec3::new(1.0, 1.0, 0.001),
        },
        Vec3::new(0.0, 0.0, -0.001),
        Material::emissive(0.25, 0.0, 0.0, 1.0),
    ));

    // Refracting sheet at z = 0.15 with strong negative X slope (bends sample rays toward +X).
    let shader = SurfaceShaderData::new(
        r#"
fn eval_surface(in: SurfaceInput) -> SurfaceOutput {
    var o = surface_output_from_input(in);
    o.normal_offset = vec3f(-1.2, 0.0, 0.0);
    return o;
}
"#,
    )
    .expect("valid shader");
    frame.surface_shaders.insert(1, shader);

    let mut sheet_mat = Material::matte(0.0, 0.0, 0.0, 0.1);
    sheet_mat.albedo[3] = 0.5;
    sheet_mat.surface_shader = Some(1);
    sheet_mat.transmission = TransmissionConfig::new(1.0, 1.8, 0.25);
    frame.instances.push(Instance::new(
        2,
        "sheet",
        Primitive::Cube {
            half_extents: Vec3::new(0.18, 0.12, 0.001),
        },
        Vec3::new(0.0, 0.0, 0.15),
        sheet_mat,
    ));

    // Bright green opaque foreground blocker STRICTLY IN FRONT OF the sheet (z = 0.30, x in [0.01, 0.07]).
    // Rays from sheet pixels just to the left of x = 0.01 bend right into the blocker's screen region!
    frame.instances.push(Instance::new(
        3,
        "fg_green_pillar",
        Primitive::Cube {
            half_extents: Vec3::new(0.03, 0.2, 0.01),
        },
        Vec3::new(0.04, 0.0, 0.30),
        Material::emissive(0.0, 1.0, 0.0, 10.0),
    ));

    let img = renderer
        .render(&frame)
        .expect("render foreground bleed test");
    let row = 90u32;
    // Locate the foreground green pillar on row 90 (non-vacuous check: pillar MUST be visible).
    let pillar_cols: Vec<u32> = (0..320)
        .filter(|&x| img.pixel(x, row).unwrap()[1] > 180)
        .collect();
    assert!(
        pillar_cols.len() >= 10,
        "foreground green pillar must be visibly rendered, got {} cols",
        pillar_cols.len()
    );
    let pillar_left = pillar_cols[0];
    // Sample 24 pixels of the refracting sheet immediately to the LEFT of the pillar
    // (where refracted rays aim directly onto the pillar!). Depth rejection MUST block all green bleed.
    let start_x = pillar_left.saturating_sub(26);
    let end_x = pillar_left.saturating_sub(2);
    assert!(end_x > start_x);
    let mut max_green_bleed = 0u8;
    let mut min_red_bg = u8::MAX;
    for x in start_x..end_x {
        let p = img.pixel(x, row).unwrap();
        max_green_bleed = max_green_bleed.max(p[1]);
        min_red_bg = min_red_bg.min(p[0]);
    }
    assert!(
        max_green_bleed <= 16,
        "foreground green pillar bled into refracting sheet (max_green_bleed={max_green_bleed}, pillar_left={pillar_left})"
    );
    assert!(
        min_red_bg >= 80,
        "refracting sheet should fall back to red background behind sheet, got min_red={min_red_bg}"
    );

    // 1b. Mid-distance shallow foreground blocker (`near = 0.05, far = 100.0`, sheet at 40.0 m,
    //     blocker ONLY 0.30 m ahead at 39.70 m — where raw NDC delta is ~9.45e-6 < 1e-5).
    //     View-space linearized depth rejection MUST block green bleed here too.
    let mut far_frame = frame.clone();
    far_frame.camera = Camera {
        eye: Vec3::new(0.0, 0.0, 40.0),
        target: Vec3::ZERO,
        up: Vec3::Y,
        fov_y_deg: 20.0,
        near: 0.05,
        far: 100.0,
    };
    far_frame.instances.clear();
    far_frame.instances.push(Instance::new(
        1,
        "far_bg",
        Primitive::Cube {
            half_extents: Vec3::new(16.0, 12.0, 0.1),
        },
        Vec3::new(0.0, 0.0, -2.0),
        Material::emissive(0.25, 0.0, 0.0, 1.0),
    ));
    let mut far_sheet_mat = sheet_mat;
    far_sheet_mat.transmission = TransmissionConfig::new(1.0, 1.8, 4.0);
    far_frame.instances.push(Instance::new(
        2,
        "far_sheet",
        Primitive::Cube {
            half_extents: Vec3::new(5.0, 3.5, 0.01),
        },
        Vec3::new(0.0, 0.0, 0.0),
        far_sheet_mat,
    ));
    far_frame.instances.push(Instance::new(
        3,
        "far_fg_green_pillar",
        Primitive::Cube {
            half_extents: Vec3::new(0.8, 4.0, 0.01),
        },
        Vec3::new(1.2, 0.0, 0.30),
        Material::emissive(0.0, 1.0, 0.0, 10.0),
    ));
    let img_far = renderer
        .render(&far_frame)
        .expect("render 40m shallow foreground bleed test");
    let far_pillar_cols: Vec<u32> = (0..320)
        .filter(|&x| img_far.pixel(x, row).unwrap()[1] > 180)
        .collect();
    assert!(
        far_pillar_cols.len() >= 8,
        "40m foreground green pillar must be visibly rendered, got {} cols",
        far_pillar_cols.len()
    );
    let far_left = far_pillar_cols[0];
    let far_start = far_left.saturating_sub(22);
    let far_end = far_left.saturating_sub(2);
    assert!(far_end > far_start);
    let mut far_max_green = 0u8;
    let mut far_min_red = u8::MAX;
    for x in far_start..far_end {
        let p = img_far.pixel(x, row).unwrap();
        far_max_green = far_max_green.max(p[1]);
        far_min_red = far_min_red.min(p[0]);
    }
    assert!(
        far_max_green <= 16,
        "40m shallow foreground blocker bled into refracting sheet (max_green={far_max_green}, pillar_left={far_left})"
    );
    assert!(
        far_min_red >= 80,
        "40m refracting sheet should fall back to red backdrop, got min_red={far_min_red}"
    );

    // 2. Off-screen UV clamping & grazing normal stability on a two-tone (red left / blue right)
    //    backdrop: clamping off the left edge MUST sample red and NEVER wrap to right-side blue.
    let mut border = frame.clone();
    border.instances.clear();
    border.instances.push(Instance::new(
        1,
        "bg_left_red",
        Primitive::Cube {
            half_extents: Vec3::new(0.5, 1.0, 0.001),
        },
        Vec3::new(-0.5, 0.0, -0.001),
        Material::emissive(0.25, 0.0, 0.0, 1.0),
    ));
    border.instances.push(Instance::new(
        4,
        "bg_right_blue",
        Primitive::Cube {
            half_extents: Vec3::new(0.5, 1.0, 0.001),
        },
        Vec3::new(0.5, 0.0, -0.001),
        Material::emissive(0.0, 0.0, 1.0, 4.0),
    ));
    border.surface_shaders.insert(
        2,
        SurfaceShaderData::new(
            r#"
fn eval_surface(in: SurfaceInput) -> SurfaceOutput {
    var o = surface_output_from_input(in);
    o.normal_offset = vec3f(3.5, 2.5, -0.95);
    return o;
}
"#,
        )
        .expect("valid steep border shader"),
    );
    let mut border_mat = sheet_mat;
    border_mat.surface_shader = Some(2);
    border_mat.transmission = TransmissionConfig::new(1.0, 2.5, 4.0);
    border.instances.push(Instance::new(
        2,
        "border_sheet",
        Primitive::Cube {
            half_extents: Vec3::new(0.18, 0.12, 0.001),
        },
        Vec3::new(-0.18, 0.08, 0.15),
        border_mat,
    ));
    let img_border = renderer
        .render(&border)
        .expect("render off-screen border refraction");
    assert_eq!(renderer.last_render_stats().unwrap().refraction_passes, 1);
    // Right side is genuinely bright blue (non-vacuous backdrop check).
    assert!(
        img_border.pixel(300, 90).unwrap()[2] > 180,
        "right backdrop must be bright blue"
    );
    // Left border pixel clamps cleanly to left red backdrop (zero wrap to blue, zero NaN/black).
    let bp = img_border.pixel(4, 4).unwrap();
    assert!(
        bp[0] >= 80 && bp[1] <= 16 && bp[2] <= 16 && bp[3] == 255,
        "border clamped refraction produced corrupted or wrapped pixel: {bp:?}"
    );
}

#[test]
fn refraction_guards_against_double_tonemapping_and_translucent_feedback() {
    let mut renderer = new_test_renderer(256, 144);

    let make_hdr_bars = |include_sheets: bool, double_sheet: bool| -> Frame {
        let mut f = Frame {
            camera: Camera {
                eye: Vec3::new(0.0, 0.0, 0.8),
                target: Vec3::ZERO,
                up: Vec3::Y,
                fov_y_deg: 45.0,
                near: 0.01,
                far: 10.0,
            },
            environment: Environment {
                sky_top: [0.0; 3],
                sky_horizon: [0.0; 3],
                ground_color: [0.0; 3],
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
        // Left bright HDR emissive bar (6.0 linear) vs right standard emissive bar (1.0 linear).
        f.instances.push(Instance::new(
            1,
            "hdr_6",
            Primitive::Cube {
                half_extents: Vec3::new(0.4, 0.5, 0.01),
            },
            Vec3::new(-0.4, 0.0, 0.0),
            Material::emissive(1.0, 0.0, 0.0, 6.0),
        ));
        f.instances.push(Instance::new(
            2,
            "hdr_1",
            Primitive::Cube {
                half_extents: Vec3::new(0.4, 0.5, 0.01),
            },
            Vec3::new(0.4, 0.0, 0.0),
            Material::emissive(1.0, 0.0, 0.0, 1.0),
        ));
        if include_sheets {
            let mut glass = Material::matte(0.0, 0.0, 0.0, 0.08);
            glass.albedo[3] = 1.0;
            // Unit IOR + zero thickness = lossless straight-through linear HDR transmission.
            glass.transmission = TransmissionConfig::new(1.0, 1.0, 0.0);
            f.instances.push(Instance::new(
                3,
                "sheet_back",
                Primitive::Cube {
                    half_extents: Vec3::new(0.6, 0.35, 0.002),
                },
                Vec3::new(0.0, 0.0, 0.18),
                glass,
            ));
            if double_sheet {
                let mut front_glass = glass;
                front_glass.transmission = TransmissionConfig::new(1.0, 1.333, 0.08)
                    .with_attenuation_color([0.35, 1.0, 1.0]);
                f.instances.push(Instance::new(
                    4,
                    "sheet_front",
                    Primitive::Cube {
                        half_extents: Vec3::new(0.22, 0.14, 0.002),
                    },
                    Vec3::new(0.0, 0.0, 0.26),
                    front_glass,
                ));
            }
        }
        f
    };

    // 1. Single-tonemap linear HDR parity check: clear IOR=1.0 sheet must NOT double-tonemap HDR 6.0.
    let img_bare = renderer
        .render(&make_hdr_bars(false, false))
        .expect("render bare HDR bars");
    assert_eq!(renderer.last_render_stats().unwrap().refraction_passes, 0);

    let img_glass = renderer
        .render(&make_hdr_bars(true, false))
        .expect("render through clear HDR glass");
    assert_eq!(renderer.last_render_stats().unwrap().refraction_passes, 1);

    let bare_hi = img_bare.pixel(64, 72).unwrap();
    let glass_hi = img_glass.pixel(64, 72).unwrap();
    let bare_lo = img_bare.pixel(192, 72).unwrap();
    let glass_lo = img_glass.pixel(192, 72).unwrap();
    assert!(
        bare_hi[0] > bare_lo[0] + 15 && glass_hi[0] > glass_lo[0] + 15,
        "HDR dynamic range must stay monotonic through glass: bare={bare_hi:?}/{bare_lo:?} glass={glass_hi:?}/{glass_lo:?}"
    );
    for ch in 0..3 {
        assert!(
            bare_hi[ch].abs_diff(glass_hi[ch]) <= 2 && bare_lo[ch].abs_diff(glass_lo[ch]) <= 2,
            "clear IOR=1.0 transmission double-tonemapped or altered HDR channel {ch}: bare_hi={bare_hi:?} glass_hi={glass_hi:?} bare_lo={bare_lo:?} glass_lo={glass_lo:?}"
        );
    }

    // 2. Overlapping refractive sheets: single opaque snapshot (no feedback loop), deterministic repeat,
    //    front sheet visibly attenuates red inside its bounds while sheet_back outside stays untouched.
    let f_double = make_hdr_bars(true, true);
    let img_d1 = renderer
        .render(&f_double)
        .expect("render overlapping refractive sheets 1");
    assert_eq!(renderer.last_render_stats().unwrap().refraction_passes, 1);
    let img_d2 = renderer
        .render(&f_double)
        .expect("render overlapping refractive sheets 2");
    assert_eq!(img_d1.rgba(), img_d2.rgba());

    let front_px = img_d1.pixel(160, 72).unwrap();
    let single_inside = img_glass.pixel(160, 72).unwrap();
    assert!(
        u16::from(front_px[0]) + 40 < u16::from(single_inside[0]),
        "front tinted refractive sheet must attenuate red over opaque snapshot: front={front_px:?}, single={single_inside:?}"
    );
    let back_only_px = img_d1.pixel(24, 72).unwrap();
    let single_outside = img_glass.pixel(24, 72).unwrap();
    assert_eq!(
        back_only_px, single_outside,
        "sheet_back outside sheet_front must match single-sheet render"
    );

    // 3. Re-rendering bare scene afterwards stays bit-exact with the pre-refraction render.
    let img_bare_after = renderer
        .render(&make_hdr_bars(false, false))
        .expect("render bare HDR bars after refraction");
    assert_eq!(renderer.last_render_stats().unwrap().refraction_passes, 0);
    assert_eq!(img_bare.rgba(), img_bare_after.rgba());
}

#[test]
fn refraction_coexists_with_planar_reflection_probe_bake_multiview_resize_and_timings() {
    let mut renderer = new_test_renderer(160, 90);
    renderer.set_timing_enabled(true);

    // Build a room with a horizontal mirror floor (y = 0), bright orange background wall,
    // and a floating refractive glass sphere at y = 0.85.
    let mut frame = Frame {
        camera: Camera {
            eye: Vec3::new(0.0, 1.1, 3.2),
            target: Vec3::new(0.0, 0.7, 0.0),
            up: Vec3::Y,
            fov_y_deg: 48.0,
            near: 0.05,
            far: 40.0,
        },
        environment: Environment {
            ambient_intensity: 0.35,
            fog_density: 0.0,
            ..Environment::default()
        },
        sun: DirectionalLight {
            intensity: 1.5,
            casts_shadow: true,
            ..DirectionalLight::default()
        },
        post_fx: PostFxConfig {
            hdr_pipeline: true,
            tonemap: TonemapMode::AgX,
            ..PostFxConfig::default()
        },
        planar_reflection: Some(PlanarReflectionConfig::new(0.0)),
        ..Frame::default()
    };

    let mut floor = Material::metal(0.85, 0.85, 0.88, 0.08);
    floor.reflection_strength = 0.9;
    frame.instances.push(Instance::new(
        1,
        "mirror_floor",
        Primitive::Cube {
            half_extents: Vec3::new(5.0, 0.05, 5.0),
        },
        Vec3::new(0.0, -0.05, 0.0),
        floor,
    ));
    frame.instances.push(Instance::new(
        2,
        "orange_wall",
        Primitive::Cube {
            half_extents: Vec3::new(2.0, 1.5, 0.1),
        },
        Vec3::new(-1.0, 1.5, -2.2),
        Material::emissive(1.0, 0.2, 0.03, 3.0),
    ));
    let mut glass = Material::matte(0.1, 0.2, 0.3, 0.08);
    glass.albedo[3] = 0.4;
    glass.transmission =
        TransmissionConfig::new(0.95, 1.45, 0.25).with_attenuation_color([0.85, 0.95, 1.0]);
    frame.instances.push(Instance::new(
        3,
        "glass_sphere",
        Primitive::Sphere {
            radius: 0.55,
            segments: 16,
            rings: 12,
        },
        Vec3::new(0.0, 0.85, 0.0),
        glass,
    ));

    // 1. Bake a reflection probe directly from the scene containing the refractive object
    //    (must succeed cleanly without recursive refraction snapshot hazards).
    let probe = renderer
        .bake_reflection_probe(
            &frame,
            &ReflectionProbeBakeSpec::new(Vec3::new(0.0, 1.0, 0.5))
                .with_face_size(32)
                .with_probe_size(16)
                .with_mip_levels(3),
        )
        .expect("bake reflection probe with refractive object");
    frame.reflection_probe = Some(ReflectionProbeConfig::new(Vec3::new(0.0, 1.0, 0.5), probe));

    // 2. Render combined planar reflection + baked probe + depth-aware refraction.
    let img_combo = renderer
        .render(&frame)
        .expect("render planar reflection + probe + refraction");
    let stats = renderer.last_render_stats().expect("stats present");
    assert_eq!(stats.reflection_passes, 1);
    assert_eq!(stats.refraction_passes, 1);
    assert_eq!(
        renderer.hdr.as_ref().unwrap().refraction_target_size(),
        Some((160, 90))
    );
    let tele = renderer.frame_rendering_telemetry(&frame);
    assert!(tele.hdr_active);
    assert!(tele.planar_reflection_active);
    assert!(tele.reflection_probe_active);
    assert!(tele.refraction_active);
    assert_eq!(tele.refractive_instances, 1);

    // Compare against the same scene with transmission disabled: pixels on the sphere must change.
    let mut no_trans = frame.clone();
    no_trans.instances[2].material.transmission = TransmissionConfig::DEFAULT;
    let img_no_trans = renderer
        .render(&no_trans)
        .expect("render without transmission");
    assert_eq!(renderer.last_render_stats().unwrap().refraction_passes, 0);
    assert_ne!(
        img_combo.rgba(),
        img_no_trans.rgba(),
        "enabling transmission on the sphere above the mirror floor must change pixels"
    );

    // 3. FrameTimingReport presence (and GPU "refraction" pass verification when timestamps exist).
    let _ = renderer.render(&frame).expect("timed refraction render");
    let timing = renderer
        .last_frame_timing()
        .expect("timing report must exist when timing enabled");
    assert!(timing.sample_count >= 1);
    if renderer.gpu_timestamps_supported() {
        let pass_names: Vec<&str> = timing
            .gpu
            .passes
            .iter()
            .map(|p| p.pass_name.as_str())
            .collect();
        assert!(
            pass_names.contains(&"refraction"),
            "expected 'refraction' pass in GPU timing report, got {pass_names:?}"
        );
    }

    // 4. Water sheet with BOTH planar reflection AND transmission on the same surface.
    let mut water_frame = frame.clone();
    water_frame.instances[2].material.reflection_strength = 0.6;
    let img_water = renderer
        .render(&water_frame)
        .expect("render dual reflection + transmission water");
    assert_eq!(renderer.last_render_stats().unwrap().refraction_passes, 1);
    assert_eq!(renderer.last_render_stats().unwrap().reflection_passes, 1);
    assert_ne!(img_water.rgba(), img_no_trans.rgba());

    // 5. Multiview culling: View 0 sees the refractive sphere, View 1 looks strictly away ->
    //    exactly 1 refraction pass across 2 views!
    let mv_cfg = MultiviewConfig {
        selection: InstanceSelection::IdRange(1..=3),
        isolate: false,
        width: 160,
        height: 90,
        cols: 2,
        pad: 2,
        max_ticks: 2,
        views: vec![
            ViewSpec {
                name: "sees_glass".into(),
                camera: ViewCamera::Absolute(frame.camera.clone()),
            },
            ViewSpec {
                name: "looks_away".into(),
                camera: ViewCamera::Absolute(Camera {
                    eye: Vec3::new(0.0, 1.1, 8.0),
                    target: Vec3::new(0.0, 1.1, 20.0),
                    up: Vec3::Y,
                    fov_y_deg: 45.0,
                    near: 0.1,
                    far: 40.0,
                }),
            },
        ],
    };
    let mut mv = MultiviewCapture::new(mv_cfg).expect("multiview config");
    mv.capture_frame(&mut renderer, &frame)
        .expect("multiview refraction capture");
    let mv_stats = renderer.last_render_stats().expect("multiview stats");
    assert_eq!(mv_stats.views, 2);
    assert_eq!(
        mv_stats.refraction_passes, 1,
        "view looking away from refractive sphere must skip Pass 1a/1b split"
    );
    let mv_out = mv.finish().expect("multiview finish");
    assert_eq!(mv_out.metadata.len(), 2);

    // 6. SDR fallback telemetry & graceful render (no error, refraction_passes == 0).
    let mut sdr = frame.clone();
    sdr.post_fx.hdr_pipeline = false;
    let sdr_tele = renderer.frame_rendering_telemetry(&sdr);
    assert!(!sdr_tele.refraction_active);
    assert_eq!(sdr_tele.refractive_instances, 1);
    assert!(
        sdr_tele
            .refraction_fallback_reason
            .as_deref()
            .is_some_and(|r| r.contains("hdr_pipeline")),
        "unexpected SDR fallback reason: {:?}",
        sdr_tele.refraction_fallback_reason
    );
    let _ = renderer.render(&sdr).expect("SDR fallback render");
    assert_eq!(renderer.last_render_stats().unwrap().refraction_passes, 0);

    // Synthetic HdrCaps without depth copy reports exact fallback reason.
    let no_depth_copy = post_fx::HdrCaps {
        supported: true,
        filterable_hdr: true,
        copy_src_hdr: true,
        copy_src_depth: false,
        reason: "",
    };
    let msaa_supported = msaa::MsaaCaps {
        hdr_supported: true,
        hdr_reason: "",
        sdr_supported: true,
        sdr_reason: "",
    };
    let cap_tele = compute_frame_rendering_telemetry(
        "Vulkan",
        no_depth_copy,
        msaa_supported,
        2048,
        160,
        90,
        &frame,
    );
    assert!(!cap_tele.refraction_active);
    assert!(cap_tele.refraction_fallback_reason.is_some());

    // 7. Resize lifecycle via render_to_view: allocates at new size and releases on resize without refraction.
    let target_tex = renderer.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("refraction-resize-target"),
        size: wgpu::Extent3d {
            width: 240,
            height: 135,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: renderer.target_format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let target_view = target_tex.create_view(&wgpu::TextureViewDescriptor::default());
    renderer
        .render_to_view(&frame, &target_view, 240, 135)
        .expect("render_to_view resized refraction");
    assert_eq!(
        renderer.hdr.as_ref().unwrap().refraction_target_size(),
        Some((240, 135))
    );
    assert_eq!(renderer.last_render_stats().unwrap().refraction_passes, 1);

    // Render back at 160×90 without transmission -> refraction targets cleared on resize.
    let _ = renderer
        .render(&no_trans)
        .expect("render back at 160x90 without transmission");
    assert!(
        !renderer.hdr.as_ref().unwrap().has_refraction_targets(),
        "refraction targets must clear on resize when no refractive instances are present"
    );
}

#[test]
fn refraction_dual_planar_water_non_refractive_fallback_skinning_and_fog() {
    let mut renderer = new_test_renderer(160, 90);

    // A. Horizontal water plane at y = 0.0 combining planar reflection (blue ceiling above)
    //    AND depth-aware refraction (red submerged floor below) on alpha = 0.34, factor = 1.0.
    let mut water_base = Frame {
        camera: Camera {
            eye: Vec3::new(0.0, 1.4, 3.0),
            target: Vec3::new(0.0, 0.0, 0.0),
            up: Vec3::Y,
            fov_y_deg: 45.0,
            near: 0.05,
            far: 40.0,
        },
        environment: Environment {
            sky_top: [0.0; 3],
            sky_horizon: [0.0; 3],
            ground_color: [0.0; 3],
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
    water_base.instances.push(Instance::new(
        1,
        "blue_ceiling_panel",
        Primitive::Cube {
            half_extents: Vec3::new(5.0, 2.5, 0.1),
        },
        Vec3::new(0.0, 1.8, -3.0),
        Material::emissive(0.0, 0.25, 1.0, 4.0),
    ));
    water_base.instances.push(Instance::new(
        2,
        "red_pool_floor",
        Primitive::Cube {
            half_extents: Vec3::new(5.0, 0.05, 5.0),
        },
        Vec3::new(0.0, -0.65, 0.0),
        Material::emissive(1.0, 0.0, 0.0, 2.0),
    ));
    let mut water_mat = Material::matte(0.0, 0.0, 0.0, 0.04);
    water_mat.albedo[3] = 0.34;
    water_mat.transmission = TransmissionConfig::new(1.0, 1.333, 0.15);
    water_base.instances.push(Instance::new(
        3,
        "water_plane",
        Primitive::Cube {
            half_extents: Vec3::new(3.0, 0.005, 3.0),
        },
        Vec3::new(0.0, -0.005, 0.0),
        water_mat,
    ));

    let img_refr_only = renderer
        .render(&water_base)
        .expect("render horizontal refraction-only water");
    assert_eq!(renderer.last_render_stats().unwrap().refraction_passes, 1);
    assert_eq!(renderer.last_render_stats().unwrap().reflection_passes, 0);

    let mut water_dual = water_base.clone();
    water_dual.planar_reflection = Some(PlanarReflectionConfig::new(0.0));
    water_dual.instances[2].material.reflection_strength = 0.75;
    let img_dual = renderer
        .render(&water_dual)
        .expect("render horizontal dual planar-reflection + refraction water");
    assert_eq!(renderer.last_render_stats().unwrap().refraction_passes, 1);
    assert_eq!(renderer.last_render_stats().unwrap().reflection_passes, 1);
    assert_ne!(img_dual.rgba(), img_refr_only.rgba());

    let p_refr = img_refr_only.pixel(80, 45).unwrap();
    let p_dual = img_dual.pixel(80, 45).unwrap();
    assert!(
        p_dual[2] > p_refr[2].saturating_add(40),
        "dual water must show blue planar reflection above y=0: dual={p_dual:?}, refr_only={p_refr:?}"
    );
    assert!(
        p_dual[0] > 60 && p_dual[0] < p_refr[0],
        "dual water must conserve energy between planar reflection and refracted red floor: dual={p_dual:?}, refr_only={p_refr:?}"
    );

    // B. Non-refractive fallback transparency for `albedo[3] == 1.0, factor = 1.0` clear glass
    //    across SDR mode, `bake_reflection_probe`, and Pass 0r planar reflections.
    let mut glass_scene = Frame {
        camera: Camera {
            eye: Vec3::new(0.0, 0.5, 1.2),
            target: Vec3::new(0.0, 0.5, 0.0),
            up: Vec3::Y,
            fov_y_deg: 45.0,
            near: 0.05,
            far: 20.0,
        },
        environment: Environment {
            sky_top: [0.0; 3],
            sky_horizon: [0.0; 3],
            ground_color: [0.0; 3],
            ambient_intensity: 0.0,
            fog_density: 0.0,
            ..Environment::default()
        },
        sun: DirectionalLight {
            intensity: 1.5,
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
    glass_scene.instances.push(Instance::new(
        1,
        "red_backdrop",
        Primitive::Cube {
            half_extents: Vec3::new(2.0, 2.0, 0.05),
        },
        Vec3::new(0.0, 0.5, -0.5),
        Material::emissive(1.0, 0.0, 0.0, 2.5),
    ));
    let mut clear_alpha1 = Material::matte(0.8, 0.8, 0.8, 0.08);
    clear_alpha1.albedo[3] = 1.0;
    clear_alpha1.transmission = TransmissionConfig::new(1.0, 1.5, 0.1);
    glass_scene.instances.push(Instance::new(
        2,
        "alpha1_glass",
        Primitive::Cube {
            half_extents: Vec3::new(1.0, 1.0, 0.005),
        },
        Vec3::new(0.0, 0.5, 0.2),
        clear_alpha1,
    ));

    // B1. SDR fallback renders alpha=1.0 clear glass transparently instead of an opaque slab.
    let mut sdr_glass = glass_scene.clone();
    sdr_glass.post_fx.hdr_pipeline = false;
    let img_sdr_glass = renderer
        .render(&sdr_glass)
        .expect("render alpha=1.0 glass in SDR");
    assert_eq!(renderer.last_render_stats().unwrap().refraction_passes, 0);
    let sdr_px = img_sdr_glass.pixel(80, 45).unwrap();
    assert!(
        sdr_px[0] > 150 && sdr_px[1] < 55 && sdr_px[2] < 55,
        "SDR fallback must keep alpha=1.0 transmissive glass clear over red wall, got {sdr_px:?}"
    );

    // B2. Reflection probe bake looking through alpha=1.0 glass sees bright linear red behind it.
    let probe = renderer
        .bake_reflection_probe(
            &glass_scene,
            &ReflectionProbeBakeSpec::new(Vec3::new(0.0, 0.5, 1.2))
                .with_face_size(32)
                .with_probe_size(16)
                .with_mip_levels(2),
        )
        .expect("bake probe through alpha=1.0 clear glass");
    let probe_neg_z = probe.sample_linear(Vec3::NEG_Z, 0.04);
    assert!(
        probe_neg_z[0] > 1.0
            && probe_neg_z[0] > probe_neg_z[1] * 3.0
            && probe_neg_z[0] > probe_neg_z[2] * 3.0,
        "reflection probe bake must keep alpha=1.0 glass transparent, got linear {probe_neg_z:?}"
    );

    // B3. Pass 0r planar reflection of alpha=1.0 clear glass in front of red wall stays see-through.
    let mut pass0r_scene = glass_scene.clone();
    pass0r_scene.camera = Camera {
        eye: Vec3::new(0.0, 0.7, 1.6),
        target: Vec3::new(0.0, 0.15, 0.0),
        up: Vec3::Y,
        fov_y_deg: 45.0,
        near: 0.05,
        far: 20.0,
    };
    pass0r_scene.planar_reflection = Some(PlanarReflectionConfig::new(0.0));
    let mut mirror_floor = Material::metal(0.85, 0.85, 0.88, 0.05);
    mirror_floor.reflection_strength = 0.9;
    pass0r_scene.instances.push(Instance::new(
        3,
        "mirror_floor",
        Primitive::Cube {
            half_extents: Vec3::new(4.0, 0.02, 4.0),
        },
        Vec3::new(0.0, -0.02, 0.0),
        mirror_floor,
    ));
    let img_pass0r = renderer
        .render(&pass0r_scene)
        .expect("render Pass 0r reflection of alpha=1.0 glass");
    assert_eq!(renderer.last_render_stats().unwrap().reflection_passes, 1);
    let floor_refl_px = img_pass0r.pixel(80, 74).unwrap();
    assert!(
        floor_refl_px[0] > 100 && floor_refl_px[0] > floor_refl_px[1].saturating_add(50),
        "Pass 0r planar reflection must see red wall through alpha=1.0 glass, got {floor_refl_px:?}"
    );

    // C. Skinned refractive mesh (`SkinInfluenceData` + `SkinPaletteData` + `TransmissionConfig`).
    let mut skinned_renderer = new_test_renderer(640, 360);
    let mut skinned_frame =
        issue_168_red_card_frame(0.8, Some(TransmissionConfig::new(1.0, 1.5, 0.15)));
    let sheet_mesh = generate_primitive(&Primitive::Cube {
        half_extents: Vec3::new(0.175, 0.104, 0.001),
    })
    .expect("generate sheet mesh");
    let vcount = sheet_mesh.vertices.len();
    skinned_frame
        .custom_meshes
        .insert("skinned_sheet".into(), sheet_mesh);
    skinned_frame.skin_influences.insert(
        "skinned_sheet".into(),
        SkinInfluenceData::new(vec![SkinInfluence::rigid(0); vcount]).expect("skin inf"),
    );
    skinned_frame.skin_palettes.insert(
        1,
        SkinPaletteData::new(vec![
            Mat4::from_translation(Vec3::new(0.0, 0.0, 0.01)).to_cols_array(),
        ])
        .expect("skin pal"),
    );
    skinned_frame.instances[2].mesh = Primitive::Custom("skinned_sheet".into());
    skinned_frame.instances[2].skin_palette = Some(1);
    let img_skinned = skinned_renderer
        .render(&skinned_frame)
        .expect("render skinned refractive sheet");
    assert_eq!(
        skinned_renderer
            .last_render_stats()
            .unwrap()
            .refraction_passes,
        1
    );
    let (_, _, skinned_edge) = measure_row_180_edge(&img_skinned);
    assert!(
        skinned_edge >= 330,
        "skinned refractive sheet with +0.8 slope must bend red edge right, got edge={skinned_edge}"
    );

    // D. Inline fog (no double-brightening glow) and HDR depth_fog coexistence.
    let mut fog_frame = Frame {
        camera: Camera {
            eye: Vec3::new(0.0, 0.0, 10.0),
            target: Vec3::ZERO,
            up: Vec3::Y,
            fov_y_deg: 45.0,
            near: 0.1,
            far: 100.0,
        },
        environment: Environment {
            sky_top: [0.0; 3],
            sky_horizon: [0.0; 3],
            ground_color: [0.0; 3],
            ambient_intensity: 0.0,
            fog_density: 0.35,
            fog_color: [0.2, 0.3, 0.4],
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
            depth_fog: false,
            ..PostFxConfig::default()
        },
        ..Frame::default()
    };
    fog_frame.instances.push(Instance::new(
        1,
        "far_dark_card",
        Primitive::Cube {
            half_extents: Vec3::new(40.0, 40.0, 0.1),
        },
        Vec3::new(0.0, 0.0, -20.0),
        Material::matte(0.0, 0.0, 0.0, 0.9),
    ));
    let mut fog_glass = Material::matte(0.0, 0.0, 0.0, 0.05);
    fog_glass.albedo[3] = 0.5;
    fog_glass.transmission = TransmissionConfig::new(1.0, 1.5, 0.1);
    fog_frame.instances.push(Instance::new(
        2,
        "fog_glass_sheet",
        Primitive::Cube {
            half_extents: Vec3::new(2.0, 2.0, 0.01),
        },
        Vec3::new(0.0, 0.0, 2.0),
        fog_glass,
    ));

    let img_inline_fog = renderer
        .render(&fog_frame)
        .expect("render refractive sheet in inline fog");
    assert_eq!(renderer.last_render_stats().unwrap().refraction_passes, 1);
    let fog_sheet_px = img_inline_fog.pixel(80, 45).unwrap();
    let fog_bg_px = img_inline_fog.pixel(12, 45).unwrap();
    assert!(
        fog_bg_px[2] > 60 && fog_sheet_px[2] > 60,
        "dense inline fog must be visibly fog-tinted: sheet={fog_sheet_px:?}, bg={fog_bg_px:?}"
    );
    for ch in 0..3 {
        assert!(
            fog_sheet_px[ch] <= fog_bg_px[ch].saturating_add(6),
            "refractive sheet must not double-brighten in inline fog (ch {ch}): sheet={fog_sheet_px:?}, bg={fog_bg_px:?}"
        );
    }

    let mut depth_fog_frame = fog_frame;
    depth_fog_frame.post_fx.depth_fog = true;
    let img_depth_fog = renderer
        .render(&depth_fog_frame)
        .expect("render refractive sheet with HDR depth_fog");
    assert_eq!(renderer.last_render_stats().unwrap().refraction_passes, 1);
    let df_px = img_depth_fog.pixel(80, 45).unwrap();
    assert!(
        df_px[2] > 40 && df_px[3] == 255,
        "HDR depth_fog with refractive sheet must render cleanly: {df_px:?}"
    );
}

#[test]
fn refraction_partial_factor_energy_fallback_parity_moderate_fog_and_culled_zero_alloc() {
    let mut renderer = new_test_renderer(160, 90);

    // 1. Zero GPU snapshot target allocation when an active refractive instance is culled by the camera.
    let mut culled_frame = Frame {
        camera: Camera {
            eye: Vec3::new(0.0, 0.0, 2.0),
            target: Vec3::new(0.0, 0.0, 0.0),
            up: Vec3::Y,
            fov_y_deg: 45.0,
            near: 0.1,
            far: 40.0,
        },
        post_fx: PostFxConfig {
            hdr_pipeline: true,
            tonemap: TonemapMode::AgX,
            ..PostFxConfig::default()
        },
        ..Frame::default()
    };
    let mut behind_glass = Material::matte(0.2, 0.3, 0.4, 0.08);
    behind_glass.albedo[3] = 0.5;
    behind_glass.transmission = TransmissionConfig::new(1.0, 1.5, 0.2);
    culled_frame.instances.push(Instance::new(
        1,
        "culled_behind_camera",
        Primitive::Sphere {
            radius: 0.5,
            segments: 12,
            rings: 8,
        },
        Vec3::new(0.0, 0.0, 10.0),
        behind_glass,
    ));
    let _ = renderer
        .render(&culled_frame)
        .expect("render culled refractive frame");
    assert_eq!(renderer.last_render_stats().unwrap().refraction_passes, 0);
    assert!(
        !renderer.hdr.as_ref().unwrap().has_refraction_targets(),
        "culled refractive instance must allocate ZERO refraction snapshot targets"
    );

    // 2. Partial transmission (`factor = 0.5`) with sub-1.0 alpha (`0.05`) on white lit diffuse
    //    sheet over a true unit-radiance white backdrop (`hdr == 1.0`, matching `env = [1, 1, 1]`)
    //    must conserve energy (reverting `surf_alpha_scale` leaks +23% energy, +8 sRGB under Reinhard).
    let mut unit_white = Material::metal(0.0, 0.0, 0.0, 1.0);
    unit_white.metallic = 1.0;
    unit_white.emissive = [1.0, 1.0, 1.0];

    let mut energy_frame = Frame {
        camera: Camera {
            eye: Vec3::new(0.0, 0.0, 1.2),
            target: Vec3::ZERO,
            up: Vec3::Y,
            fov_y_deg: 45.0,
            near: 0.05,
            far: 20.0,
        },
        environment: Environment {
            sky_top: [1.0, 1.0, 1.0],
            sky_horizon: [1.0, 1.0, 1.0],
            ground_color: [1.0, 1.0, 1.0],
            ambient_intensity: 1.0,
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
            tonemap: TonemapMode::Reinhard,
            ..PostFxConfig::default()
        },
        ..Frame::default()
    };
    energy_frame.instances.push(Instance::new(
        1,
        "white_bg",
        Primitive::Cube {
            half_extents: Vec3::new(3.0, 3.0, 0.01),
        },
        Vec3::new(0.0, 0.0, -0.5),
        unit_white,
    ));
    let mut partial_sheet = Material::matte(1.0, 1.0, 1.0, 1.0);
    partial_sheet.albedo[3] = 0.05;
    partial_sheet.transmission = TransmissionConfig::new(0.5, 1.0, 0.0);
    energy_frame.instances.push(Instance::new(
        2,
        "partial_white_sheet",
        Primitive::Cube {
            half_extents: Vec3::new(0.35, 0.25, 0.002),
        },
        Vec3::new(0.0, 0.0, 0.2),
        partial_sheet,
    ));
    let img_energy = renderer
        .render(&energy_frame)
        .expect("render partial transmission energy test");
    assert_eq!(renderer.last_render_stats().unwrap().refraction_passes, 1);
    let sheet_w = img_energy.pixel(80, 45).unwrap();
    let bg_w = img_energy.pixel(10, 45).unwrap();
    for ch in 0..3 {
        assert!(
            sheet_w[ch] <= bg_w[ch].saturating_add(1),
            "partial transmission (factor=0.5, alpha=0.05) created energy on ch {ch}: sheet={sheet_w:?}, bg={bg_w:?}"
        );
    }

    // 2a. Smooth grazing white-furnace check for near-unit IOR (`ior = 1.0`, `roughness = 0.04`,
    //     `n_dot_v ~ 0.017`) across full and partial transmission/alpha (prevents Karis brdf_env.y
    //     from creating a fake +80-100% grazing mirror rim on index-matched interfaces).
    let mut graz_furnace = energy_frame.clone();
    graz_furnace.surface_shaders.insert(
        1,
        SurfaceShaderData::new(
            r#"
fn eval_surface(in: SurfaceInput) -> SurfaceOutput {
    var o = surface_output_from_input(in);
    o.normal_offset = vec3f(0.0, 4.0, -0.95);
    return o;
}
"#,
        )
        .expect("valid grazing white-furnace shader"),
    );
    graz_furnace.instances[1].material.surface_shader = Some(1);
    graz_furnace.instances[1].material.roughness = 0.04;
    for (factor, alpha) in [(1.0_f32, 1.0_f32), (1.0, 0.05), (0.5, 1.0), (0.5, 0.05)] {
        graz_furnace.instances[1].material.albedo[3] = alpha;
        graz_furnace.instances[1].material.transmission = TransmissionConfig::new(factor, 1.0, 0.0);
        let img_gf = renderer
            .render(&graz_furnace)
            .expect("render smooth grazing ior=1.0 white furnace");
        let px_s = img_gf.pixel(80, 45).unwrap();
        let px_bg = img_gf.pixel(10, 45).unwrap();
        for ch in 0..3 {
            assert!(
                px_s[ch] <= px_bg[ch].saturating_add(1),
                "smooth grazing ior=1.0 (factor={factor}, alpha={alpha}) created energy on ch {ch}: sheet={px_s:?}, bg={px_bg:?}"
            );
        }
    }
    // Non-vacuous `dielec_scale` guard: white sky (`env = [1, 1, 1]`) over a dark matte backdrop
    // (`albedo = 0` -> reflects only ~4% ambient sky, sRGB ~34 under AgX / ~37 under Reinhard) with
    // `ior = 1.0, factor = 1.0, roughness = 0.04` at grazing angle MUST match the bare dark backdrop
    // within ±2 sRGB (reverting `dielec_scale` jumps it by +150 sRGB).
    let mut graz_black_bg = graz_furnace.clone();
    graz_black_bg.instances[0].material = Material::matte(0.0, 0.0, 0.0, 1.0);
    for alpha in [1.0_f32, 0.05] {
        graz_black_bg.instances[1].material.albedo[3] = alpha;
        graz_black_bg.instances[1].material.transmission = TransmissionConfig::new(1.0, 1.0, 0.0);
        let img_dark = renderer
            .render(&graz_black_bg)
            .expect("render smooth grazing ior=1.0 over dark backdrop");
        let px_dark = img_dark.pixel(80, 45).unwrap();
        let px_dark_bg = img_dark.pixel(10, 45).unwrap();
        for ch in 0..3 {
            assert!(
                px_dark_bg[ch] < 50 && px_dark[ch].abs_diff(px_dark_bg[ch]) <= 2,
                "smooth grazing ior=1.0 (alpha={alpha}) over dark backdrop leaked spurious mirror rim on ch {ch}: sheet={px_dark:?}, bg={px_dark_bg:?}"
            );
        }
    }

    // 2a-ii. Smooth unit-radiance white-furnace check combining transmission with partial horizontal
    //        planar reflection (`reflection_strength = 0.5`) strictly inside the
    //        `comb_refl_occ > fresnel_d` regime (`ior = 1.5 @ n_dot_v ~ 0.059` and
    //        `ior = 1.333 @ n_dot_v ~ 0.25`, where reverting `comb_refl_occ` creates +9-10% energy,
    //        exceeding `pf_bg + 1` by +3 to +4 sRGB under Reinhard).
    let mut planar_furnace = energy_frame.clone();
    planar_furnace.planar_reflection = Some(PlanarReflectionConfig::new(0.0));
    planar_furnace.instances.clear();
    planar_furnace.instances.push(Instance::new(
        1,
        "white_pool_floor",
        Primitive::Cube {
            half_extents: Vec3::new(8.0, 0.05, 8.0),
        },
        Vec3::new(0.0, -0.55, 0.0),
        unit_white,
    ));
    planar_furnace.instances.push(Instance::new(
        2,
        "white_ceiling",
        Primitive::Cube {
            half_extents: Vec3::new(8.0, 4.0, 0.1),
        },
        Vec3::new(0.0, 1.5, -5.0),
        unit_white,
    ));
    let mut graz_water = Material::matte(1.0, 1.0, 1.0, 0.04);
    graz_water.albedo[3] = 0.5;
    graz_water.reflection_strength = 0.5;
    planar_furnace.instances.push(Instance::new(
        3,
        "grazing_planar_water",
        Primitive::Cube {
            half_extents: Vec3::new(4.0, 0.005, 4.0),
        },
        Vec3::new(0.0, -0.005, 0.0),
        graz_water,
    ));
    for (ior, eye_y) in [(1.5_f32, 0.25_f32), (1.333, 1.15)] {
        planar_furnace.camera = Camera {
            eye: Vec3::new(0.0, eye_y, 4.5),
            target: Vec3::ZERO,
            up: Vec3::Y,
            fov_y_deg: 35.0,
            near: 0.05,
            far: 40.0,
        };
        planar_furnace.instances[2].material.transmission = TransmissionConfig::new(1.0, ior, 0.0);
        let img_pf = renderer
            .render(&planar_furnace)
            .expect("render planar + transmission white furnace");
        assert_eq!(renderer.last_render_stats().unwrap().refraction_passes, 1);
        assert_eq!(renderer.last_render_stats().unwrap().reflection_passes, 1);
        let pf_water = img_pf.pixel(80, 45).unwrap();
        let pf_bg = img_pf.pixel(80, 5).unwrap();
        for ch in 0..3 {
            assert!(
                pf_water[ch] <= pf_bg[ch].saturating_add(1),
                "ior={ior}, eye_y={eye_y} + reflection_strength=0.5 created energy on ch {ch}: water={pf_water:?}, white_ref={pf_bg:?}"
            );
        }
    }

    // 2b. Emissive invariance across transmission.factor = 0.0 vs 1.0 on feathered alpha = 0.05
    //     (zero 20x emissive jump when eff_alpha rises from 0.05 to 1.0).
    let mut em_frame = energy_frame.clone();
    em_frame.environment.sky_top = [0.0; 3];
    em_frame.environment.sky_horizon = [0.0; 3];
    em_frame.environment.ground_color = [0.0; 3];
    em_frame.environment.ambient_intensity = 0.0;
    em_frame.instances[0].material = Material::matte(0.0, 0.0, 0.0, 1.0);
    let mut em_mat = Material::emissive(0.0, 1.0, 0.0, 2.0);
    em_mat.albedo = [0.0, 0.0, 0.0, 0.05];
    em_mat.transmission = TransmissionConfig::DEFAULT;
    em_frame.instances[1].material = em_mat;
    let g_t0 = renderer
        .render(&em_frame)
        .expect("render emissive t=0")
        .pixel(80, 45)
        .unwrap()[1];
    em_frame.instances[1].material.transmission = TransmissionConfig::new(1.0, 1.5, 0.0);
    let g_t1 = renderer
        .render(&em_frame)
        .expect("render emissive t=1")
        .pixel(80, 45)
        .unwrap()[1];
    assert!(
        g_t0 > 40 && g_t0.abs_diff(g_t1) <= 4,
        "emissive at alpha=0.05 must not jump when transmission.factor changes 0 -> 1: g_t0={g_t0}, g_t1={g_t1}"
    );

    // 3. Non-refractive fallback parity (SDR & reflection probe bake) for sub-1.0 alpha (`0.34`):
    //    - `metallic = 1.0, factor = 1.0` stays 100% opaque (zero 66% red leak, matching Pass 1b).
    //    - grazing dielectric (`ior = 1.5, n_dot_v ~ 0.012`) strongly attenuates background red.
    let mut fb_frame = Frame {
        camera: Camera {
            eye: Vec3::new(0.0, 0.0, 1.2),
            target: Vec3::ZERO,
            up: Vec3::Y,
            fov_y_deg: 45.0,
            near: 0.05,
            far: 20.0,
        },
        environment: Environment {
            sky_top: [0.0; 3],
            sky_horizon: [0.0; 3],
            ground_color: [0.0; 3],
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
            hdr_pipeline: false,
            tonemap: TonemapMode::AgX,
            ..PostFxConfig::default()
        },
        ..Frame::default()
    };
    fb_frame.instances.push(Instance::new(
        1,
        "red_bg",
        Primitive::Cube {
            half_extents: Vec3::new(3.0, 3.0, 0.01),
        },
        Vec3::new(0.0, 0.0, -0.5),
        Material::emissive(1.0, 0.0, 0.0, 2.5),
    ));
    let mut metal_sub = Material::metal(0.0, 0.0, 0.0, 0.1);
    metal_sub.metallic = 1.0;
    metal_sub.albedo[3] = 0.34;
    metal_sub.transmission = TransmissionConfig::new(1.0, 1.5, 0.1);
    fb_frame.instances.push(Instance::new(
        2,
        "metal_alpha034",
        Primitive::Cube {
            half_extents: Vec3::new(1.0, 1.0, 0.005),
        },
        Vec3::new(0.0, 0.0, 0.2),
        metal_sub,
    ));
    let sdr_metal_px = renderer
        .render(&fb_frame)
        .expect("render SDR metallic alpha=0.34")
        .pixel(80, 45)
        .unwrap();
    assert!(
        sdr_metal_px[0] <= 10,
        "SDR fallback for metallic=1.0, alpha=0.34, factor=1.0 must stay opaque (zero red leak), got {sdr_metal_px:?}"
    );
    let probe_metal = renderer
        .bake_reflection_probe(
            &fb_frame,
            &ReflectionProbeBakeSpec::new(Vec3::new(0.0, 0.0, 1.2))
                .with_face_size(32)
                .with_probe_size(16)
                .with_mip_levels(2),
        )
        .expect("bake probe through metallic alpha=0.34");
    let probe_metal_rgb = probe_metal.sample_linear(Vec3::NEG_Z, 0.04);
    assert!(
        probe_metal_rgb[0] <= 0.05,
        "probe bake for metallic=1.0, alpha=0.34, factor=1.0 must block red backdrop, got {probe_metal_rgb:?}"
    );

    // Grazing dielectric in SDR fallback (`alpha = 0.34, factor = 1.0, ior = 1.5`).
    let mut fb_normal = fb_frame.clone();
    let mut glass_sub = Material::matte(0.0, 0.0, 0.0, 0.1);
    glass_sub.albedo[3] = 0.34;
    glass_sub.transmission = TransmissionConfig::new(1.0, 1.5, 0.0);
    fb_normal.instances[1].material = glass_sub;
    let sdr_norm_r = renderer
        .render(&fb_normal)
        .expect("render SDR normal dielectric")
        .pixel(80, 45)
        .unwrap()[0];

    let mut fb_grazing = fb_normal.clone();
    fb_grazing.surface_shaders.insert(
        1,
        SurfaceShaderData::new(
            r#"
fn eval_surface(in: SurfaceInput) -> SurfaceOutput {
    var o = surface_output_from_input(in);
    o.normal_offset = vec3f(0.0, 4.0, -0.95);
    return o;
}
"#,
        )
        .expect("valid grazing shader"),
    );
    fb_grazing.instances[1].material.surface_shader = Some(1);
    let sdr_graz_r = renderer
        .render(&fb_grazing)
        .expect("render SDR grazing dielectric")
        .pixel(80, 45)
        .unwrap()[0];
    assert!(
        sdr_norm_r > 180 && u16::from(sdr_graz_r) + 80 < u16::from(sdr_norm_r),
        "SDR fallback grazing dielectric (alpha=0.34, ior=1.5) must attenuate red like HDR Pass 1b: normal={sdr_norm_r}, grazing={sdr_graz_r}"
    );

    // 4. Moderate inline fog single-attenuation check (`fog_density = 0.05`, sheet at 10 m,
    //    red riverbed at 10.1 m, clear IOR=1.0): zero double-attenuation; plus black-tinted
    //    glass in dense inline fog still fades cleanly into fog.
    let mut mod_fog = Frame {
        camera: Camera {
            eye: Vec3::new(0.0, 0.0, 10.0),
            target: Vec3::ZERO,
            up: Vec3::Y,
            fov_y_deg: 45.0,
            near: 0.1,
            far: 100.0,
        },
        environment: Environment {
            sky_top: [0.0; 3],
            sky_horizon: [0.0; 3],
            ground_color: [0.0; 3],
            ambient_intensity: 0.0,
            fog_density: 0.05,
            fog_color: [0.2, 0.3, 0.4],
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
            depth_fog: false,
            ..PostFxConfig::default()
        },
        ..Frame::default()
    };
    mod_fog.instances.push(Instance::new(
        1,
        "riverbed_red",
        Primitive::Cube {
            half_extents: Vec3::new(20.0, 20.0, 0.05),
        },
        Vec3::new(0.0, 0.0, -0.1),
        Material::emissive(1.0, 0.0, 0.0, 1.0),
    ));
    let mut clear_water = Material::matte(0.0, 0.0, 0.0, 0.08);
    clear_water.albedo[3] = 0.5;
    clear_water.transmission = TransmissionConfig::new(1.0, 1.0, 0.0);
    mod_fog.instances.push(Instance::new(
        2,
        "water_surface",
        Primitive::Cube {
            half_extents: Vec3::new(2.0, 2.0, 0.01),
        },
        Vec3::new(0.0, 0.0, 0.0),
        clear_water,
    ));
    let mut mod_fog_bare = mod_fog.clone();
    mod_fog_bare.instances.pop();
    let img_mod_fog_bare = renderer
        .render(&mod_fog_bare)
        .expect("render bare moderate inline fog riverbed");
    let img_mod_fog = renderer
        .render(&mod_fog)
        .expect("render moderate inline fog single-attenuation");
    let water_px = img_mod_fog.pixel(80, 45).unwrap();
    let bare_riverbed_px = img_mod_fog_bare.pixel(80, 45).unwrap();
    for ch in 0..3 {
        assert!(
            water_px[ch].abs_diff(bare_riverbed_px[ch]) <= 2,
            "moderate inline fog double-attenuated clear water on ch {ch}: water={water_px:?}, bare={bare_riverbed_px:?}"
        );
    }

    // Pitch-black absorbing glass (`attenuation_color = [0, 0, 0]`) in dense inline fog still
    // receives foreground air inscatter instead of punching a black hole through pea-soup fog.
    let mut black_fog = mod_fog;
    black_fog.environment.fog_density = 0.35;
    black_fog.instances[1].material.transmission =
        TransmissionConfig::new(1.0, 1.5, 0.0).with_attenuation_color([0.0, 0.0, 0.0]);
    let black_fog_px = renderer
        .render(&black_fog)
        .expect("render black glass in dense inline fog")
        .pixel(80, 45)
        .unwrap();
    assert!(
        black_fog_px[2] > 60,
        "absorbing tinted glass at 10m in dense inline fog must fade into fog, got {black_fog_px:?}"
    );
}

#[test]
fn issue_298_repro_monotonic_depth_absorption_swap_symmetry_and_default_parity() {
    let mut renderer = new_test_renderer(512, 256);

    let make_repro = |near_gap: f32, far_gap: f32, trans: Option<TransmissionConfig>| -> Frame {
        let mut f = Frame {
            camera: Camera {
                eye: Vec3::Z,
                target: Vec3::ZERO,
                fov_y_deg: 60.0,
                ..Camera::default()
            },
            ..Frame::default()
        };
        f.sun.intensity = 0.0;
        f.sun.casts_shadow = false;
        f.environment.ambient_intensity = 0.0;
        f.environment.fog_density = 0.0;
        f.post_fx.hdr_pipeline = true;
        f.custom_meshes.insert(
            "sheet".into(),
            MeshData {
                vertices: [
                    [-1.5, -1.0, 0.0],
                    [1.5, -1.0, 0.0],
                    [1.5, 1.0, 0.0],
                    [-1.5, 1.0, 0.0],
                ]
                .into_iter()
                .map(|p| Vertex::new(p, [0.0, 0.0, 1.0], [0.0, 0.0]))
                .collect(),
                indices: vec![0, 1, 2, 0, 2, 3],
            },
        );
        for (id, x, gap) in [(1, -6.0, near_gap), (2, 6.0, far_gap)] {
            f.instances.push(Instance::new(
                id,
                "card",
                Primitive::cube(6.0, 6.0, 0.01),
                Vec3::new(x, 0.0, -gap - 0.01),
                Material::emissive(1.0, 1.0, 1.0, 1.0),
            ));
        }
        if let Some(t) = trans {
            let mat = Material::matte(0.0, 0.0, 0.0, 0.09).with_transmission(t);
            f.instances.push(
                Instance::new(
                    3,
                    "water",
                    Primitive::Custom("sheet".into()),
                    Vec3::ZERO,
                    mat,
                )
                .with_cast_shadow(false),
            );
        }
        f
    };

    // 1. Default constant-tint path (`attenuation_distance = None`) remains identical on both
    //    sides before and after swapping `(0.05, 6.0)` <-> `(6.0, 0.05)`.
    let img_bare = renderer
        .render(&make_repro(0.05, 6.0, None))
        .expect("render bare #298 cards");
    assert_eq!(renderer.last_render_stats().unwrap().refraction_passes, 0);
    let bare_l = img_bare.pixel(128, 128).unwrap();
    let bare_r = img_bare.pixel(383, 128).unwrap();
    assert!(
        bare_l[0] > 200 && bare_l == bare_r,
        "bare cards must match symmetrically: L={bare_l:?} R={bare_r:?}"
    );

    // Inactive (`factor = 0.0`) with `attenuation_distance = Some(2.0)` still allocates zero
    // refraction targets and stays bit-identical to DEFAULT (`factor = 0.0, distance = None`).
    let inactive_default = renderer
        .render(&make_repro(0.05, 6.0, Some(TransmissionConfig::DEFAULT)))
        .expect("render inactive default");
    let inactive_dist = renderer
        .render(&make_repro(
            0.05,
            6.0,
            Some(
                TransmissionConfig::new(0.0, 1.333, 0.04)
                    .with_attenuation_color([0.19, 0.54, 0.87])
                    .with_attenuation_distance(2.0),
            ),
        ))
        .expect("render inactive with attenuation_distance");
    assert_eq!(renderer.last_render_stats().unwrap().refraction_passes, 0);
    assert!(
        !renderer.hdr.as_ref().unwrap().has_refraction_targets(),
        "factor == 0.0 with attenuation_distance must not allocate refraction snapshot targets"
    );
    assert_eq!(inactive_default.rgba(), inactive_dist.rgba());

    let const_tint =
        TransmissionConfig::new(0.86, 1.333, 0.04).with_attenuation_color([0.19, 0.54, 0.87]);
    let img_const_a = renderer
        .render(&make_repro(0.05, 6.0, Some(const_tint)))
        .expect("render #298 constant tint (0.05, 6.0)");
    let img_const_b = renderer
        .render(&make_repro(6.0, 0.05, Some(const_tint)))
        .expect("render #298 constant tint (6.0, 0.05)");
    let ca_l = img_const_a.pixel(128, 128).unwrap();
    let ca_r = img_const_a.pixel(383, 128).unwrap();
    let cb_l = img_const_b.pixel(128, 128).unwrap();
    let cb_r = img_const_b.pixel(383, 128).unwrap();
    for ch in 0..3 {
        assert!(
            ca_l[ch].abs_diff(ca_r[ch]) <= 1
                && ca_l[ch].abs_diff(cb_l[ch]) <= 1
                && ca_r[ch].abs_diff(cb_r[ch]) <= 1,
            "default attenuation_distance=None must keep constant tint across swap: a=({ca_l:?},{ca_r:?}) b=({cb_l:?},{cb_r:?})"
        );
    }

    // 2. Opt-in Beer-Lambert (`attenuation_distance = Some(2.0)`): shallow stays bright, deep
    //    absorbs strongly (R fastest, G middle, B slowest), and swapping cards swaps the output.
    let beer = const_tint.with_attenuation_distance(2.0);
    let img_beer_a = renderer
        .render(&make_repro(0.05, 6.0, Some(beer)))
        .expect("render #298 Beer-Lambert (0.05, 6.0)");
    let img_beer_b = renderer
        .render(&make_repro(6.0, 0.05, Some(beer)))
        .expect("render #298 Beer-Lambert (6.0, 0.05)");
    let ba_l = img_beer_a.pixel(128, 128).unwrap();
    let ba_r = img_beer_a.pixel(383, 128).unwrap();
    let bb_l = img_beer_b.pixel(128, 128).unwrap();
    let bb_r = img_beer_b.pixel(383, 128).unwrap();
    assert!(
        ba_l[0] > 180 && ba_l[1] > 195 && ba_l[2] > 205,
        "shallow 0.05m card must stay bright near interface: {ba_l:?}"
    );
    assert!(
        ba_r[0] < 45 && ba_r[0] < ba_r[1] && ba_r[1] < ba_r[2],
        "deep 6.0m card must attenuate R > G > B: {ba_r:?}"
    );
    assert!(
        ba_l[0] > ba_r[0] + 180 && ba_l[1] > ba_r[1] + 100 && ba_l[2] > ba_r[2] + 12,
        "0.05m -> 6.0m must attenuate R strongly, G moderately, B clearly: near={ba_l:?} far={ba_r:?}"
    );
    for ch in 0..3 {
        assert!(
            ba_l[ch].abs_diff(bb_r[ch]) <= 1 && ba_r[ch].abs_diff(bb_l[ch]) <= 1,
            "swapping card distances must swap left/right pixels symmetrically on ch {ch}: a=({ba_l:?},{ba_r:?}) b=({bb_l:?},{bb_r:?})"
        );
    }

    // 3. Strict monotonic channel decay across increasing gaps [0.05, 0.75, 2.0, 4.0, 6.0].
    let gaps = [0.05_f32, 0.75, 2.0, 4.0, 6.0];
    let mut prev: Option<[u8; 4]> = None;
    for gap in gaps {
        let px = renderer
            .render(&make_repro(gap, 6.0, Some(beer)))
            .expect("render monotonic gap")
            .pixel(128, 128)
            .unwrap();
        if let Some(p) = prev {
            for ch in 0..3 {
                assert!(
                    px[ch] < p[ch],
                    "gap {gap}m must strictly reduce ch {ch}: prev={p:?}, cur={px:?}"
                );
            }
        }
        prev = Some(px);
    }

    // 4. Exact calibration at center pixel `(256, 128)` (`cos_view = 1.0`): at `gap == distance`,
    //    `T(d) = c^(d / d) = c` must match constant tint (`attenuation_distance = None`) within ±2 sRGB,
    //    for standard refraction AND both zero-displacement paths (`thickness = 0.0`, `ior = 1.0`).
    let make_center_card = |gap: f32, trans: TransmissionConfig| -> Frame {
        let mut f = make_repro(gap, gap, Some(trans));
        f.instances[0].position = Vec3::new(0.0, 0.0, -gap - 0.01);
        f.instances.remove(1);
        f
    };
    for (ior, thickness) in [(1.333_f32, 0.04_f32), (1.333, 0.0), (1.0, 0.04)] {
        let base_t = TransmissionConfig::new(0.86, ior, thickness)
            .with_attenuation_color([0.19, 0.54, 0.87]);
        let px_const = renderer
            .render(&make_center_card(2.0, base_t))
            .expect("render center constant tint")
            .pixel(256, 128)
            .unwrap();
        let px_at_dist = renderer
            .render(&make_center_card(
                2.0,
                base_t.with_attenuation_distance(2.0),
            ))
            .expect("render center at attenuation_distance")
            .pixel(256, 128)
            .unwrap();
        let px_near = renderer
            .render(&make_center_card(
                0.05,
                base_t.with_attenuation_distance(2.0),
            ))
            .expect("render center near")
            .pixel(256, 128)
            .unwrap();
        let px_far = renderer
            .render(&make_center_card(
                6.0,
                base_t.with_attenuation_distance(2.0),
            ))
            .expect("render center far")
            .pixel(256, 128)
            .unwrap();
        for ch in 0..3 {
            assert!(
                px_at_dist[ch].abs_diff(px_const[ch]) <= 2,
                "ior={ior} thickness={thickness} at d=distance must match constant tint on ch {ch}: at_dist={px_at_dist:?} const={px_const:?}"
            );
            assert!(
                px_near[ch] > px_at_dist[ch] && px_at_dist[ch] > px_far[ch],
                "ior={ior} thickness={thickness} must be strictly monotonic on ch {ch}: near={px_near:?} mid={px_at_dist:?} far={px_far:?}"
            );
        }
        assert!(
            px_near[0] > px_at_dist[0] + 60 && px_at_dist[0] > px_far[0] + 80,
            "ior={ior} thickness={thickness} must show strong red absorption: near={px_near:?} mid={px_at_dist:?} far={px_far:?}"
        );
    }

    // 4b. Quantitative off-axis `inv_cos_view` calibration at pixel `(128, 128)` (`fov_y = 60°`,
    //     `aspect = 2.0`, `cos_view ≈ 0.866869`, `inv_cos_view ≈ 1.15358`): using `ior = 1.0,
    //     thickness = 0.0` (straight view ray), placing the card at `gap = distance * cos_view`
    //     yields `path == distance` matching constant tint (`None`) within ±2 sRGB, whereas
    //     placing it at `gap = distance` yields `path ≈ 1.154 * distance` (strictly darker on R;
    //     hardcoding `inv_cos_view = 1.0` shifts R by ~+16 sRGB at `gap = distance * cos_view`).
    let cos_view_128 = 0.866_869_f32;
    let off_axis_const_cfg =
        TransmissionConfig::new(0.86, 1.0, 0.0).with_attenuation_color([0.19, 0.54, 0.87]);
    let off_axis_beer_cfg = off_axis_const_cfg.with_attenuation_distance(2.0);
    let px_off_const = renderer
        .render(&make_repro(
            2.0 * cos_view_128,
            6.0,
            Some(off_axis_const_cfg),
        ))
        .expect("render off-axis constant tint")
        .pixel(128, 128)
        .unwrap();
    let px_off_slant_match = renderer
        .render(&make_repro(
            2.0 * cos_view_128,
            6.0,
            Some(off_axis_beer_cfg),
        ))
        .expect("render off-axis slant match")
        .pixel(128, 128)
        .unwrap();
    let px_off_at_z_dist = renderer
        .render(&make_repro(2.0, 6.0, Some(off_axis_beer_cfg)))
        .expect("render off-axis gap=distance")
        .pixel(128, 128)
        .unwrap();
    for ch in 0..3 {
        assert!(
            px_off_slant_match[ch].abs_diff(px_off_const[ch]) <= 2,
            "off-axis inv_cos_view calibration failed on ch {ch}: slant_match={px_off_slant_match:?} const={px_off_const:?}"
        );
    }
    assert!(
        px_off_at_z_dist[0] + 6 < px_off_const[0],
        "off-axis gap=distance must absorb strictly deeper than constant tint due to 1/cos_view: at_z_dist={px_off_at_z_dist:?} const={px_off_const:?}"
    );

    // 5. White tint (`[1, 1, 1]`): depth-independent clear transmission matching `None`.
    let white_none = TransmissionConfig::new(0.86, 1.333, 0.04);
    let white_dist = white_none.with_attenuation_distance(0.5);
    let img_wn = renderer
        .render(&make_repro(0.05, 6.0, Some(white_none)))
        .expect("render white none");
    let img_wd = renderer
        .render(&make_repro(0.05, 6.0, Some(white_dist)))
        .expect("render white dist");
    let wn_l = img_wn.pixel(128, 128).unwrap();
    let wd_l = img_wd.pixel(128, 128).unwrap();
    let wd_r = img_wd.pixel(383, 128).unwrap();
    for ch in 0..3 {
        assert!(
            wd_l[ch].abs_diff(wd_r[ch]) <= 1 && wd_l[ch].abs_diff(wn_l[ch]) <= 1,
            "white tint [1,1,1] with attenuation_distance must stay unattenuated: none={wn_l:?} near={wd_l:?} far={wd_r:?}"
        );
    }

    // 6. Near-zero path length (`gap = 0.001` m) converges to clear unattenuated transmission,
    //    zero-channel / black tint absorbs cleanly to 0 without NaN/Inf, and MIN/MAX valid
    //    `attenuation_distance` bounds render cleanly on GPU (`inv_dist = 1e4` & `1e-4`).
    let clear_zero = renderer
        .render(&make_center_card(0.001, white_none))
        .expect("render clear 1mm")
        .pixel(256, 128)
        .unwrap();
    let tinted_zero = renderer
        .render(&make_center_card(0.001, beer))
        .expect("render tinted 1mm")
        .pixel(256, 128)
        .unwrap();
    for ch in 0..3 {
        assert!(
            tinted_zero[ch].abs_diff(clear_zero[ch]) <= 3,
            "near-zero path length must converge to clear transmission on ch {ch}: tinted={tinted_zero:?} clear={clear_zero:?}"
        );
    }
    let black_deep = renderer
        .render(&make_center_card(
            1.0,
            TransmissionConfig::new(0.86, 1.333, 0.04)
                .with_attenuation_color([0.0, 0.0, 0.0])
                .with_attenuation_distance(2.0),
        ))
        .expect("render black Beer-Lambert")
        .pixel(256, 128)
        .unwrap();
    assert!(
        black_deep[0] <= 4 && black_deep[1] <= 4 && black_deep[2] <= 4 && black_deep[3] == 255,
        "attenuation_color=[0,0,0] at 1m must absorb cleanly to black: {black_deep:?}"
    );
    let mixed_ch = renderer
        .render(&make_center_card(
            2.0,
            TransmissionConfig::new(0.86, 1.333, 0.04)
                .with_attenuation_color([0.0, 1.0, 0.5])
                .with_attenuation_distance(2.0),
        ))
        .expect("render mixed-channel [0, 1, 0.5]")
        .pixel(256, 128)
        .unwrap();
    assert!(
        mixed_ch[0] <= 4
            && mixed_ch[1] > 200
            && mixed_ch[2] > 100
            && mixed_ch[2] < mixed_ch[1] - 20,
        "mixed [0, 1, 0.5] at d=distance must zero R, preserve G, partially absorb B: {mixed_ch:?}"
    );
    let min_dist_px = renderer
        .render(&make_center_card(
            0.05,
            const_tint.with_attenuation_distance(MIN_TRANSMISSION_ATTENUATION_DISTANCE),
        ))
        .expect("render MIN_TRANSMISSION_ATTENUATION_DISTANCE")
        .pixel(256, 128)
        .unwrap();
    assert!(
        min_dist_px[0] <= 4 && min_dist_px[1] <= 4 && min_dist_px[2] <= 4 && min_dist_px[3] == 255,
        "MIN attenuation_distance=1e-4 at 5cm (exponent=500) must clamp log cleanly to black: {min_dist_px:?}"
    );
    let max_dist_px = renderer
        .render(&make_center_card(
            1.0,
            const_tint.with_attenuation_distance(MAX_TRANSMISSION_ATTENUATION_DISTANCE),
        ))
        .expect("render MAX_TRANSMISSION_ATTENUATION_DISTANCE")
        .pixel(256, 128)
        .unwrap();
    for ch in 0..3 {
        assert!(
            max_dist_px[ch].abs_diff(clear_zero[ch]) <= 2,
            "MAX attenuation_distance=10_000 at 1m must stay clear on ch {ch}: max_dist={max_dist_px:?} clear={clear_zero:?}"
        );
    }
}

#[test]
fn issue_298_foreground_occluder_sky_no_hit_and_grazing_view_depth_absorption() {
    let mut renderer = new_test_renderer(240, 135);

    // 1. Moving foreground occluder in front of deep absorbed water: foreground rejection mask
    //    prevents BOTH bright green color bleed AND shallow-depth halo bleed (including full
    //    4-tap rejection falling back to `base_coord` behind the water).
    let make_fg_scene = |pillar_x: Option<f32>| -> Frame {
        let mut f = Frame {
            camera: Camera {
                eye: Vec3::new(0.0, 0.0, 2.0),
                target: Vec3::ZERO,
                up: Vec3::Y,
                fov_y_deg: 45.0,
                near: 0.1,
                far: 40.0,
            },
            environment: Environment {
                sky_top: [0.0; 3],
                sky_horizon: [0.0; 3],
                ground_color: [0.0; 3],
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
        // Deep white backdrop 5.0 m behind the water sheet (z = -5.0).
        f.instances.push(Instance::new(
            1,
            "deep_white_bg",
            Primitive::cube(12.0, 12.0, 0.05),
            Vec3::new(0.0, 0.0, -5.05),
            Material::emissive(1.0, 1.0, 1.0, 1.0),
        ));
        f.surface_shaders.insert(
            1,
            SurfaceShaderData::new(
                r#"
fn eval_surface(in: SurfaceInput) -> SurfaceOutput {
    var o = surface_output_from_input(in);
    o.normal_offset = vec3f(-1.2, 0.0, 0.0);
    return o;
}
"#,
            )
            .expect("valid lateral slope shader"),
        );
        let mut water = Material::matte(0.0, 0.0, 0.0, 0.08);
        water.albedo[3] = 0.34;
        water.surface_shader = Some(1);
        water.transmission = TransmissionConfig::new(1.0, 1.5, 0.35)
            .with_attenuation_color([0.15, 0.45, 0.85])
            .with_attenuation_distance(1.5);
        f.instances.push(
            Instance::new(
                2,
                "water_sheet",
                Primitive::cube(2.5, 1.5, 0.01),
                Vec3::new(0.0, 0.0, 0.0),
                water,
            )
            .with_cast_shadow(false),
        );
        if let Some(px) = pillar_x {
            // Bright green foreground pillar strictly IN FRONT of the water sheet (z = +0.55).
            f.instances.push(Instance::new(
                3,
                "fg_green_pillar",
                Primitive::cube(0.22, 1.5, 0.02),
                Vec3::new(px, 0.0, 0.55),
                Material::emissive(0.0, 1.0, 0.0, 8.0),
            ));
        }
        f
    };

    let row = 67u32;
    let img_no_fg = renderer
        .render(&make_fg_scene(None))
        .expect("render deep water without foreground");
    let deep_ref = img_no_fg.pixel(100, row).unwrap();
    assert!(
        deep_ref[0] < 70 && deep_ref[0] + 30 < deep_ref[1] && deep_ref[1] + 60 < deep_ref[2],
        "unoccluded 5m deep water must be heavily red-absorbed blue under AgX: {deep_ref:?}"
    );

    // Non-vacuous control: placing the green pillar BEHIND the water (`z = -0.30`) shifts its
    // refracted left boundary strictly LEFT by >= 5 px relative to `thickness = 0.0`, proving
    // `normal_offset = (-1.2, 0, 0)` bends refracted taps strictly RIGHT into the pillar column
    // (so moving that pillar in front exercises both partial 1-3 tap rejection AND full 4-tap
    // `w_sum <= 1e-4` `t_base` fallback at `left_edge - 1`).
    let mut bg_ctrl = make_fg_scene(Some(0.55));
    bg_ctrl.instances[2].position.z = -0.30;
    let mut bg_ctrl_unrefr = bg_ctrl.clone();
    bg_ctrl_unrefr.instances[1].material.transmission.thickness = 0.0;
    let img_bg_unrefr = renderer
        .render(&bg_ctrl_unrefr)
        .expect("render unrefracted behind-water green pillar control");
    let img_bg_refr = renderer
        .render(&bg_ctrl)
        .expect("render refracted behind-water green pillar control");
    let bg_unrefr_left = (0..240)
        .find(|&x| img_bg_unrefr.pixel(x, row).unwrap()[1] > 180)
        .expect("behind-water green pillar visible without thickness");
    let bg_refr_left = (0..240)
        .find(|&x| img_bg_refr.pixel(x, row).unwrap()[1] > 180)
        .expect("behind-water green pillar visible with refraction");
    assert!(
        bg_refr_left + 5 <= bg_unrefr_left,
        "negative normal_offset must shift refracted taps >= 5 px right into pillar: unrefr_left={bg_unrefr_left}, refr_left={bg_refr_left}"
    );

    for pillar_x in [0.20_f32, 0.38, 0.55] {
        let img_fg = renderer
            .render(&make_fg_scene(Some(pillar_x)))
            .expect("render deep water with moving foreground pillar");
        let pillar_cols: Vec<u32> = (0..240)
            .filter(|&x| img_fg.pixel(x, row).unwrap()[1] > 180)
            .collect();
        assert!(
            pillar_cols.len() >= 12,
            "foreground pillar at x={pillar_x} must be visible, got {} cols",
            pillar_cols.len()
        );
        let left_edge = pillar_cols[0];
        let start = left_edge.saturating_sub(24);
        assert!(left_edge > start + 2);
        // Check all the way through `left_edge - 1` so both partial rejection and full 4-tap
        // `w_sum <= 1e-4` `t_base` fallback are verified against `deep_ref`.
        for x in start..left_edge {
            let p = img_fg.pixel(x, row).unwrap();
            assert!(
                p[0] <= deep_ref[0].saturating_add(6)
                    && p[1] <= deep_ref[1].saturating_add(8)
                    && p[2].abs_diff(deep_ref[2]) <= 12,
                "moving foreground pillar at x={pillar_x} bled color or shallow depth at px=({x},{row}): p={p:?}, deep_ref={deep_ref:?}, left_edge={left_edge}"
            );
        }
    }

    // 2. No opaque hit behind water (sky depth = 1.0 -> camera.far): finite bounded absorption,
    //    no NaN/Inf, white tint passes sky unattenuated.
    let make_sky_water = |trans: Option<TransmissionConfig>| -> Frame {
        let mut f = Frame {
            camera: Camera {
                eye: Vec3::new(0.0, 0.0, 2.0),
                target: Vec3::ZERO,
                up: Vec3::Y,
                fov_y_deg: 45.0,
                near: 0.1,
                far: 30.0,
            },
            environment: Environment {
                sky_top: [1.0, 1.0, 1.0],
                sky_horizon: [1.0, 1.0, 1.0],
                ground_color: [1.0, 1.0, 1.0],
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
                tonemap: TonemapMode::Reinhard,
                ..PostFxConfig::default()
            },
            ..Frame::default()
        };
        if let Some(t) = trans {
            let mat = Material::matte(0.0, 0.0, 0.0, 0.08).with_transmission(t);
            f.instances.push(
                Instance::new(
                    1,
                    "sky_water",
                    Primitive::cube(2.0, 1.5, 0.01),
                    Vec3::ZERO,
                    mat,
                )
                .with_cast_shadow(false),
            );
        }
        f
    };
    let sky_bare = renderer
        .render(&make_sky_water(None))
        .expect("render bare white sky")
        .pixel(120, 67)
        .unwrap();
    let sky_white_abs = renderer
        .render(&make_sky_water(Some(
            TransmissionConfig::new(1.0, 1.0, 0.0)
                .with_attenuation_color([1.0, 1.0, 1.0])
                .with_attenuation_distance(0.5),
        )))
        .expect("render sky through white-tinted Beer-Lambert water")
        .pixel(120, 67)
        .unwrap();
    let sky_tinted_abs = renderer
        .render(&make_sky_water(Some(
            TransmissionConfig::new(1.0, 1.0, 0.0)
                .with_attenuation_color([0.2, 0.5, 0.92])
                .with_attenuation_distance(2.0),
        )))
        .expect("render sky through tinted Beer-Lambert water")
        .pixel(120, 67)
        .unwrap();
    assert!(sky_bare[0] > 180 && sky_tinted_abs[3] == 255);
    for ch in 0..3 {
        assert!(
            sky_white_abs[ch].abs_diff(sky_bare[ch]) <= 2,
            "white tint over sky must pass sky unattenuated: bare={sky_bare:?}, white={sky_white_abs:?}"
        );
    }
    assert!(
        sky_tinted_abs[0] < 6
            && sky_tinted_abs[1] < 12
            && sky_tinted_abs[2] > 60
            && sky_tinted_abs[2] < sky_bare[2] - 30,
        "sky fallback over far=30m must strongly absorb R/G and partially absorb B: {sky_tinted_abs:?} vs bare={sky_bare:?}"
    );
    // Extreme valid `camera.far = 1e38` (with off-center pixel `inv_cos_view > 1.0`) must clamp
    // `dz` before multiplying so tinted sky absorbs cleanly to finite black and white stays clear.
    let mut sky_huge_tinted = make_sky_water(Some(
        TransmissionConfig::new(1.0, 1.0, 0.0)
            .with_attenuation_color([0.2, 0.5, 0.92])
            .with_attenuation_distance(MIN_TRANSMISSION_ATTENUATION_DISTANCE),
    ));
    sky_huge_tinted.camera.far = 1e38;
    let sky_huge_tinted_px = renderer
        .render(&sky_huge_tinted)
        .expect("render far=1e38 tinted sky")
        .pixel(40, 20)
        .unwrap();
    assert!(
        sky_huge_tinted_px[0] <= 2
            && sky_huge_tinted_px[1] <= 2
            && sky_huge_tinted_px[2] <= 2
            && sky_huge_tinted_px[3] == 255,
        "far=1e38 tinted sky must clamp cleanly to finite black: {sky_huge_tinted_px:?}"
    );
    let mut sky_huge_white = sky_huge_tinted;
    sky_huge_white.instances[0]
        .material
        .transmission
        .attenuation_color = [1.0, 1.0, 1.0];
    let sky_huge_white_px = renderer
        .render(&sky_huge_white)
        .expect("render far=1e38 white sky")
        .pixel(40, 20)
        .unwrap();
    for ch in 0..3 {
        assert!(
            sky_huge_white_px[ch].abs_diff(sky_bare[ch]) <= 2,
            "far=1e38 white sky must stay unattenuated: white={sky_huge_white_px:?} bare={sky_bare:?}"
        );
    }

    // 3. Grazing view vs. steep downward view over a horizontal submerged floor at fixed vertical
    //    depth (`y = -1.2` m): grazing ray path is longer so Beer-Lambert absorbs strictly more
    //    than steep view, whereas `attenuation_distance = None` produces identical brightness.
    let make_bed_view = |eye: Vec3, dist: Option<f32>| -> Frame {
        let mut f = Frame {
            camera: Camera {
                eye,
                target: Vec3::ZERO,
                up: Vec3::Y,
                fov_y_deg: 45.0,
                near: 0.05,
                far: 50.0,
            },
            environment: Environment {
                sky_top: [0.0; 3],
                sky_horizon: [0.0; 3],
                ground_color: [0.0; 3],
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
        f.instances.push(Instance::new(
            1,
            "white_seabed",
            Primitive::cube(30.0, 0.05, 30.0),
            Vec3::new(0.0, -1.25, 0.0),
            Material::emissive(1.0, 1.0, 1.0, 1.0),
        ));
        // ior = 1.0 isolates pure Beer-Lambert ray-path attenuation from Fresnel reflection.
        let mut t =
            TransmissionConfig::new(1.0, 1.0, 0.0).with_attenuation_color([0.2, 0.55, 0.85]);
        if let Some(d) = dist {
            t = t.with_attenuation_distance(d);
        }
        let water = Material::matte(0.0, 0.0, 0.0, 0.08).with_transmission(t);
        f.instances.push(
            Instance::new(
                2,
                "water_plane",
                Primitive::cube(20.0, 0.005, 20.0),
                Vec3::new(0.0, -0.005, 0.0),
                water,
            )
            .with_cast_shadow(false),
        );
        f
    };
    let steep_eye = Vec3::new(0.0, 4.0, 0.5);
    let grazing_eye = Vec3::new(0.0, 0.9, 3.6);
    let steep_none = renderer
        .render(&make_bed_view(steep_eye, None))
        .expect("render steep none")
        .pixel(120, 67)
        .unwrap();
    let grazing_none = renderer
        .render(&make_bed_view(grazing_eye, None))
        .expect("render grazing none")
        .pixel(120, 67)
        .unwrap();
    for ch in 0..3 {
        assert!(
            steep_none[ch].abs_diff(grazing_none[ch]) <= 2,
            "without attenuation_distance, steep and grazing ior=1 views must match: steep={steep_none:?} grazing={grazing_none:?}"
        );
    }
    let steep_beer = renderer
        .render(&make_bed_view(steep_eye, Some(2.0)))
        .expect("render steep Beer-Lambert")
        .pixel(120, 67)
        .unwrap();
    let grazing_beer = renderer
        .render(&make_bed_view(grazing_eye, Some(2.0)))
        .expect("render grazing Beer-Lambert")
        .pixel(120, 67)
        .unwrap();
    for ch in 0..3 {
        assert!(
            steep_beer[ch] > grazing_beer[ch] + 4,
            "grazing view over fixed-depth seabed must absorb strictly more than steep view on ch {ch}: steep={steep_beer:?} grazing={grazing_beer:?}"
        );
    }
    assert!(
        steep_beer[0] > grazing_beer[0] + 60 && steep_beer[1] > grazing_beer[1] + 30,
        "grazing view must strongly attenuate R/G vs steep view: steep={steep_beer:?} grazing={grazing_beer:?}"
    );
}

#[test]
fn issue_298_depth_absorption_with_fog_planar_reflections_sdr_and_invalid_distance_rejection() {
    let mut renderer = new_test_renderer(160, 90);

    // 1. Inline fog (`fog_density = 0.35`, `depth_fog = false`) + deep absorbed water:
    //    deep absorbed water receives foreground air inscatter instead of turning pitch-black,
    //    while shallow water keeps single-attenuation fog parity.
    let make_fog_water = |bed_gap: f32, depth_fog: bool| -> Frame {
        let mut f = Frame {
            camera: Camera {
                eye: Vec3::new(0.0, 0.0, 10.0),
                target: Vec3::ZERO,
                up: Vec3::Y,
                fov_y_deg: 45.0,
                near: 0.1,
                far: 100.0,
            },
            environment: Environment {
                sky_top: [0.0; 3],
                sky_horizon: [0.0; 3],
                ground_color: [0.0; 3],
                ambient_intensity: 0.0,
                fog_density: 0.35,
                fog_color: [0.2, 0.3, 0.4],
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
                depth_fog,
                ..PostFxConfig::default()
            },
            ..Frame::default()
        };
        f.instances.push(Instance::new(
            1,
            "riverbed",
            Primitive::cube(30.0, 30.0, 0.05),
            Vec3::new(0.0, 0.0, -bed_gap - 0.05),
            Material::emissive(1.0, 0.0, 0.0, 2.0),
        ));
        let mut water = Material::matte(0.0, 0.0, 0.0, 0.08);
        water.albedo[3] = 0.5;
        // High blue transmittance (`0.85`) ensures `inst.transmission_tint.xyz` would cut blue
        // fog inscatter to `0.15` (failing opaque-black fog parity), whereas `refr.tint` decays
        // to `0.85^30 ≈ 0.0076` at 15m so `fog_inscatter_w ≈ [1, 1, 0.992]`.
        water.transmission = TransmissionConfig::new(1.0, 1.0, 0.0)
            .with_attenuation_color([0.15, 0.5, 0.85])
            .with_attenuation_distance(0.5);
        f.instances.push(
            Instance::new(
                2,
                "water_surface",
                Primitive::cube(4.0, 4.0, 0.01),
                Vec3::ZERO,
                water,
            )
            .with_cast_shadow(false),
        );
        f
    };

    let inline_deep_frame = make_fog_water(15.0, false);
    let inline_deep = renderer
        .render(&inline_deep_frame)
        .expect("render deep absorbed water in inline fog")
        .pixel(80, 45)
        .unwrap();
    let mut opaque_black_fog_frame = inline_deep_frame.clone();
    opaque_black_fog_frame.instances[1].material = Material::matte(0.0, 0.0, 0.0, 1.0);
    let opaque_black_fog = renderer
        .render(&opaque_black_fog_frame)
        .expect("render opaque black card in dense inline fog")
        .pixel(80, 45)
        .unwrap();
    assert!(
        opaque_black_fog[2] > 120 && inline_deep[3] == 255,
        "opaque black fog control must be strongly blue-fogged: {opaque_black_fog:?}"
    );
    for ch in 0..3 {
        assert!(
            inline_deep[ch].abs_diff(opaque_black_fog[ch]) <= 4,
            "deep absorbed water in dense inline fog must match opaque-black foreground fog inscatter on ch {ch} (using refr.tint, not constant tint): water={inline_deep:?} opaque_black={opaque_black_fog:?}"
        );
    }
    // 1b. 4-tap Snell-refracted `tint_eff` inline-fog coverage (`ior = 1.333, thickness = 0.04`):
    //     deep refracting water must ALSO match opaque-black foreground fog inscatter across all
    //     3 channels (catching `tint_eff = 1` or constant tint in the 4-tap branch).
    let mut inline_deep_4tap_frame = inline_deep_frame.clone();
    inline_deep_4tap_frame.instances[1].material.transmission =
        TransmissionConfig::new(1.0, 1.333, 0.04)
            .with_attenuation_color([0.15, 0.5, 0.85])
            .with_attenuation_distance(0.5);
    let inline_deep_4tap = renderer
        .render(&inline_deep_4tap_frame)
        .expect("render 4-tap deep absorbed water in inline fog")
        .pixel(80, 45)
        .unwrap();
    for ch in 0..3 {
        assert!(
            inline_deep_4tap[ch].abs_diff(opaque_black_fog[ch]) <= 4,
            "4-tap deep absorbed water in dense inline fog must match opaque-black fog on ch {ch}: water_4tap={inline_deep_4tap:?} opaque_black={opaque_black_fog:?}"
        );
    }
    // 1c. 4-tap partial foreground-rejection (`0 < w_sum < 1.0`) shallow inline-fog check:
    //     omitting `/ w_sum` in `tint_eff` injects a spurious ~+70 sRGB blue fog halo along the
    //     foreground pillar's left edge; normalizing by `w_sum` keeps every edge pixel aligned
    //     with unoccluded shallow refracting water.
    let mut partial_fog_base = make_fog_water(0.02, false);
    partial_fog_base.camera.eye = Vec3::new(0.0, 0.0, 6.0);
    partial_fog_base.environment.fog_density = 0.35;
    partial_fog_base.surface_shaders.insert(
        1,
        SurfaceShaderData::new(
            r#"
fn eval_surface(in: SurfaceInput) -> SurfaceOutput {
    var o = surface_output_from_input(in);
    o.normal_offset = vec3f(-1.2, 0.0, 0.0);
    return o;
}
"#,
        )
        .expect("valid partial-fog slope shader"),
    );
    partial_fog_base.instances[1].material.surface_shader = Some(1);
    partial_fog_base.instances[1].material.transmission = TransmissionConfig::new(1.0, 1.5, 0.35)
        .with_attenuation_color([0.15, 0.5, 0.85])
        .with_attenuation_distance(2.0);
    let partial_fog_ref = renderer
        .render(&partial_fog_base)
        .expect("render unoccluded 4-tap shallow inline fog")
        .pixel(70, 45)
        .unwrap();
    let mut partial_fog_fg = partial_fog_base;
    partial_fog_fg.instances.push(Instance::new(
        3,
        "fog_fg_pillar",
        Primitive::cube(0.45, 3.0, 0.05),
        Vec3::new(0.85, 0.0, 1.2),
        Material::emissive(0.0, 1.0, 0.0, 8.0),
    ));
    let img_partial_fog_fg = renderer
        .render(&partial_fog_fg)
        .expect("render 4-tap shallow inline fog with foreground pillar");
    let fg_row = 45u32;
    let fg_left = (0..160)
        .find(|&x| img_partial_fog_fg.pixel(x, fg_row).unwrap()[1] > 180)
        .expect("fog foreground pillar must be visible");
    let fg_start = fg_left.saturating_sub(14);
    assert!(fg_left > fg_start + 2);
    for x in fg_start..fg_left {
        let p = img_partial_fog_fg.pixel(x, fg_row).unwrap();
        assert!(
            p[2] <= partial_fog_ref[2].saturating_add(10) && p[0] + 10 >= partial_fog_ref[0],
            "4-tap partial-rejection edge leaked spurious fog halo or lost red at px=({x},{fg_row}): p={p:?} ref={partial_fog_ref:?} fg_left={fg_left}"
        );
    }

    let mut shallow_bare = make_fog_water(0.02, false);
    shallow_bare.environment.fog_density = 0.05;
    let shallow_water_f = shallow_bare.clone();
    shallow_bare.instances.pop();
    let bare_shallow_px = renderer
        .render(&shallow_bare)
        .expect("render bare moderate fog bed")
        .pixel(80, 45)
        .unwrap();
    let water_shallow_px = renderer
        .render(&shallow_water_f)
        .expect("render shallow absorbed water in moderate fog")
        .pixel(80, 45)
        .unwrap();
    assert!(water_shallow_px[0] > 100);
    for ch in 0..3 {
        assert!(
            water_shallow_px[ch].abs_diff(bare_shallow_px[ch]) <= 16,
            "shallow absorbed water in moderate inline fog must preserve single-attenuation fog on ch {ch}: water={water_shallow_px:?} bare={bare_shallow_px:?}"
        );
    }

    // HDR post-pass `depth_fog = true`: shallow stays strictly brighter than deep on red.
    let mut df_shallow = make_fog_water(0.05, true);
    df_shallow.environment.fog_density = 0.05;
    let mut df_deep = make_fog_water(6.0, true);
    df_deep.environment.fog_density = 0.05;
    let px_df_shallow = renderer
        .render(&df_shallow)
        .expect("render shallow depth_fog")
        .pixel(80, 45)
        .unwrap();
    let px_df_deep = renderer
        .render(&df_deep)
        .expect("render deep depth_fog")
        .pixel(80, 45)
        .unwrap();
    assert!(
        px_df_shallow[0] > px_df_deep[0] + 40 && px_df_deep[2] > 20,
        "HDR depth_fog must keep depth-absorption monotonic while fogging cleanly: shallow={px_df_shallow:?} deep={px_df_deep:?}"
    );

    // 2. Planar reflection + depth absorption: planar-reflected blue sky/ceiling remains
    //    unabsorbed while transmitted underwater red floor drops steeply with depth.
    let make_planar_water = |floor_y: f32| -> Frame {
        let mut f = Frame {
            camera: Camera {
                eye: Vec3::new(0.0, 1.4, 3.0),
                target: Vec3::ZERO,
                up: Vec3::Y,
                fov_y_deg: 45.0,
                near: 0.05,
                far: 40.0,
            },
            environment: Environment {
                sky_top: [0.0; 3],
                sky_horizon: [0.0; 3],
                ground_color: [0.0; 3],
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
            planar_reflection: Some(PlanarReflectionConfig::new(0.0)),
            ..Frame::default()
        };
        f.instances.push(Instance::new(
            1,
            "blue_ceiling_panel",
            Primitive::cube(6.0, 3.0, 0.1),
            Vec3::new(0.0, 1.8, -3.0),
            Material::emissive(0.0, 0.0, 1.0, 4.0),
        ));
        f.instances.push(Instance::new(
            2,
            "red_pool_floor",
            Primitive::cube(12.0, 0.05, 12.0),
            Vec3::new(0.0, floor_y - 0.05, 0.0),
            Material::emissive(1.0, 0.0, 0.0, 2.0),
        ));
        let mut water = Material::matte(0.0, 0.0, 0.0, 0.04);
        water.albedo[3] = 0.34;
        water.reflection_strength = 0.75;
        water.transmission = TransmissionConfig::new(1.0, 1.333, 0.08)
            .with_attenuation_color([0.12, 0.9, 1.0])
            .with_attenuation_distance(1.2);
        f.instances.push(
            Instance::new(
                3,
                "water_plane",
                Primitive::cube(4.0, 0.005, 4.0),
                Vec3::new(0.0, -0.005, 0.0),
                water,
            )
            .with_cast_shadow(false),
        );
        f
    };
    let planar_shallow = renderer
        .render(&make_planar_water(-0.12))
        .expect("render planar shallow water")
        .pixel(80, 45)
        .unwrap();
    assert_eq!(renderer.last_render_stats().unwrap().reflection_passes, 1);
    assert_eq!(renderer.last_render_stats().unwrap().refraction_passes, 1);
    let planar_deep = renderer
        .render(&make_planar_water(-5.5))
        .expect("render planar deep water")
        .pixel(80, 45)
        .unwrap();
    assert!(
        planar_shallow[0] > planar_deep[0] + 60,
        "underwater red floor must absorb with depth under planar reflection: shallow={planar_shallow:?} deep={planar_deep:?}"
    );
    assert!(
        planar_shallow[2] > 120
            && planar_deep[2] > 120
            && planar_shallow[2].abs_diff(planar_deep[2]) <= 6,
        "planar reflection blue radiance must stay unabsorbed across floor depths: shallow={planar_shallow:?} deep={planar_deep:?}"
    );

    // 2b. 4x hardware MSAA coexistence (`min(d0..d3)` depth resolve + Beer-Lambert):
    //     verify 4x MSAA is genuinely active (`msaa_samples == 4`, `msaa_depth_resolves == 1`),
    //     shallow vs deep absorption stays monotonic with unabsorbed blue planar reflection, and
    //     partial-coverage rotated foreground-strut edge pixels (where `min(d0..d3) < frag_z` so
    //     `max(z_base - frag_z, 0) == 0.0`) non-vacuously exercise `0^0 == 1.0` (`msaa_black_fg`
    //     matches `msaa_white_fg` on every partial-coverage edge pixel while absorbing interior
    //     water pixels to black).
    let mut msaa_shallow = make_planar_water(-0.12);
    msaa_shallow.post_fx.msaa_samples = 4;
    let mut msaa_deep = make_planar_water(-5.5);
    msaa_deep.post_fx.msaa_samples = 4;
    assert_eq!(
        renderer
            .frame_rendering_telemetry(&msaa_shallow)
            .msaa_samples,
        4
    );
    assert_eq!(
        renderer.frame_rendering_telemetry(&msaa_deep).msaa_samples,
        4
    );
    let px_msaa_shallow = renderer
        .render(&msaa_shallow)
        .expect("render 4x MSAA shallow Beer-Lambert")
        .pixel(80, 45)
        .unwrap();
    assert_eq!(renderer.last_render_stats().unwrap().msaa_depth_resolves, 1);
    let px_msaa_deep = renderer
        .render(&msaa_deep)
        .expect("render 4x MSAA deep Beer-Lambert")
        .pixel(80, 45)
        .unwrap();
    assert_eq!(renderer.last_render_stats().unwrap().msaa_depth_resolves, 1);
    assert!(
        px_msaa_shallow[0] > px_msaa_deep[0] + 60 && px_msaa_deep[3] == 255,
        "4x MSAA Beer-Lambert must preserve monotonic depth absorption: shallow={px_msaa_shallow:?} deep={px_msaa_deep:?}"
    );
    assert!(
        px_msaa_shallow[2] > 120
            && px_msaa_deep[2] > 120
            && px_msaa_shallow[2].abs_diff(px_msaa_deep[2]) <= 6,
        "4x MSAA planar reflection blue must stay unabsorbed across floor depths: shallow={px_msaa_shallow:?} deep={px_msaa_deep:?}"
    );

    let mut msaa_zero_base = make_planar_water(-0.12);
    msaa_zero_base.post_fx.msaa_samples = 4;
    msaa_zero_base.post_fx.tonemap = TonemapMode::Reinhard;
    msaa_zero_base.planar_reflection = None;
    msaa_zero_base.instances[2].material.reflection_strength = 0.0;
    msaa_zero_base.instances.push(
        Instance::new(
            4,
            "msaa_fg_strut",
            Primitive::cube(0.08, 0.35, 0.04),
            Vec3::new(0.0, 0.7, 1.5),
            Material::emissive(0.0, 1.0, 0.0, 2.0),
        )
        .with_rotation(scrim_math::spatial::quat_from_rotation_z(0.55)),
    );
    let mut msaa_white_fg = msaa_zero_base.clone();
    msaa_white_fg.instances[2].material.transmission = TransmissionConfig::new(1.0, 1.0, 0.0)
        .with_attenuation_color([1.0, 1.0, 1.0])
        .with_attenuation_distance(1.0);
    let mut msaa_black_fg = msaa_zero_base;
    msaa_black_fg.instances[2].material.transmission = TransmissionConfig::new(1.0, 1.0, 0.0)
        .with_attenuation_color([0.0, 0.0, 0.0])
        .with_attenuation_distance(1.0);
    assert_eq!(
        renderer
            .frame_rendering_telemetry(&msaa_black_fg)
            .msaa_samples,
        4
    );
    let img_msaa_white = renderer
        .render(&msaa_white_fg)
        .expect("render 4x MSAA white-tint foreground edge");
    assert_eq!(renderer.last_render_stats().unwrap().msaa_depth_resolves, 1);
    let img_msaa_black = renderer
        .render(&msaa_black_fg)
        .expect("render 4x MSAA black-tint foreground edge");
    assert_eq!(renderer.last_render_stats().unwrap().msaa_depth_resolves, 1);
    assert!(
        img_msaa_black
            .rgba()
            .as_chunks::<4>()
            .0
            .iter()
            .all(|px| px[3] == 255),
        "4x MSAA black-tint foreground edge must produce clean opaque output"
    );
    // Fully uncovered water interior pixel (`z_base > frag_z`): white shows bright red floor,
    // black absorbs completely to `[0, 0, 0]`.
    let interior_w = img_msaa_white.pixel(20, 60).unwrap();
    let interior_b = img_msaa_black.pixel(20, 60).unwrap();
    assert!(
        interior_w[0] > 160 && interior_w[1] <= 4 && interior_b[0] <= 4 && interior_b[1] <= 4,
        "4x MSAA interior water must absorb [0,0,0] to black while white passes red: white={interior_w:?} black={interior_b:?}"
    );
    // Partial-coverage rotated-strut edge pixels over water (`min(d0..d3) == z_strut < frag_z`):
    // `max(z_base - frag_z, 0.0) == 0.0` triggers `0^0 == 1.0`, preserving red identically to white.
    let mut edge_pixels = 0usize;
    for y in 20..75 {
        for x in 35..125 {
            let pw = img_msaa_white.pixel(x, y).unwrap();
            if pw[1] > 40 && pw[1] < 210 && pw[0] > 80 {
                let pb = img_msaa_black.pixel(x, y).unwrap();
                for ch in 0..3 {
                    assert!(
                        pb[ch].abs_diff(pw[ch]) <= 2,
                        "4x MSAA 0^0==1.0 edge check failed at ({x},{y}) ch {ch}: black={pb:?} white={pw:?}"
                    );
                }
                edge_pixels += 1;
            }
        }
    }
    assert!(
        edge_pixels >= 4,
        "expected >= 4 partial-coverage 4x MSAA strut-over-water edge pixels, found {edge_pixels}"
    );

    // 3. SDR fallback stays graceful (exact pixel parity with `attenuation_distance = None`,
    //    `refraction_passes == 0`, `alpha == 255`, and explicit telemetry fallback reason).
    let mut sdr_water = make_planar_water(-1.0);
    sdr_water.post_fx.hdr_pipeline = false;
    let mut sdr_water_none = sdr_water.clone();
    sdr_water_none.instances[2]
        .material
        .transmission
        .attenuation_distance = None;
    let sdr_tele = renderer.frame_rendering_telemetry(&sdr_water);
    assert!(!sdr_tele.refraction_active);
    assert!(
        sdr_tele
            .refraction_fallback_reason
            .as_deref()
            .is_some_and(|r| r.contains("hdr_pipeline")),
        "expected SDR hdr_pipeline fallback reason, got {:?}",
        sdr_tele.refraction_fallback_reason
    );
    let img_sdr_none = renderer
        .render(&sdr_water_none)
        .expect("SDR fallback without attenuation_distance must succeed");
    let img_sdr_dist = renderer
        .render(&sdr_water)
        .expect("SDR fallback with attenuation_distance must succeed");
    assert_eq!(img_sdr_dist.rgba(), img_sdr_none.rgba());
    assert_eq!(img_sdr_dist.pixel(80, 45).unwrap()[3], 255);
    let stats_before_err = renderer
        .last_render_stats()
        .cloned()
        .expect("stats present");
    assert_eq!(stats_before_err.refraction_passes, 0);

    // 4. Invalid / non-finite `attenuation_distance` fails with `E-RENDER` BEFORE rendering
    //    (even when `factor == 0.0`), leaving prior renderer stats untouched.
    for factor in [0.8_f32, 0.0] {
        for bad_dist in [
            0.0_f32,
            -0.0,
            -2.0,
            MIN_TRANSMISSION_ATTENUATION_DISTANCE * 0.5,
            MAX_TRANSMISSION_ATTENUATION_DISTANCE + 1.0,
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
        ] {
            let mut bad_frame = make_planar_water(-1.0);
            bad_frame.instances[2].material.transmission =
                TransmissionConfig::new(factor, 1.333, 0.04)
                    .with_attenuation_color([0.2, 0.5, 0.9])
                    .with_attenuation_distance(bad_dist);
            let err = renderer
                .render(&bad_frame)
                .expect_err("invalid attenuation_distance must fail before rendering");
            assert_eq!(err.code, "E-RENDER");
            assert!(
                err.message.contains("attenuation_distance"),
                "unexpected error for factor={factor} bad_dist={bad_dist}: {}",
                err.message
            );
            assert_eq!(renderer.last_render_stats(), Some(&stats_before_err));
        }
    }
}

#[test]
fn issue_310_translucent_sort_depth_uses_bounds_center_and_view_plane() {
    let eye = Vec3::new(0.0, 0.0, 4.0);
    let fwd = Vec3::NEG_Z;
    let world_bounds = crate::mesh::Aabb {
        min: Vec3::new(-0.5, -0.5, 1.0),
        max: Vec3::new(0.5, 0.5, 1.0),
    };

    // Shifting only the instance pivot must leave the view-plane depth bit-for-bit identical.
    let d0 = passes::translucent_sort_depth(Some(world_bounds), Vec3::new(0.0, 0.0, 1.0), eye, fwd);
    assert_eq!(d0, 3.0);
    for pivot in [
        Vec3::new(2.5, 0.0, 1.0),
        Vec3::new(2.75, 0.0, 1.0),
        Vec3::new(4.0, 0.0, 1.0),
        Vec3::new(100.0, -50.0, 1.0),
    ] {
        assert_eq!(
            passes::translucent_sort_depth(Some(world_bounds), pivot, eye, fwd),
            d0,
            "pivot {pivot:?} changed translucent sort depth"
        );
    }

    // Parallel planes: a laterally offset front patch (Euclidean d^2 = 2.8^2 + 3^2 = 16.84 > 16)
    // still sorts strictly in front of the z = 0 pane (depth 3.0 < 4.0).
    let off_axis_front = crate::mesh::Aabb {
        min: Vec3::new(2.3, -0.5, 1.0),
        max: Vec3::new(3.3, 0.5, 1.0),
    };
    let pane_bounds = crate::mesh::Aabb {
        min: Vec3::new(-3.0, -3.0, 0.0),
        max: Vec3::new(3.0, 3.0, 0.0),
    };
    let d_front =
        passes::translucent_sort_depth(Some(off_axis_front), Vec3::new(2.8, 0.0, 1.0), eye, fwd);
    let d_pane =
        passes::translucent_sort_depth(Some(pane_bounds), Vec3::new(0.0, 0.0, 0.0), eye, fwd);
    assert_eq!(d_front, 3.0);
    assert_eq!(d_pane, 4.0);
    assert!(d_front < d_pane);

    // Opposite view direction reverses depth ordering cleanly.
    let rev_eye = Vec3::new(0.0, 0.0, -4.0);
    let rev_fwd = Vec3::Z;
    let d_front_rev = passes::translucent_sort_depth(
        Some(world_bounds),
        Vec3::new(4.0, 0.0, 1.0),
        rev_eye,
        rev_fwd,
    );
    let d_pane_rev =
        passes::translucent_sort_depth(Some(pane_bounds), Vec3::ZERO, rev_eye, rev_fwd);
    assert!(d_front_rev > d_pane_rev);

    // Fallback when bounds are absent or non-finite (Inf or NaN) uses instance_pos safely.
    assert_eq!(
        passes::translucent_sort_depth(None, Vec3::new(0.0, 0.0, 1.0), eye, fwd),
        3.0
    );
    for non_finite in [
        crate::mesh::Aabb {
            min: Vec3::new(f32::NEG_INFINITY, 0.0, 0.0),
            max: Vec3::new(f32::INFINITY, 0.0, 0.0),
        },
        crate::mesh::Aabb {
            min: Vec3::new(f32::NAN, 0.0, 0.0),
            max: Vec3::new(1.0, 0.0, 0.0),
        },
    ] {
        assert_eq!(
            passes::translucent_sort_depth(Some(non_finite), Vec3::new(0.0, 0.0, 1.0), eye, fwd),
            3.0
        );
    }

    // Negative zero canonicalizes to +0.0: (-1)*0 + (-1)*0 + 0*(-1) == -0.0 before canonicalization.
    let neg_zero_depth = passes::translucent_sort_depth(None, Vec3::new(-1.0, -1.0, 4.0), eye, fwd);
    assert_eq!(neg_zero_depth, 0.0);
    assert!(neg_zero_depth.is_sign_positive());

    // Oblique view direction remains pivot-invariant on transformed world bounds.
    let oblique_eye = Vec3::new(4.0, 2.0, 4.0);
    let oblique_fwd = (Vec3::ZERO - oblique_eye).normalize();
    let d_oblique_0 = passes::translucent_sort_depth(
        Some(world_bounds),
        Vec3::new(0.0, 0.0, 1.0),
        oblique_eye,
        oblique_fwd,
    );
    let d_oblique_shift = passes::translucent_sort_depth(
        Some(world_bounds),
        Vec3::new(12.0, -8.0, 1.0),
        oblique_eye,
        oblique_fwd,
    );
    let d_oblique_pane =
        passes::translucent_sort_depth(Some(pane_bounds), Vec3::ZERO, oblique_eye, oblique_fwd);
    assert_eq!(d_oblique_0, d_oblique_shift);
    assert!(d_oblique_0 < d_oblique_pane);

    // Large finite f32 bounds do not overflow the midpoint calculation in f64.
    let huge = crate::mesh::Aabb {
        min: Vec3::new(0.0, 0.0, 1.0e38),
        max: Vec3::new(0.0, 0.0, 2.0e38),
    };
    let d_huge = passes::translucent_sort_depth(Some(huge), Vec3::ZERO, Vec3::ZERO, Vec3::Z);
    assert!(d_huge.is_finite() && d_huge > 1.0e38);
}

#[test]
fn issue_310_pivot_invariant_translucent_order_across_refraction_alpha_multiview_and_planar() {
    use crate::mesh::{MeshData, Vertex};

    #[allow(clippy::too_many_arguments)]
    fn push_quad(
        frame: &mut Frame,
        id: u64,
        label: &str,
        world_center: Vec3,
        pivot_x_offset: f32,
        half_extent: f32,
        double_sided: bool,
        mat: Material,
    ) {
        let r = half_extent;
        let vertices = [[-r, -r], [r, -r], [r, r], [-r, r]]
            .into_iter()
            .map(|[a, b]| Vertex::new([a - pivot_x_offset, b, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0]))
            .collect();
        let indices = if double_sided {
            vec![0, 1, 2, 0, 2, 3, 0, 2, 1, 0, 3, 2]
        } else {
            vec![0, 1, 2, 0, 2, 3]
        };
        frame
            .custom_meshes
            .insert(label.into(), MeshData { vertices, indices });
        frame.instances.push(
            Instance::new(
                id,
                label,
                Primitive::Custom(label.into()),
                Vec3::new(
                    world_center.x + pivot_x_offset,
                    world_center.y,
                    world_center.z,
                ),
                mat,
            )
            .with_cast_shadow(false),
        );
    }

    fn base_frame(hdr: bool, fov_y_deg: f32) -> Frame {
        let mut f = Frame {
            camera: Camera {
                eye: 4.0 * Vec3::Z,
                target: Vec3::ZERO,
                up: Vec3::Y,
                fov_y_deg,
                near: 0.1,
                far: 50.0,
            },
            ..Default::default()
        };
        f.post_fx.hdr_pipeline = hdr;
        f.sun.intensity = 0.0;
        f.sun.casts_shadow = false;
        f.environment.ambient_intensity = 0.0;
        f.environment.fog_density = 0.0;
        f
    }

    let mut renderer = new_test_renderer(160, 160);

    // 1. Exact Issue #310 repro across transmissive (Pass 1a/1b) and alpha-blended (HDR & SDR)
    //    sheets plus opaque control across all 5 local origins, and swapped-depth positive control.
    let build_repro = |hdr: bool, factor: f32, alpha: f32, front_z: f32, pivot_x: f32| {
        let mut f = base_frame(hdr, 56.0);
        push_quad(
            &mut f,
            1,
            "back",
            Vec3::new(0.0, 0.0, -1.0),
            0.0,
            4.0,
            false,
            Material::emissive(0.0, 0.0, 0.25, 1.0),
        );
        let mut pane_mat = Material::matte(0.0, 0.0, 0.0, 0.3);
        if factor > 0.0 {
            pane_mat = pane_mat.with_transmission(TransmissionConfig::new(factor, 1.333, 0.05));
        } else {
            pane_mat.albedo[3] = 0.75;
        }
        push_quad(&mut f, 2, "pane", Vec3::ZERO, 0.0, 3.0, false, pane_mat);
        let mut front_mat = Material::emissive(1.0, 0.0, 0.0, 1.0);
        front_mat.albedo[3] = alpha;
        push_quad(
            &mut f,
            3,
            "front",
            Vec3::new(0.0, 0.0, front_z),
            pivot_x,
            0.5,
            false,
            front_mat,
        );
        f
    };

    for (hdr, factor, alpha) in [
        (true, 1.0_f32, 0.75_f32),
        (true, 0.0, 0.75),
        (false, 0.0, 0.75),
        (true, 1.0, 1.0),
        (true, 0.0, 1.0),
    ] {
        let mut baseline = None::<[u8; 4]>;
        for pivot_x in [0.0_f32, 2.5, 2.75, 4.0, 0.0] {
            let f = build_repro(hdr, factor, alpha, 1.0, pivot_x);
            let img = renderer.render(&f).expect("render #310 repro");
            if hdr && factor > 0.0 {
                assert_eq!(renderer.last_render_stats().unwrap().refraction_passes, 1);
            }
            let px = img.pixel(80, 80).unwrap();
            if let Some(base) = baseline {
                assert_eq!(
                    px, base,
                    "pivot_x={pivot_x} changed center pixel (hdr={hdr}, factor={factor}, alpha={alpha}): got {px:?}, baseline {base:?}"
                );
            } else {
                baseline = Some(px);
            }
        }
        let front_px = baseline.unwrap();
        let min_red = if hdr { 180 } else { 150 };
        assert!(
            front_px[0] >= min_red && front_px[0] > front_px[2] + 80,
            "front red patch must remain visible in front of pane (hdr={hdr}, factor={factor}, alpha={alpha}): {front_px:?}"
        );

        // Positive control: physically moving the patch behind the pane reverses draw order
        // identically for both pivot_x = 0.0 and pivot_x = 4.0.
        if alpha < 1.0 {
            let back_p0 = renderer
                .render(&build_repro(hdr, factor, alpha, -0.5, 0.0))
                .expect("render swapped depth pivot 0")
                .pixel(80, 80)
                .unwrap();
            let back_p4 = renderer
                .render(&build_repro(hdr, factor, alpha, -0.5, 4.0))
                .expect("render swapped depth pivot 4")
                .pixel(80, 80)
                .unwrap();
            assert_eq!(
                back_p0, back_p4,
                "swapped-depth center pixel must also be pivot-invariant"
            );
            if factor > 0.0 {
                assert!(
                    back_p0[0] <= 10 && back_p0[2] >= 100,
                    "transmissive pane must cover red patch when patch is physically behind it: {back_p0:?}"
                );
            } else {
                assert!(
                    front_px[0] > back_p0[0].saturating_add(40),
                    "ordinary alpha pane must attenuate red patch when placed in front of it: front={front_px:?}, behind={back_p0:?}"
                );
            }
        }
    }

    // 2. Off-axis parallel-plane check: red patch physically at (2.8, 0, 1.0) in front of z = 0
    //    transmissive pane (Euclidean d^2 = 16.84 > 16.0, view-plane depth 3.0 < 4.0).
    let mut off_axis = base_frame(true, 100.0);
    push_quad(
        &mut off_axis,
        1,
        "back",
        Vec3::new(0.0, 0.0, -1.0),
        0.0,
        8.0,
        false,
        Material::emissive(0.0, 0.0, 0.25, 1.0),
    );
    push_quad(
        &mut off_axis,
        2,
        "pane",
        Vec3::ZERO,
        0.0,
        6.0,
        false,
        Material::matte(0.0, 0.0, 0.0, 0.3)
            .with_transmission(TransmissionConfig::new(1.0, 1.333, 0.05)),
    );
    let mut front_alpha = Material::emissive(1.0, 0.0, 0.0, 1.0);
    front_alpha.albedo[3] = 0.75;
    push_quad(
        &mut off_axis,
        3,
        "front_off_axis",
        Vec3::new(2.8, 0.0, 1.0),
        0.0,
        0.4,
        false,
        front_alpha,
    );
    let off_axis_img = renderer.render(&off_axis).expect("render off-axis check");
    // At fov_y = 100 deg, depth = 3.0: half-width = 3 * tan(50 deg) ≈ 3.575, so x = 2.8 maps to px ≈ 142.
    let off_px = off_axis_img.pixel(142, 80).unwrap();
    assert!(
        off_px[0] >= 180 && off_px[0] > off_px[2] + 80,
        "view-plane depth sort must keep off-axis parallel front patch in front of pane, got {off_px:?}"
    );

    // 3. Per-view MultiviewCapture reversal with asymmetric offset pivots so the pre-fix
    //    Euclidean distance sort would invert `from_plus_z` under `(5.0, 0.0)` and invert
    //    `from_minus_z` under `(0.0, 5.0)`.
    let build_mv_frame = |red_pivot_x: f32, green_pivot_x: f32| {
        let mut f = base_frame(true, 56.0);
        let mut red_m = Material::emissive(1.0, 0.0, 0.0, 1.0);
        red_m.albedo[3] = 0.75;
        let mut green_m = Material::emissive(0.0, 1.0, 0.0, 1.0);
        green_m.albedo[3] = 0.75;
        push_quad(
            &mut f,
            1,
            "red_plus_z",
            Vec3::new(0.0, 0.0, 1.0),
            red_pivot_x,
            1.5,
            true,
            red_m,
        );
        push_quad(
            &mut f,
            2,
            "green_minus_z",
            Vec3::new(0.0, 0.0, -1.0),
            green_pivot_x,
            1.5,
            true,
            green_m,
        );
        f
    };
    let mv_cfg = MultiviewConfig {
        selection: InstanceSelection::IdRange(1..=2),
        isolate: false,
        width: 160,
        height: 160,
        cols: 2,
        pad: 0,
        max_ticks: 2,
        views: vec![
            ViewSpec {
                name: "from_plus_z".into(),
                camera: ViewCamera::Absolute(Camera {
                    eye: Vec3::new(0.0, 0.0, 4.0),
                    target: Vec3::ZERO,
                    up: Vec3::Y,
                    fov_y_deg: 56.0,
                    near: 0.1,
                    far: 20.0,
                }),
            },
            ViewSpec {
                name: "from_minus_z".into(),
                camera: ViewCamera::Absolute(Camera {
                    eye: Vec3::new(0.0, 0.0, -4.0),
                    target: Vec3::ZERO,
                    up: Vec3::Y,
                    fov_y_deg: 56.0,
                    near: 0.1,
                    far: 20.0,
                }),
            },
        ],
    };
    let mut mv_zero = MultiviewCapture::new(mv_cfg.clone()).expect("mv zero");
    mv_zero
        .capture_frame(&mut renderer, &build_mv_frame(0.0, 0.0))
        .expect("capture mv zero");
    let out_zero = mv_zero.finish().expect("finish mv zero");
    let view_a_zero = out_zero.sheet.pixel(80, 80).unwrap();
    let view_b_zero = out_zero.sheet.pixel(240, 80).unwrap();

    for (red_px, green_px) in [(5.0_f32, 0.0_f32), (0.0, 5.0)] {
        let mut mv_shift = MultiviewCapture::new(mv_cfg.clone()).expect("mv shift");
        mv_shift
            .capture_frame(&mut renderer, &build_mv_frame(red_px, green_px))
            .expect("capture mv shift");
        let out_shift = mv_shift.finish().expect("finish mv shift");

        let view_a_shift = out_shift.sheet.pixel(80, 80).unwrap();
        let view_b_shift = out_shift.sheet.pixel(240, 80).unwrap();
        assert_eq!(
            view_a_zero, view_a_shift,
            "+Z multiview diverged for pivots ({red_px}, {green_px})"
        );
        assert_eq!(
            view_b_zero, view_b_shift,
            "-Z multiview diverged for pivots ({red_px}, {green_px})"
        );
        assert!(
            view_a_shift[0] > view_a_shift[1].saturating_add(40),
            "+Z view must draw red in front of green for ({red_px}, {green_px}): {view_a_shift:?}"
        );
        assert!(
            view_b_shift[1] > view_b_shift[0].saturating_add(40),
            "-Z view must draw green in front of red for ({red_px}, {green_px}): {view_b_shift:?}"
        );
    }

    // 4. Pass 0r planar reflection: pivot-invariant order along the mirrored view direction
    //    for both floor (`eye.y > plane_y`) and ceiling (`eye.y < plane_y`) mirrors, plus
    //    swapped-depth positive controls.
    let build_planar = |side_sign: f32, red_first: bool, pivot_x: f32| {
        let mut f = Frame {
            camera: Camera {
                eye: Vec3::new(0.0, 2.0 * side_sign, 4.0),
                target: Vec3::ZERO,
                up: Vec3::Y,
                fov_y_deg: 50.0,
                near: 0.1,
                far: 40.0,
            },
            ..Default::default()
        };
        f.post_fx.hdr_pipeline = true;
        f.sun.intensity = 0.0;
        f.sun.casts_shadow = false;
        f.environment.ambient_intensity = 0.0;
        f.environment.fog_density = 0.0;
        f.planar_reflection = Some(PlanarReflectionConfig::new(0.0));
        let mut mirror = Material::matte(1.0, 1.0, 1.0, 0.04);
        mirror.metallic = 1.0;
        mirror.reflection_strength = 1.0;
        f.instances.push(
            Instance::new(
                1,
                "mirror",
                Primitive::Cube {
                    half_extents: Vec3::new(8.0, 0.05, 8.0),
                },
                Vec3::new(0.0, -0.05 * side_sign, 0.0),
                mirror,
            )
            .with_cast_shadow(false),
        );
        let mut red_m = Material::emissive(1.0, 0.0, 0.0, 1.0);
        red_m.albedo[3] = 0.75;
        let mut green_m = Material::emissive(0.0, 1.0, 0.0, 1.0);
        green_m.albedo[3] = 0.75;
        let (near_pos, far_pos) = (
            Vec3::new(0.0, 1.0 * side_sign, -2.0),
            Vec3::new(0.0, 2.0 * side_sign, -4.0),
        );
        let (red_pos, green_pos) = if red_first {
            (near_pos, far_pos)
        } else {
            (far_pos, near_pos)
        };
        push_quad(&mut f, 2, "red_refl", red_pos, pivot_x, 1.6, true, red_m);
        push_quad(&mut f, 3, "green_refl", green_pos, 0.0, 2.4, true, green_m);
        f
    };
    for side_sign in [1.0_f32, -1.0_f32] {
        let refl_p0 = renderer
            .render(&build_planar(side_sign, true, 0.0))
            .expect("render planar pivot 0")
            .pixel(80, 80)
            .unwrap();
        assert_eq!(renderer.last_render_stats().unwrap().reflection_passes, 1);
        let refl_p6 = renderer
            .render(&build_planar(side_sign, true, 6.0))
            .expect("render planar pivot 6")
            .pixel(80, 80)
            .unwrap();
        let refl_swapped = renderer
            .render(&build_planar(side_sign, false, 6.0))
            .expect("render planar swapped")
            .pixel(80, 80)
            .unwrap();
        assert_eq!(
            refl_p0, refl_p6,
            "planar reflection Pass 0r order must be pivot-invariant (side_sign={side_sign})"
        );
        assert!(
            refl_p6[0] > refl_p6[1].saturating_add(40),
            "nearer reflected red sheet must dominate in mirror (side_sign={side_sign}): {refl_p6:?}"
        );
        assert!(
            refl_swapped[1] > refl_swapped[0].saturating_add(40),
            "swapped reflected green sheet must dominate in mirror (side_sign={side_sign}): {refl_swapped:?}"
        );
    }

    // 5. Reflection probe cubemap bake: pivot-invariant order along the cubemap face forward axis,
    //    with an earlier excluded instance locking `world_aabbs`/`draw_items` alignment plus a
    //    swapped-depth positive control.
    let build_probe_scene = |red_first: bool, pivot_x: f32| {
        let mut f = base_frame(true, 90.0);
        // Earlier instance excluded by `with_exclude_ids([99])` so post-retain indices shift.
        f.instances.push(
            Instance::new(
                99,
                "excluded_blocker",
                Primitive::Cube {
                    half_extents: Vec3::splat(0.5),
                },
                Vec3::new(0.0, 0.0, 0.5),
                Material::emissive(0.0, 0.0, 1.0, 1.0),
            )
            .with_cast_shadow(false),
        );
        let mut red_m = Material::emissive(1.0, 0.0, 0.0, 1.0);
        red_m.albedo[3] = 0.75;
        let mut green_m = Material::emissive(0.0, 1.0, 0.0, 1.0);
        green_m.albedo[3] = 0.75;
        let (red_z, green_z) = if red_first { (1.0, 2.0) } else { (2.0, 1.0) };
        push_quad(
            &mut f,
            1,
            "probe_red",
            Vec3::new(0.0, 0.0, red_z),
            pivot_x,
            2.5,
            true,
            red_m,
        );
        push_quad(
            &mut f,
            2,
            "probe_green",
            Vec3::new(0.0, 0.0, green_z),
            0.0,
            2.5,
            true,
            green_m,
        );
        f
    };
    let spec = ReflectionProbeBakeSpec::new(Vec3::ZERO)
        .with_face_size(32)
        .with_probe_size(16)
        .with_mip_levels(2)
        .with_exclude_ids([99]);
    let probe_p0 = renderer
        .bake_reflection_probe(&build_probe_scene(true, 0.0), &spec)
        .expect("bake probe pivot 0");
    let probe_p5 = renderer
        .bake_reflection_probe(&build_probe_scene(true, 5.0), &spec)
        .expect("bake probe pivot 5");
    let probe_swapped = renderer
        .bake_reflection_probe(&build_probe_scene(false, 5.0), &spec)
        .expect("bake probe swapped");
    let sample_p0 = probe_p0.sample_linear(Vec3::Z, 0.0);
    let sample_p5 = probe_p5.sample_linear(Vec3::Z, 0.0);
    let sample_swapped = probe_swapped.sample_linear(Vec3::Z, 0.0);
    for ch in 0..3 {
        assert!(
            (sample_p0[ch] - sample_p5[ch]).abs() <= 1e-3,
            "probe bake +Z face ch {ch} diverged across pivots: p0={sample_p0:?}, p5={sample_p5:?}"
        );
    }
    assert!(
        sample_p5[0] > sample_p5[1] + 0.3 && sample_p5[2] < 0.05,
        "probe bake +Z face must exclude id=99 and sort closer red sheet in front of green: {sample_p5:?}"
    );
    assert!(
        sample_swapped[1] > sample_swapped[0] + 0.3 && sample_swapped[2] < 0.05,
        "probe bake +Z face swapped control must sort closer green sheet in front of red: {sample_swapped:?}"
    );
}

#[test]
fn issue_334_refraction_edge_shortening_across_four_edges_motion_and_controls() {
    // 1. Exact Issue #334 reproducer (640 x 360, two horizontal planes, flat normal,
    //    luminous z-stripes beneath a clear refractive sheet).
    let mut r = new_test_renderer(640, 360);
    let make_repro = |target_y: f32, up: Vec3, sky_blue: f32, pure_red_stripes: bool| -> Frame {
        let mut f = Frame {
            camera: Camera {
                eye: Vec3::new(0.0, 1.7, 2.0),
                target: Vec3::new(0.0, target_y, -1.0),
                up,
                fov_y_deg: 64.0,
                near: 0.02,
                far: 70.0,
            },
            ..Frame::default()
        };
        f.environment.sky_top = [0.0, 0.0, sky_blue];
        f.environment.sky_horizon = [0.0, 0.0, sky_blue];
        f.environment.ground_color = [0.0, 0.0, 0.0];
        f.environment.ambient_intensity = 0.0;
        f.environment.fog_density = 0.0;
        f.sun.intensity = 0.0;
        f.sun.casts_shadow = false;
        f.post_fx.hdr_pipeline = true;
        let stripe_src = if pure_red_stripes {
            "fn eval_surface(in: SurfaceInput) -> SurfaceOutput {\n\
               var o = surface_output_from_input(in);\n\
               o.emissive = vec3f(0.62 + 0.60 * sin(in.world_pos.z * 160.0), 0.0, 0.0);\n\
               return o;\n\
             }"
        } else {
            "fn eval_surface(in: SurfaceInput) -> SurfaceOutput {\n\
               var o = surface_output_from_input(in);\n\
               o.emissive = vec3f(0.62 + 0.60 * sin(in.world_pos.z * 160.0));\n\
               return o;\n\
             }"
        };
        f.surface_shaders
            .insert(1, SurfaceShaderData::new(stripe_src).unwrap());
        f.instances.push(Instance::new(
            1,
            "stripes",
            Primitive::plane(15.0, 15.0),
            Vec3::new(0.0, -0.75, 0.0),
            Material::matte(0.0, 0.0, 0.0, 1.0).with_surface_shader(1, [[0.0; 4]; 4]),
        ));
        f.instances.push(Instance::new(
            2,
            "sheet",
            Primitive::plane(15.0, 15.0),
            Vec3::ZERO,
            Material::matte(0.0, 0.0, 0.0, 0.14),
        ));
        f
    };

    // CPU mirror of `sample_refraction` on the horizontal water plane `y = 0` (`n = +Y`).
    // Returns `(raw_x, raw_y, short_x, short_y, delta_x, delta_y, headroom_x, headroom_y)`
    // in texel-center coordinates for pixel `(px, py)`.
    let predict_water_refraction_xy =
        |cam: &Camera, width: u32, height: u32, px: u32, py: u32, ior: f32, thickness: f32| {
            use scrim_math::dmath;
            let vp = cam.view_projection(width, height);
            let fwd = (cam.target - cam.eye).normalize();
            let right = fwd.cross(cam.up.normalize()).normalize();
            let cam_up = right.cross(fwd);
            let half_rad = (cam.fov_y_deg * 0.5) * (std::f32::consts::PI / 180.0);
            let (sin_h, cos_h) = dmath::sin_cos(half_rad);
            let tan_half = sin_h / cos_h;
            let aspect = (width as f32) / (height.max(1) as f32);

            let base_u = (px as f32 + 0.5) / width as f32;
            let base_v = (py as f32 + 0.5) / height as f32;
            let ndc_x = base_u * 2.0 - 1.0;
            let ndc_y = 1.0 - base_v * 2.0;
            let ray_dir = (fwd + right * (ndc_x * aspect * tan_half) + cam_up * (ndc_y * tan_half))
                .normalize();
            let t_plane = -cam.eye.y / ray_dir.y;
            assert!(t_plane > 0.0, "ray at ({px}, {py}) did not hit y=0 plane");
            let world_pos = cam.eye + ray_dir * t_plane;

            let v = (cam.eye - world_pos).normalize();
            let n = Vec3::Y;
            assert!(
                n.dot(v) >= 0.05,
                "grazing view at ({px}, {py}) would trigger n_push in shader.wgsl"
            );
            let eta = 1.0 / ior;
            let inc = -v;
            let cos_i = n.dot(inc);
            let k = 1.0 - eta * eta * (1.0 - cos_i * cos_i);
            assert!(k > 0.0, "unexpected total internal reflection");
            let refr_dir = (eta * inc - (eta * cos_i + k.sqrt()) * n).normalize();
            let refr_world = world_pos + refr_dir * thickness;
            let refr_clip = vp * refr_world.extend(1.0);
            assert!(refr_clip.w > 1e-4);
            let cand_u = 0.5 + 0.5 * (refr_clip.x / refr_clip.w);
            let cand_v = 0.5 - 0.5 * (refr_clip.y / refr_clip.w);
            assert!(
                cand_u.is_finite() && cand_v.is_finite(),
                "predicted cand_uv must be finite at ({px}, {py})"
            );

            let shorten_axis = |base: f32, cand: f32, dim: u32| -> (f32, f32, f32, f32) {
                let d_f = dim as f32;
                let half_tex = 0.5 / d_f;
                let delta = dmath::clamp(cand, -1e4, 1e4) - base;
                let disp_abs = delta.abs();
                let headroom = if delta >= 0.0 {
                    dmath::max((1.0 - half_tex) - base, 0.0)
                } else {
                    dmath::max(base - half_tex, 0.0)
                };
                let x = headroom / dmath::max(2.0 * disp_abs, 1e-7);
                let knee = dmath::max(0.5 - (x - 1.0).abs(), 0.0);
                let edge_scale = if disp_abs > 1e-7 {
                    dmath::clamp(dmath::min(x, 1.0) - 0.5 * knee * knee, 0.0, 1.0)
                } else {
                    0.0
                };
                let adj = if headroom >= 3.0 * disp_abs {
                    cand
                } else {
                    base + delta * edge_scale
                };
                let refr = dmath::clamp(adj, half_tex, 1.0 - half_tex);
                (
                    cand * d_f - 0.5,
                    refr * d_f - 0.5,
                    delta * d_f,
                    headroom * d_f,
                )
            };

            let (raw_x, short_x, delta_x, headroom_x) = shorten_axis(base_u, cand_u, width);
            let (raw_y, short_y, delta_y, headroom_y) = shorten_axis(base_v, cand_v, height);
            (
                raw_x, raw_y, short_x, short_y, delta_x, delta_y, headroom_x, headroom_y,
            )
        };

    let srgb_u8_to_lin = |c: u8| -> f32 {
        let s = f32::from(c) / 255.0;
        if s <= 0.04045 {
            s / 12.92
        } else {
            scrim_math::dmath::powf((s + 0.055) / 1.055, 2.4)
        }
    };
    let lin_to_srgb_f32 = |l: f32| -> f32 {
        let c = scrim_math::dmath::clamp(l, 0.0, 1.0);
        let s = if c <= 0.0031308 {
            c * 12.92
        } else {
            1.055 * scrim_math::dmath::powf(c, 1.0 / 2.4) - 0.055
        };
        s * 255.0
    };
    // Decodes adjacent sRGB `u8` samples to linear light, linearly interpolates, and re-encodes
    // to sRGB `[0.0, 255.0]` for apples-to-apples comparison against rendered `u8` pixels.
    let sample_ch_srgb_linear_interp_y =
        |img: &RenderedImage, x: u32, y_f: f32, ch: usize| -> f32 {
            let max_y = (img.height() - 1) as f32;
            let yc = scrim_math::dmath::clamp(y_f, 0.0, max_y);
            let y0 = yc.floor() as u32;
            let y1 = (y0 + 1).min(img.height() - 1);
            let frac = yc - y0 as f32;
            let c0 = srgb_u8_to_lin(img.pixel(x, y0).unwrap()[ch]);
            let c1 = srgb_u8_to_lin(img.pixel(x, y1).unwrap()[ch]);
            lin_to_srgb_f32(c0 * (1.0 - frac) + c1 * frac)
        };
    let sample_ch_srgb_bilinear_xy = |img: &RenderedImage, x_f: f32, y_f: f32, ch: usize| -> f32 {
        let max_x = (img.width() - 1) as f32;
        let max_y = (img.height() - 1) as f32;
        let xc = scrim_math::dmath::clamp(x_f, 0.0, max_x);
        let yc = scrim_math::dmath::clamp(y_f, 0.0, max_y);
        let x0 = xc.floor() as u32;
        let y0 = yc.floor() as u32;
        let x1 = (x0 + 1).min(img.width() - 1);
        let y1 = (y0 + 1).min(img.height() - 1);
        let fx = xc - x0 as f32;
        let fy = yc - y0 as f32;
        let c00 = srgb_u8_to_lin(img.pixel(x0, y0).unwrap()[ch]);
        let c10 = srgb_u8_to_lin(img.pixel(x1, y0).unwrap()[ch]);
        let c01 = srgb_u8_to_lin(img.pixel(x0, y1).unwrap()[ch]);
        let c11 = srgb_u8_to_lin(img.pixel(x1, y1).unwrap()[ch]);
        let top = c00 * (1.0 - fx) + c10 * fx;
        let bot = c01 * (1.0 - fx) + c11 * fx;
        lin_to_srgb_f32(top * (1.0 - fy) + bot * fy)
    };

    // Returns `(trailing_edge_flat_run, max_contiguous_flat_run)` over `samples`, where two
    // adjacent samples count as flat when `abs_diff <= 1`.
    let flat_run_stats = |samples: &[u8]| -> (usize, usize) {
        let edge_val = samples[samples.len() - 1];
        let trailing = samples
            .iter()
            .rev()
            .take_while(|&&v| v.abs_diff(edge_val) <= 1)
            .count();
        let mut best = 1usize;
        let mut cur = 1usize;
        for w in samples.windows(2) {
            if w[0].abs_diff(w[1]) <= 1 {
                cur += 1;
                best = best.max(cur);
            } else {
                cur = 1;
            }
        }
        (trailing, best)
    };

    let mut f = make_repro(1.25, Vec3::Y, 0.0, false);
    let mut ctrl_ior1_img = None;
    let mut ctrl_thick0_img = None;
    let mut refr_014_img = None;
    let mut refr_028_img = None;

    for (ior, thickness) in [
        (1.0_f32, 0.14_f32),
        (1.333, 0.0),
        (1.333, 0.035),
        (1.333, 0.14),
        (1.333, 0.28),
    ] {
        f.instances[1].material.transmission = TransmissionConfig::new(1.0, ior, thickness);
        let im = r.render(&f).expect("render Issue #334 case");
        let bottom: Vec<u8> = (326..360).map(|y| im.pixel(320, y).unwrap()[0]).collect();
        let edge_tail = &bottom[bottom.len() - 12..];
        let (flat, max_tail_flat) = flat_run_stats(edge_tail);
        let min_r = *edge_tail.iter().min().unwrap();
        let max_r = *edge_tail.iter().max().unwrap();
        assert!(
            flat <= 2 && max_tail_flat <= 3,
            "ior={ior} thickness={thickness}: bottom edge flattened (trailing={flat}, max_tail={max_tail_flat}): {bottom:?}"
        );
        assert!(
            max_r.saturating_sub(min_r) >= 40,
            "ior={ior} thickness={thickness}: bottom 12 rows lost stripe variation ({min_r}..={max_r}): {edge_tail:?}"
        );
        if (ior - 1.0).abs() < 1e-6 {
            ctrl_ior1_img = Some(im);
        } else if thickness == 0.0 {
            ctrl_thick0_img = Some(im);
        } else if (thickness - 0.14).abs() < 1e-6 {
            refr_014_img = Some(im);
        } else if (thickness - 0.28).abs() < 1e-6 {
            refr_028_img = Some(im);
        }
    }

    // Unit-IOR control (1.0, 0.14) must match (1.0, 0.0) bit-for-bit (zero displacement),
    // and zero-thickness (1.333, 0.0) keeps exact un-displaced stripe phase with dielectric
    // Fresnel transmission attenuation (`<= ctrl_ior1`).
    let ctrl_ior1 = ctrl_ior1_img.unwrap();
    let ctrl_thick0 = ctrl_thick0_img.unwrap();
    let refr_014 = refr_014_img.unwrap();
    let refr_028 = refr_028_img.unwrap();
    f.instances[1].material.transmission = TransmissionConfig::new(1.0, 1.0, 0.0);
    let ctrl_ior1_t0 = r.render(&f).expect("render (1.0, 0.0) control");
    assert!(
        ctrl_ior1.rgba() == ctrl_ior1_t0.rgba(),
        "unit-IOR refraction must remain bit-identical across thicknesses"
    );
    for y in 260..360u32 {
        let r_ior1 = ctrl_ior1.pixel(320, y).unwrap()[0];
        let r_t0 = ctrl_thick0.pixel(320, y).unwrap()[0];
        assert!(
            r_t0 <= r_ior1.saturating_add(1),
            "row {y}: Fresnel-attenuated thickness=0 control ({r_t0}) exceeded unit-IOR ({r_ior1})"
        );
    }

    // Discriminating exact interior Snell check: for rows well inside the viewport
    // (`headroom >= 3 * |delta|`), rendered pixels MUST match the full 1.0x Snell-shifted
    // `ctrl_thick0` closely and clearly reject both 0.5x shortened and 0.0x unshifted hypotheses.
    // On the high-frequency `sin(z * 160)` reproducer (~1 cycle/px), pre-tonemap linear HDR
    // bilinear filtering differs slightly from post-tonemap interpolation, so we verify both
    // the high-frequency reproducer AND a smooth `sin(z * 24)` stripe field (tight <= 3 LSB)
    // across BOTH the unshortened interior AND the C^1 border-shortening strip (`+delta` bottom
    // and `-delta` top, including dedicated quadratic-knee C^0 / half-knee comparators).
    for (label, thickness, img, row_range) in [
        ("thickness=0.14", 0.14_f32, &refr_014, 260..305u32),
        ("thickness=0.28", 0.28_f32, &refr_028, 260..295u32),
    ] {
        let mut sum_full = 0.0_f32;
        let mut sum_half = 0.0_f32;
        let mut sum_zero = 0.0_f32;
        let count = row_range.len() as f32;
        for y in row_range {
            let (_, raw_y, _, short_y, _, delta_y, _, headroom_y) =
                predict_water_refraction_xy(&f.camera, 640, 360, 320, y, 1.333, thickness);
            assert!(
                headroom_y >= 3.0 * delta_y.abs() && (short_y - raw_y).abs() < 1e-4,
                "{label} row {y} unexpectedly inside border knee (headroom={headroom_y}, delta={delta_y})"
            );
            let actual = f32::from(img.pixel(320, y).unwrap()[0]);
            let pred_full = sample_ch_srgb_linear_interp_y(&ctrl_thick0, 320, raw_y, 0);
            let pred_half =
                sample_ch_srgb_linear_interp_y(&ctrl_thick0, 320, y as f32 + 0.5 * delta_y, 0);
            let pred_zero = f32::from(ctrl_thick0.pixel(320, y).unwrap()[0]);
            sum_full += (actual - pred_full).abs();
            sum_half += (actual - pred_half).abs();
            sum_zero += (actual - pred_zero).abs();
        }
        let mae_full = sum_full / count;
        let mae_half = sum_half / count;
        let mae_zero = sum_zero / count;
        assert!(
            mae_full <= 10.0,
            "{label}: high-freq interior refraction deviated from 1.0x Snell shift (mae_full={mae_full:.2}, mae_half={mae_half:.2}, mae_zero={mae_zero:.2})"
        );
        assert!(
            mae_half >= 30.0 && mae_half >= mae_full * 4.0 && mae_zero >= 35.0,
            "{label}: high-freq interior check failed to discriminate 1.0x vs 0.5x/0.0x (mae_full={mae_full:.2}, mae_half={mae_half:.2}, mae_zero={mae_zero:.2})"
        );
    }
    {
        let smooth_src = "fn eval_surface(in: SurfaceInput) -> SurfaceOutput {\n\
                            var o = surface_output_from_input(in);\n\
                            o.emissive = vec3f(0.45 + 0.40 * sin(in.world_pos.z * 24.0));\n\
                            return o;\n\
                          }";
        let mut sf = make_repro(1.25, Vec3::Y, 0.0, false);
        sf.surface_shaders
            .insert(1, SurfaceShaderData::new(smooth_src).unwrap());
        sf.instances[1].material.transmission = TransmissionConfig::new(1.0, 1.333, 0.0);
        let smooth_t0 = r.render(&sf).expect("render smooth thick=0 ref");
        sf.instances[1].material.transmission = TransmissionConfig::new(1.0, 1.333, 0.28);
        let smooth_028 = r.render(&sf).expect("render smooth thick=0.28");

        // Interior (`headroom >= 3 * |delta|`): exact 1.0x Snell shift within <= 3 LSB.
        let rows = 260..295u32;
        let count = rows.len() as f32;
        let (mut sum_full, mut sum_half, mut sum_zero) = (0.0_f32, 0.0_f32, 0.0_f32);
        for y in rows {
            let (_, raw_y, _, short_y, _, delta_y, _, headroom_y) =
                predict_water_refraction_xy(&sf.camera, 640, 360, 320, y, 1.333, 0.28);
            assert!(headroom_y >= 3.0 * delta_y.abs() && (short_y - raw_y).abs() < 1e-4);
            let actual = f32::from(smooth_028.pixel(320, y).unwrap()[0]);
            sum_full += (actual - sample_ch_srgb_linear_interp_y(&smooth_t0, 320, raw_y, 0)).abs();
            sum_half += (actual
                - sample_ch_srgb_linear_interp_y(&smooth_t0, 320, y as f32 + 0.5 * delta_y, 0))
            .abs();
            sum_zero += (actual - f32::from(smooth_t0.pixel(320, y).unwrap()[0])).abs();
        }
        let (mae_full, mae_half, mae_zero) = (sum_full / count, sum_half / count, sum_zero / count);
        assert!(
            mae_full <= 3.0 && mae_half >= 20.0 && mae_zero >= 30.0,
            "smooth interior Snell check must match 1.0x within 3 LSB and reject 0.5x/0.0x (mae_full={mae_full:.2}, mae_half={mae_half:.2}, mae_zero={mae_zero:.2})"
        );

        // Border-strip & quadratic-knee GPU curve check (`thickness = 0.90` yields `|delta| ~ 30 px`
        // so the quadratic knee peak `0.125 * |delta| ~ 3.8 px` spans dozens of smooth rows):
        // proves the GPU executes BOTH the `0.5x` border ramp AND the exact `-0.5 * knee^2`
        // quadratic knee across `+delta` (bottom) and `-delta` (top), decisively rejecting
        // disabled (`base_uv`), hard-clamped, `0.25x`-slope, `C^0` (deleted knee), and half-knee
        // (`-0.25 * knee^2`) mutations.
        let verify_smooth_knee = |label: &str,
                                  cam: &Camera,
                                  ref_t0: &RenderedImage,
                                  refr_img: &RenderedImage,
                                  thickness: f32,
                                  strip_rows: std::ops::Range<u32>,
                                  expect_positive_delta: bool| {
            let mut n_strip = 0usize;
            let (mut s_short, mut s_zero, mut s_clamp, mut s_quarter) =
                (0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32);
            let mut n_knee = 0usize;
            let (mut k_short, mut k_c0, mut k_hk) = (0.0_f32, 0.0_f32, 0.0_f32);
            for y in strip_rows {
                let (_, raw_y, _, short_y, _, delta_y, _, headroom_y) =
                    predict_water_refraction_xy(cam, 640, 360, 320, y, 1.333, thickness);
                assert!(
                    (delta_y > 0.0) == expect_positive_delta,
                    "{label} row {y} had unexpected delta sign (delta={delta_y})"
                );
                if headroom_y >= 3.0 * delta_y.abs() {
                    continue;
                }
                n_strip += 1;
                let actual = f32::from(refr_img.pixel(320, y).unwrap()[0]);
                let disp_abs = delta_y.abs();
                let x_norm = headroom_y / scrim_math::dmath::max(2.0 * disp_abs, 1e-7);
                let x_q = headroom_y / scrim_math::dmath::max(4.0 * disp_abs, 1e-7);
                let quarter_y = y as f32 + delta_y * scrim_math::dmath::min(x_q, 1.0);
                let err_short =
                    (actual - sample_ch_srgb_linear_interp_y(ref_t0, 320, short_y, 0)).abs();
                s_short += err_short;
                s_zero += (actual - f32::from(ref_t0.pixel(320, y).unwrap()[0])).abs();
                s_clamp += (actual - sample_ch_srgb_linear_interp_y(ref_t0, 320, raw_y, 0)).abs();
                s_quarter +=
                    (actual - sample_ch_srgb_linear_interp_y(ref_t0, 320, quarter_y, 0)).abs();

                if (0.55..=1.45).contains(&x_norm) {
                    n_knee += 1;
                    let knee = scrim_math::dmath::max(0.5 - (x_norm - 1.0).abs(), 0.0);
                    let scale_c0 = scrim_math::dmath::min(x_norm, 1.0);
                    let scale_hk =
                        scrim_math::dmath::clamp(scale_c0 - 0.25 * knee * knee, 0.0, 1.0);
                    let c0_y = y as f32 + delta_y * scale_c0;
                    let hk_y = y as f32 + delta_y * scale_hk;
                    k_short += err_short;
                    k_c0 += (actual - sample_ch_srgb_linear_interp_y(ref_t0, 320, c0_y, 0)).abs();
                    k_hk += (actual - sample_ch_srgb_linear_interp_y(ref_t0, 320, hk_y, 0)).abs();
                }
            }
            assert!(
                n_strip >= 40 && n_knee >= 20,
                "{label}: expected >= 40 border-strip and >= 20 quadratic-knee rows (got strip={n_strip}, knee={n_knee})"
            );
            let (mae_short, mae_zero, mae_clamp, mae_quarter) = (
                s_short / n_strip as f32,
                s_zero / n_strip as f32,
                s_clamp / n_strip as f32,
                s_quarter / n_strip as f32,
            );
            let (knee_short, knee_c0, knee_hk) = (
                k_short / n_knee as f32,
                k_c0 / n_knee as f32,
                k_hk / n_knee as f32,
            );
            assert!(
                mae_short <= 2.5 && knee_short <= 2.5,
                "{label}: GPU border strip deviated from exact C^1 curve (mae_short={mae_short:.2}, knee_short={knee_short:.2})"
            );
            assert!(
                mae_zero >= 25.0
                    && mae_clamp >= 20.0
                    && mae_quarter >= 12.0
                    && mae_quarter >= mae_short * 4.0,
                "{label}: border strip failed to reject base_uv/hard-clamp/0.25x-slope (short={mae_short:.2}, zero={mae_zero:.2}, clamp={mae_clamp:.2}, quarter={mae_quarter:.2})"
            );
            assert!(
                knee_c0 >= 15.0
                    && knee_c0 >= knee_short * 5.0
                    && knee_hk >= 8.0
                    && knee_hk >= knee_short * 3.0,
                "{label}: quadratic-knee sub-band failed to reject C^0 / half-knee mutations (short={knee_short:.2}, c0={knee_c0:.2}, half_knee={knee_hk:.2})"
            );
        };
        sf.instances[1].material.transmission = TransmissionConfig::new(1.0, 1.333, 0.90);
        let smooth_090 = r.render(&sf).expect("render smooth thick=0.90");
        verify_smooth_knee(
            "bottom-knee (+delta)",
            &sf.camera,
            &smooth_t0,
            &smooth_090,
            0.90,
            265..358,
            true,
        );
        let mut sf_top = make_repro(1.25, -Vec3::Y, 0.0, false);
        sf_top
            .surface_shaders
            .insert(1, SurfaceShaderData::new(smooth_src).unwrap());
        sf_top.instances[1].material.transmission = TransmissionConfig::new(1.0, 1.333, 0.0);
        let smooth_top_t0 = r.render(&sf_top).expect("render smooth top thick=0 ref");
        sf_top.instances[1].material.transmission = TransmissionConfig::new(1.0, 1.333, 0.90);
        let smooth_top_090 = r.render(&sf_top).expect("render smooth top thick=0.90");
        verify_smooth_knee(
            "top-knee (-delta)",
            &sf_top.camera,
            &smooth_top_t0,
            &smooth_top_090,
            0.90,
            2..95,
            false,
        );
    }

    // 1b. Per-axis independence on non-square 640x360: tilted 45-deg camera near the right edge
    //     (`x = 620..638`, `y = 220`) pushes BOTH `delta_x > 0` and `delta_y > 0` strongly, while
    //     only X enters its border strip (`headroom_x < 3 * |delta_x|`) and Y stays strictly
    //     interior (`headroom_y >= 3 * |delta_y|`). A 2-channel orthogonal world-XZ stripe field
    //     proves X follows exact C^1 shortening while Y keeps exact unshortened `raw_y` (rejecting
    //     coupled isotropic `min(edge_scale_x, edge_scale_y)` mutations).
    {
        let ortho_src = "fn eval_surface(in: SurfaceInput) -> SurfaceOutput {\n\
                           var o = surface_output_from_input(in);\n\
                           o.emissive = vec3f(\n\
                             0.45 + 0.40 * sin(in.world_pos.x * 20.0),\n\
                             0.45 + 0.40 * sin(in.world_pos.z * 20.0),\n\
                             0.0,\n\
                           );\n\
                           return o;\n\
                         }";
        let mut af = make_repro(1.25, Vec3::new(1.0, 1.0, 0.0).normalize(), 0.0, false);
        af.surface_shaders
            .insert(1, SurfaceShaderData::new(ortho_src).unwrap());
        af.instances[1].material.transmission = TransmissionConfig::new(1.0, 1.333, 0.0);
        let ortho_t0 = r.render(&af).expect("render per-axis ortho thick=0 ref");
        af.instances[1].material.transmission = TransmissionConfig::new(1.0, 1.333, 0.35);
        let ortho_035 = r.render(&af).expect("render per-axis ortho thick=0.35");

        let y = 220u32;
        let mut n_asym = 0usize;
        let (mut sum_per_axis, mut sum_coupled, mut sum_zero) = (0.0_f32, 0.0_f32, 0.0_f32);
        for x in 620..638u32 {
            let (raw_x, raw_y, short_x, short_y, delta_x, delta_y, headroom_x, headroom_y) =
                predict_water_refraction_xy(&af.camera, 640, 360, x, y, 1.333, 0.35);
            assert!(
                delta_x > 5.0 && delta_y > 5.0,
                "asymmetric pixel ({x}, {y}) must have strong dual-axis displacement (dx={delta_x}, dy={delta_y})"
            );
            assert!(
                headroom_x < 3.0 * delta_x.abs()
                    && headroom_y >= 3.0 * delta_y.abs()
                    && (short_y - raw_y).abs() < 1e-4,
                "asymmetric pixel ({x}, {y}) must be in X-knee and Y-interior (hx={headroom_x}, dx={delta_x}, hy={headroom_y}, dy={delta_y})"
            );
            let scale_x = (short_x - x as f32) / delta_x;
            assert!(
                scale_x < 0.96 && (raw_x - short_x).abs() > 0.3,
                "expected active X shortening at ({x}, {y}): scale_x={scale_x}"
            );
            let coupled_y = y as f32 + delta_y * scale_x;
            let px = ortho_035.pixel(x, y).unwrap();
            let px_t0 = ortho_t0.pixel(x, y).unwrap();
            for ch in 0..2usize {
                let actual = f32::from(px[ch]);
                sum_per_axis +=
                    (actual - sample_ch_srgb_bilinear_xy(&ortho_t0, short_x, short_y, ch)).abs();
                sum_coupled +=
                    (actual - sample_ch_srgb_bilinear_xy(&ortho_t0, short_x, coupled_y, ch)).abs();
                sum_zero += (actual - f32::from(px_t0[ch])).abs();
            }
            n_asym += 2;
        }
        let mae_per_axis = sum_per_axis / n_asym as f32;
        let mae_coupled = sum_coupled / n_asym as f32;
        let mae_zero = sum_zero / n_asym as f32;
        assert!(
            mae_per_axis <= 3.5
                && mae_coupled >= 15.0
                && mae_coupled >= mae_per_axis * 4.0
                && mae_zero >= 20.0,
            "per-axis shortening check failed to match independent X-short/Y-exact or reject coupled isotropic scaling (per_axis={mae_per_axis:.2}, coupled={mae_coupled:.2}, zero={mae_zero:.2})"
        );
    }

    // 1c. Non-square extreme-aspect (640x64) X-axis `half_tex.x` verification: swapping
    //     `half_tex.y` (`0.5/64 -> 5 px` inward) into X would clamp the final 5 columns flat.
    {
        let mut r_wide = new_test_renderer(640, 64);
        let smooth_x_src = "fn eval_surface(in: SurfaceInput) -> SurfaceOutput {\n\
                              var o = surface_output_from_input(in);\n\
                              o.emissive = vec3f(0.45 + 0.40 * sin(in.world_pos.z * 60.0), 0.0, 0.0);\n\
                              return o;\n\
                            }";
        let mut wf = make_repro(1.25, Vec3::X, 4.0, true);
        wf.camera.fov_y_deg = 12.0;
        wf.surface_shaders
            .insert(1, SurfaceShaderData::new(smooth_x_src).unwrap());
        wf.instances[1].material.transmission = TransmissionConfig::new(1.0, 1.333, 0.0);
        let wide_t0 = r_wide.render(&wf).expect("render 640x64 thick=0 ref");
        wf.instances[1].material.transmission = TransmissionConfig::new(1.0, 1.333, 0.28);
        let wide_028 = r_wide.render(&wf).expect("render 640x64 thick=0.28");

        let y = 32u32;
        let opp_sky = wide_028.pixel(4, y).unwrap();
        assert!(
            opp_sky[2] >= 160,
            "640x64 right-edge test: opposite left sky must be vivid blue: {opp_sky:?}"
        );
        let tail_cols: Vec<u8> = (628..640u32)
            .map(|x| wide_028.pixel(x, y).unwrap()[0])
            .collect();
        let (trailing_flat, max_flat) = flat_run_stats(&tail_cols);
        assert!(
            trailing_flat <= 2 && max_flat <= 3,
            "640x64 right edge flattened (trailing={trailing_flat}, max={max_flat}): {tail_cols:?}"
        );
        let mut sum_exact = 0.0_f32;
        let mut sum_swapped = 0.0_f32;
        let cols = 630..640u32;
        for x in cols.clone() {
            let (raw_x, _, short_x, _, delta_x, _, headroom_x, _) =
                predict_water_refraction_xy(&wf.camera, 640, 64, x, y, 1.333, 0.28);
            assert!(
                delta_x > 2.0 && headroom_x < 3.0 * delta_x.abs(),
                "640x64 col {x} must be inside right-edge X knee (dx={delta_x}, hx={headroom_x})"
            );
            let actual = f32::from(wide_028.pixel(x, y).unwrap()[0]);
            // Hypothetical bug: using `half_tex.y = 0.5 / 64.0` (5 px from right edge) for X.
            let swapped_border = 640.0 * (1.0 - 0.5 / 64.0) - 0.5;
            let swapped_x = scrim_math::dmath::min(raw_x, swapped_border);
            sum_exact +=
                (actual - sample_ch_srgb_bilinear_xy(&wide_t0, short_x, y as f32, 0)).abs();
            sum_swapped +=
                (actual - sample_ch_srgb_bilinear_xy(&wide_t0, swapped_x, y as f32, 0)).abs();
        }
        let mae_exact = sum_exact / cols.len() as f32;
        let mae_swapped = sum_swapped / cols.len() as f32;
        assert!(
            mae_exact <= 3.5 && mae_swapped >= 15.0 && mae_swapped >= mae_exact * 4.0,
            "640x64 non-square X half_tex check failed (exact={mae_exact:.2}, swapped_y_half_tex={mae_swapped:.2})"
        );
    }

    // 2. Multi-step camera pitch sweep across the border knee: stripes must travel smoothly
    //    into the bottom edge without flat bands or stalls.
    let mut prev_strip: Option<Vec<u8>> = None;
    for target_y in [1.30_f32, 1.25, 1.20, 1.15, 1.10] {
        let mut pf = make_repro(target_y, Vec3::Y, 0.0, false);
        pf.instances[1].material.transmission = TransmissionConfig::new(1.0, 1.333, 0.14);
        let im = r.render(&pf).expect("render pitch sweep frame");
        let strip: Vec<u8> = (326..360).map(|y| im.pixel(320, y).unwrap()[0]).collect();
        let tail = &strip[strip.len() - 12..];
        let (flat, max_tail_flat) = flat_run_stats(tail);
        let min_r = *tail.iter().min().unwrap();
        let max_r = *tail.iter().max().unwrap();
        assert!(
            flat <= 2 && max_tail_flat <= 3,
            "pitch sweep target_y={target_y}: bottom edge flattened (trailing={flat}, max_tail={max_tail_flat}): {strip:?}"
        );
        assert!(
            max_r.saturating_sub(min_r) >= 40,
            "pitch sweep target_y={target_y}: bottom tail lost contrast ({min_r}..={max_r}): {tail:?}"
        );
        if let Some(prev) = &prev_strip {
            let mad = strip
                .iter()
                .zip(prev.iter())
                .map(|(&a, &b)| f32::from(a.abs_diff(b)))
                .sum::<f32>()
                / strip.len() as f32;
            assert!(
                mad >= 4.0,
                "pitch sweep target_y={target_y}: border strip stalled across camera motion (mad={mad:.2})"
            );
        }
        prev_strip = Some(strip);
    }

    // 3. All four screen edges, dual-axis 45° corner, extreme valid (ior=3.0, thickness=16.0),
    //    near-plane `|cand_uv| > 1e4` & `refr_clip.w <= 1e-4` crossing, and 1x1 render target:
    //    every border must retain stripe variation and NEVER wrap opposite-edge blue sky pixels.
    let mut r4 = new_test_renderer(320, 320);
    let edges: [(&str, Vec3); 4] = [
        ("bottom", Vec3::Y),
        ("top", -Vec3::Y),
        ("left", -Vec3::X),
        ("right", Vec3::X),
    ];
    for (edge_name, up) in edges {
        for target_y in [1.25_f32, 0.95_f32] {
            let mut ef = make_repro(target_y, up, 4.0, true);
            ef.instances[1].material.transmission = TransmissionConfig::new(1.0, 1.333, 0.22);
            let im = r4.render(&ef).expect("render 4-edge motion case");

            // Confirm opposite-edge sky is genuinely bright blue (non-vacuous non-wrap check).
            let opp_px = match edge_name {
                "bottom" => im.pixel(160, 4).unwrap(),
                "top" => im.pixel(160, 315).unwrap(),
                "left" => im.pixel(315, 160).unwrap(),
                "right" => im.pixel(4, 160).unwrap(),
                _ => unreachable!(),
            };
            assert!(
                opp_px[2] >= 160,
                "edge={edge_name} target_y={target_y}: opposite edge must be vivid blue: {opp_px:?}"
            );

            // Verify outer border pixels genuinely enter the shortening knee along the active axis.
            let (probe_x, probe_y) = match edge_name {
                "bottom" => (160, 315),
                "top" => (160, 4),
                "left" => (4, 160),
                "right" => (315, 160),
                _ => unreachable!(),
            };
            let (_, _, _, _, dx, dy, hx, hy) =
                predict_water_refraction_xy(&ef.camera, 320, 320, probe_x, probe_y, 1.333, 0.22);
            let in_knee = match edge_name {
                "bottom" => dy > 0.0 && hy < 3.0 * dy.abs(),
                "top" => dy < 0.0 && hy < 3.0 * dy.abs(),
                "left" => dx < 0.0 && hx < 3.0 * dx.abs(),
                "right" => dx > 0.0 && hx < 3.0 * dx.abs(),
                _ => unreachable!(),
            };
            assert!(
                in_knee,
                "edge={edge_name} target_y={target_y}: border probe ({probe_x}, {probe_y}) did not enter shortening knee (dx={dx}, dy={dy}, hx={hx}, hy={hy})"
            );

            // Sample 24 pixels running inward -> outward to the tested screen border.
            let strip_rgba: Vec<[u8; 4]> = (0..24u32)
                .map(|i| match edge_name {
                    "bottom" => im.pixel(160, 296 + i).unwrap(),
                    "top" => im.pixel(160, 23 - i).unwrap(),
                    "left" => im.pixel(23 - i, 160).unwrap(),
                    "right" => im.pixel(296 + i, 160).unwrap(),
                    _ => unreachable!(),
                })
                .collect();
            let reds: Vec<u8> = strip_rgba.iter().map(|p| p[0]).collect();
            let tail = &reds[reds.len() - 12..];
            let (flat, max_tail_flat) = flat_run_stats(tail);
            let min_r = *tail.iter().min().unwrap();
            let max_r = *tail.iter().max().unwrap();
            let max_b = strip_rgba.iter().map(|p| p[2]).max().unwrap();
            assert!(
                flat <= 2 && max_tail_flat <= 3,
                "edge={edge_name} target_y={target_y}: border flattened (trailing={flat}, max_tail={max_tail_flat}): {reds:?}"
            );
            assert!(
                max_r.saturating_sub(min_r) >= 40,
                "edge={edge_name} target_y={target_y}: border tail lost stripe contrast ({min_r}..={max_r}): {tail:?}"
            );
            assert!(
                max_b <= 12,
                "edge={edge_name} target_y={target_y}: opposite-edge blue leaked into border (max_b={max_b}): {strip_rgba:?}"
            );
        }
    }

    // 3b. Dual-axis corner where BOTH X and Y displacements enter their edge knees together.
    {
        let mut cf = make_repro(1.25, Vec3::new(1.0, 1.0, 0.0).normalize(), 4.0, true);
        cf.instances[1].material.transmission = TransmissionConfig::new(1.0, 1.333, 0.22);
        let im = r4.render(&cf).expect("render dual-axis 45-deg corner");
        let opp_corner = im.pixel(4, 4).unwrap();
        assert!(
            opp_corner[2] >= 160,
            "dual-axis corner: opposite top-left sky must be vivid blue: {opp_corner:?}"
        );
        // Confirm every pixel in the outer 12-px corner tail sits inside BOTH X and Y knees.
        for i in 12..24u32 {
            let p = 296 + i;
            let (_, _, _, _, dx, dy, hx, hy) =
                predict_water_refraction_xy(&cf.camera, 320, 320, p, p, 1.333, 0.22);
            assert!(
                dx > 0.0 && dy > 0.0 && hx < 3.0 * dx.abs() && hy < 3.0 * dy.abs(),
                "dual-axis corner pixel ({p}, {p}) must sit inside BOTH X and Y knees (dx={dx}, dy={dy}, hx={hx}, hy={hy})"
            );
        }
        let diag_rgba: Vec<[u8; 4]> = (0..24u32)
            .map(|i| im.pixel(296 + i, 296 + i).unwrap())
            .collect();
        let reds: Vec<u8> = diag_rgba.iter().map(|p| p[0]).collect();
        let tail = &reds[reds.len() - 12..];
        let (flat, max_tail_flat) = flat_run_stats(tail);
        let min_r = *tail.iter().min().unwrap();
        let max_r = *tail.iter().max().unwrap();
        let max_b = diag_rgba.iter().map(|p| p[2]).max().unwrap();
        assert!(
            flat <= 2 && max_tail_flat <= 3,
            "dual-axis corner flattened (trailing={flat}, max_tail={max_tail_flat}): {reds:?}"
        );
        assert!(
            max_r.saturating_sub(min_r) >= 40,
            "dual-axis corner lost stripe contrast ({min_r}..={max_r}): {tail:?}"
        );
        assert!(
            max_b <= 12,
            "dual-axis corner wrapped opposite-corner blue (max_b={max_b}): {diag_rgba:?}"
        );
    }

    // 3c. Extreme valid boundary parameters: `ior = 3.0, thickness = 16.0` (must stay finite,
    //     non-black, non-wrapping, and retain stripe contrast near the edge).
    {
        let mut xf = make_repro(1.25, Vec3::Y, 4.0, true);
        xf.instances[1].material.transmission = TransmissionConfig::new(1.0, 3.0, 16.0);
        let im = r4
            .render(&xf)
            .expect("render extreme ior=3.0 thickness=16.0");
        let opp_sky = im.pixel(160, 4).unwrap();
        assert!(
            opp_sky[2] >= 160,
            "extreme (ior=3.0, thickness=16.0): opposite top sky must be vivid blue: {opp_sky:?}"
        );
        let strip_rgba: Vec<[u8; 4]> = (296..320u32).map(|y| im.pixel(160, y).unwrap()).collect();
        let reds: Vec<u8> = strip_rgba.iter().map(|p| p[0]).collect();
        let tail = &reds[reds.len() - 12..];
        let (flat, max_tail_flat) = flat_run_stats(tail);
        let min_r = *tail.iter().min().unwrap();
        let max_r = *tail.iter().max().unwrap();
        let max_b = strip_rgba.iter().map(|p| p[2]).max().unwrap();
        assert!(
            flat <= 2 && max_tail_flat <= 3,
            "extreme (ior=3.0, thickness=16.0) flattened bottom edge (trailing={flat}, max_tail={max_tail_flat}): {reds:?}"
        );
        assert!(
            max_r >= 80 && max_r.saturating_sub(min_r) >= 40,
            "extreme (ior=3.0, thickness=16.0) lost stripe contrast ({min_r}..={max_r}): {tail:?}"
        );
        assert!(
            max_b <= 12,
            "extreme (ior=3.0, thickness=16.0) wrapped opposite-edge blue (max_b={max_b})"
        );
    }

    // 3d. 1x1 render target boundary (`half_tex = 0.5`, `headroom = 0.0`): must not produce
    //     NaN/Inf and must collapse cleanly to the center texel matching zero thickness.
    {
        let mut r1 = new_test_renderer(1, 1);
        let mut f1 = make_repro(0.0, Vec3::Y, 0.0, true);
        f1.instances[1].material.transmission = TransmissionConfig::new(1.0, 1.333, 0.22);
        let im_refr = r1.render(&f1).expect("render 1x1 refracted target");
        f1.instances[1].material.transmission = TransmissionConfig::new(1.0, 1.333, 0.0);
        let im_t0 = r1.render(&f1).expect("render 1x1 zero-thickness target");
        let p_refr = im_refr.pixel(0, 0).unwrap();
        let p_t0 = im_t0.pixel(0, 0).unwrap();
        assert!(
            p_refr[0] >= 20 && p_refr[1] <= 4 && p_refr[2] <= 4,
            "1x1 refractive target failed to render pure-red stripe: {p_refr:?}"
        );
        assert_eq!(
            p_refr, p_t0,
            "1x1 refractive target with zero headroom must collapse cleanly to center texel"
        );
    }

    // 3e. Near-plane `refr_clip.w <= 1e-4` and `|cand_uv| > 1e4` overflow-clamp boundary:
    //     a wide-FOV angled refractive sheet (`ior = 3.0, thickness = 16.0`) bends rays smoothly
    //     from `refr_clip.w > 1.0` across `w = 0` into `refr_clip.w < -1.0`, so actual integer
    //     GPU pixels exercise BOTH `refr_clip.w <= 1e-4` fallback to `base_uv` AND huge
    //     `|cand_uv| > 1e4` clamping without NaN/Inf/black collapse.
    {
        let mut nf = Frame {
            camera: Camera {
                eye: Vec3::new(0.0, 0.0, 2.0),
                target: Vec3::new(0.0, 0.0, 0.0),
                up: Vec3::Y,
                fov_y_deg: 110.0,
                near: 0.02,
                far: 70.0,
            },
            ..Frame::default()
        };
        nf.environment.sky_top = [0.0, 0.0, 0.0];
        nf.environment.sky_horizon = [0.0, 0.0, 0.0];
        nf.environment.ground_color = [0.0, 0.0, 0.0];
        nf.environment.ambient_intensity = 0.0;
        nf.environment.fog_density = 0.0;
        nf.sun.intensity = 0.0;
        nf.sun.casts_shadow = false;
        nf.post_fx.hdr_pipeline = true;
        // Solid red emissive backdrop behind the angled refractive glass wall.
        nf.instances.push(Instance::new(
            1,
            "red_backdrop",
            Primitive::cube(50.0, 50.0, 0.1),
            Vec3::new(0.0, 0.0, -14.0),
            Material::emissive(1.0, 0.0, 0.0, 1.0),
        ));
        // Slight Y tilt in the sheet normal slants the `w = 0` crossing across rows so integer
        // GPU texel centers directly land in `refr_clip.w ∈ (1e-4, 5e-4)` (`|cand_uv| > 1e4`).
        let sheet_normal = Vec3::new(-0.866_025_4, 0.05, -0.5).normalize();
        let sheet_center = Vec3::new(4.5, 0.0, -1.0);
        let sheet_rot = scrim_math::spatial::quat_from_rotation_arc(Vec3::Y, sheet_normal);
        let mut sheet_inst = Instance::new(
            2,
            "angled_glass",
            Primitive::plane(10.0, 10.0),
            sheet_center,
            Material::matte(0.0, 0.0, 0.0, 0.14)
                .with_transmission(TransmissionConfig::new(1.0, 3.0, 16.0)),
        );
        sheet_inst.rotation = sheet_rot;
        nf.instances.push(sheet_inst);

        let vp = nf.camera.view_projection(640, 360);
        let half_rad = (nf.camera.fov_y_deg * 0.5) * (std::f32::consts::PI / 180.0);
        let (sin_h, cos_h) = scrim_math::dmath::sin_cos(half_rad);
        let tan_half = sin_h / cos_h;
        let aspect = 640.0_f32 / 360.0_f32;
        let mut neg_w_pixels = Vec::new();
        let mut huge_uv_pixels = Vec::new();
        let mut pos_w_pixels = Vec::new();
        for y in 40..320u32 {
            let ndc_y = 1.0 - ((y as f32 + 0.5) / 360.0) * 2.0;
            for x in 420..638u32 {
                let ndc_x = ((x as f32 + 0.5) / 640.0) * 2.0 - 1.0;
                let ray_dir =
                    Vec3::new(ndc_x * aspect * tan_half, ndc_y * tan_half, -1.0).normalize();
                let denom = ray_dir.dot(sheet_normal);
                if denom >= -1e-4 {
                    continue;
                }
                let t = (sheet_center - nf.camera.eye).dot(sheet_normal) / denom;
                if t <= 0.05 || t >= 12.0 {
                    continue;
                }
                let wp = nf.camera.eye + ray_dir * t;
                // Confirm hit lies inside the 10x10 sheet plane extent.
                if (wp - sheet_center).length() > 9.0 {
                    continue;
                }
                let v = -ray_dir;
                let cos_i = sheet_normal.dot(ray_dir);
                let eta = 1.0_f32 / 3.0;
                let k = 1.0 - eta * eta * (1.0 - cos_i * cos_i);
                if k <= 0.0 || sheet_normal.dot(v) < 0.05 {
                    continue;
                }
                let refr_dir =
                    (eta * ray_dir - (eta * cos_i + k.sqrt()) * sheet_normal).normalize();
                let refr_clip = vp * (wp + refr_dir * 16.0).extend(1.0);
                if refr_clip.w <= 1e-4 {
                    if y == 180 {
                        neg_w_pixels.push((x, y));
                    }
                } else {
                    let cand_u = 0.5 + 0.5 * (refr_clip.x / refr_clip.w);
                    if cand_u.abs() > 1e4 {
                        huge_uv_pixels.push((x, y));
                    } else if y == 180 {
                        pos_w_pixels.push((x, y));
                    }
                }
            }
        }
        assert!(
            !neg_w_pixels.is_empty() && !huge_uv_pixels.is_empty() && !pos_w_pixels.is_empty(),
            "near-plane boundary fixture must hit integer pixels across w<=1e-4 ({}), |cand_uv|>1e4 ({}), and normal w>1e-4 ({})",
            neg_w_pixels.len(),
            huge_uv_pixels.len(),
            pos_w_pixels.len()
        );
        let im_near = r
            .render(&nf)
            .expect("render near-plane w<=1e-4 & |cand_uv|>1e4 boundary");
        for &(x, y) in neg_w_pixels
            .iter()
            .chain(huge_uv_pixels.iter())
            .chain(pos_w_pixels.iter())
        {
            let p = im_near.pixel(x, y).unwrap();
            assert!(
                p[0] >= 120 && p[1] <= 10 && p[2] <= 10,
                "near-plane crossing pixel ({x}, {y}) corrupted or collapsed to black: {p:?}"
            );
        }
    }

    // 4a. Beer-Lambert depth absorption near the bottom edge.
    {
        let mut att_f = make_repro(1.25, Vec3::Y, 0.0, false);
        att_f.instances[1].material.transmission = TransmissionConfig::new(1.0, 1.333, 0.14)
            .with_attenuation_color([0.15, 0.45, 1.0])
            .with_attenuation_distance(1.2);
        let att_img = r.render(&att_f).expect("render Beer-Lambert bottom edge");
        let att_bottom_b: Vec<u8> = (326..360)
            .map(|y| att_img.pixel(320, y).unwrap()[2])
            .collect();
        let att_tail_b = &att_bottom_b[att_bottom_b.len() - 12..];
        let (att_flat, att_max_flat) = flat_run_stats(att_tail_b);
        let min_b = *att_tail_b.iter().min().unwrap();
        let max_b = *att_tail_b.iter().max().unwrap();
        assert!(
            att_flat <= 2 && att_max_flat <= 3,
            "attenuated bottom edge flattened (trailing={att_flat}, max_tail={att_max_flat}): {att_bottom_b:?}"
        );
        assert!(
            max_b.saturating_sub(min_b) >= 40,
            "attenuated bottom tail lost blue stripe contrast ({min_b}..={max_b}): {att_tail_b:?}"
        );
        let mut sum_att_r = 0u32;
        let mut sum_att_b = 0u32;
        let mut sum_unatt_r = 0u32;
        for y in 348..360 {
            let p = att_img.pixel(320, y).unwrap();
            let u = refr_014.pixel(320, y).unwrap();
            sum_att_r += u32::from(p[0]);
            sum_att_b += u32::from(p[2]);
            sum_unatt_r += u32::from(u[0]);
        }
        assert!(
            sum_att_r * 2 < sum_unatt_r,
            "Beer-Lambert absorption must strongly attenuate red near the bottom edge: att_r={sum_att_r}, unatt_r={sum_unatt_r}"
        );
        assert!(
            sum_att_b > sum_att_r + 120,
            "Beer-Lambert blue tint must survive near the bottom edge: att_b={sum_att_b}, att_r={sum_att_r}"
        );
    }

    // 4b. Non-vacuous foreground-occluder rejection INSIDE the bottom edge-shortening knee:
    //     place a vivid green opaque blocker strictly in front of the water at the bottom rows
    //     (`z in [0.38, 0.46]`, `view_z ≈ 1.78 m` vs water `view_z ≈ 2.40 m`) over pure-red
    //     stripes. Water pixels directly above its top silhouette (`top_row - 2`) lie inside
    //     the bottom edge knee (`headroom < 3 * |delta|`) and their shortened Snell taps land
    //     squarely on the green blocker — foreground depth rejection must block all green bleed
    //     and fall back cleanly to the unrefracted pure-red stripe behind the water.
    {
        let mut fg_f = make_repro(1.25, Vec3::Y, 0.0, true);
        fg_f.instances[1].material.transmission = TransmissionConfig::new(1.0, 1.333, 0.0);
        let red_thick0 = r
            .render(&fg_f)
            .expect("render pure-red thick=0 fallback ref");
        fg_f.instances[1].material.transmission = TransmissionConfig::new(1.0, 1.333, 0.28);
        fg_f.instances.push(Instance::new(
            3,
            "fg_blocker",
            Primitive::cube(0.14, 0.21, 0.04),
            Vec3::new(0.45, 0.21, 0.42),
            Material::emissive(0.0, 1.0, 0.0, 4.0),
        ));
        let fg_img = r
            .render(&fg_f)
            .expect("render foreground blocker in edge knee");

        // Locate the blocker's horizontal center on row 358 and its topmost visible row there.
        let mut green_cols = Vec::new();
        for x in 320..640u32 {
            let p = fg_img.pixel(x, 358).unwrap();
            if p[1] > 180 && p[0] < 20 && p[2] < 20 {
                green_cols.push(x);
            }
        }
        assert!(
            green_cols.len() >= 20,
            "foreground green blocker must span >= 20 px at row 358, got {} px",
            green_cols.len()
        );
        let mid_x = green_cols[green_cols.len() / 2];
        let top_row = (300..359u32)
            .find(|&y| {
                let p = fg_img.pixel(mid_x, y).unwrap();
                p[1] > 180 && p[0] < 20 && p[2] < 20
            })
            .expect("foreground blocker must have a visible top edge at mid_x");
        assert!(
            (335..=354).contains(&top_row),
            "foreground blocker top row ({top_row}) must sit inside the bottom edge knee"
        );
        for y in top_row..360u32 {
            let p = fg_img.pixel(mid_x, y).unwrap();
            assert!(
                p[1] > 180 && p[0] < 20,
                "blocker must remain solid vivid green from top_row={top_row} to bottom edge (row {y}: {p:?})"
            );
        }

        // Verify water pixel `(mid_x, test_y)` is inside the bottom edge knee and all 4 bilinear
        // taps of `(short_x, short_y)` land strictly inside the solid green blocker.
        let test_y = top_row - 2;
        let (_, _, short_x, short_y, _, delta_y, _, headroom_y) =
            predict_water_refraction_xy(&fg_f.camera, 640, 360, mid_x, test_y, 1.333, 0.28);
        assert!(
            headroom_y < 3.0 * delta_y.abs(),
            "foreground test pixel ({mid_x}, {test_y}) must lie inside edge-shortening knee (headroom={headroom_y}, delta={delta_y})"
        );
        assert!(
            short_x >= green_cols[0] as f32 + 1.0
                && short_x <= *green_cols.last().unwrap() as f32 - 1.0
                && short_y >= top_row as f32 + 1.0
                && short_y <= 359.0,
            "shortened refraction tap ({short_x:.2}, {short_y:.2}) from ({mid_x}, {test_y}) must land strictly inside green blocker x=[{}, {}], y=[{top_row}, 359]",
            green_cols[0],
            green_cols.last().unwrap()
        );

        // Water pixels directly above the blocker must reject all 4 green foreground taps
        // (`G <= 8`) and match the unrefracted pure-red `base_coord` fallback cleanly.
        for y in (top_row - 4)..top_row {
            let p = fg_img.pixel(mid_x, y).unwrap();
            assert!(
                p[1] <= 8,
                "foreground green blocker leaked into refracted knee water pixel ({mid_x}, {y}): {p:?}"
            );
        }
        let p_test = fg_img.pixel(mid_x, test_y).unwrap();
        let p_fallback = red_thick0.pixel(mid_x, test_y).unwrap();
        assert!(
            p_test[0].abs_diff(p_fallback[0]) <= 4 && p_test[1] <= 8,
            "fully-occluded knee pixel ({mid_x}, {test_y}) must fall back cleanly to unrefracted base_coord red: got {p_test:?}, expected ~{p_fallback:?}"
        );
    }
}
