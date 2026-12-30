use super::*;
use crate::SkinInfluence;
use crate::image::RenderedImage;
use crate::ir::{
    Camera, DirectionalLight, Environment, Frame, Instance, Material, PlanarReflectionConfig,
    PostFxConfig, Primitive, ReflectionProbeBakeSpec, ReflectionProbeConfig, SkinInfluenceData,
    SkinPaletteData, TonemapMode, TransmissionConfig,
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
