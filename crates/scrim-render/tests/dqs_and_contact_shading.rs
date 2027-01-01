#![forbid(unsafe_code)]

use std::f32::consts::TAU;

use scrim_core::glam::{Mat4, Quat, Vec3};
use scrim_math::dmath;
use scrim_math::spatial::{quat_from_rotation_x, quat_from_rotation_y, quat_from_rotation_z};
use scrim_render::{
    CapsuleCreasePair, ContactShadingConfig, Frame, Instance, MAX_TIER_A_CREASE_PAIRS,
    MAX_TIER_A_MUSCLES, MAX_TIER_A_SOFT_PADS, Material, MuscleBellyDeformSpec, Primitive,
    SkinInfluence, SoftPadDeformSpec, TierADeformParams, Vertex, skin_vertices_dqs_into,
    skin_vertices_into,
};

fn trs_mat4(t: Vec3, q: Quat, s: Vec3) -> [f32; 16] {
    Mat4::from_scale_rotation_translation(s, q, t).to_cols_array()
}

fn make_twist_cylinder(
    radius: f32,
    height: f32,
    rings: usize,
    segs: usize,
) -> (Vec<Vertex>, Vec<SkinInfluence>) {
    let mut verts = Vec::with_capacity((rings + 1) * segs);
    let mut infs = Vec::with_capacity((rings + 1) * segs);
    for r in 0..=rings {
        let v_frac = (r as f32) / (rings as f32);
        let y = v_frac * height;
        for s in 0..segs {
            let ang = TAU * (s as f32) / (segs as f32);
            let (sn, cs) = dmath::sin_cos(ang);
            verts.push(Vertex::new(
                [radius * cs, y, radius * sn],
                [cs, 0.0, sn],
                [(s as f32) / (segs as f32), v_frac],
            ));
            infs.push(SkinInfluence::from_two(0, 1.0 - v_frac, 1, v_frac).expect("weights"));
        }
    }
    (verts, infs)
}

#[test]
fn dqs_150_deg_twist_eliminates_candy_wrapper_and_matches_lbs_on_single_bone() {
    // 1. Single-bone rigid + scaled parity vs LBS (`skin_vertices_into`).
    let single_verts = vec![
        Vertex::new([0.1, 0.2, -0.3], [0.0, 1.0, 0.0], [0.0, 0.0]),
        Vertex::new([-0.4, 0.5, 0.6], [0.6, 0.8, 0.0], [0.5, 0.5]),
        Vertex::new([0.2, -0.1, 0.4], [0.0, 0.0, -1.0], [1.0, 1.0]),
    ];
    let single_infs = vec![SkinInfluence::rigid(0); single_verts.len()];
    for (rot, scale) in [
        (
            quat_from_rotation_x(0.8) * quat_from_rotation_y(-1.1),
            Vec3::ONE,
        ),
        (
            quat_from_rotation_z(std::f32::consts::PI),
            Vec3::splat(1.35),
        ),
        (
            quat_from_rotation_y(2.3) * quat_from_rotation_x(-0.7),
            Vec3::new(1.2, 0.8, 1.5),
        ),
    ] {
        let pal = [trs_mat4(Vec3::new(0.4, -0.7, 1.25), rot, scale)];
        let mut out_lbs =
            vec![Vertex::new([0.0; 3], [0.0, 1.0, 0.0], [0.0; 2]); single_verts.len()];
        let mut out_dqs = out_lbs.clone();
        skin_vertices_into(&single_verts, &single_infs, &pal, &mut out_lbs).expect("lbs");
        skin_vertices_dqs_into(
            &single_verts,
            &single_infs,
            &pal,
            &TierADeformParams::default(),
            &mut out_dqs,
        )
        .expect("dqs");
        for (vl, vd) in out_lbs.iter().zip(&out_dqs) {
            for k in 0..3 {
                assert!(
                    (vl.position[k] - vd.position[k]).abs() <= 1e-5,
                    "single-bone position mismatch: lbs={:?} dqs={:?}",
                    vl.position,
                    vd.position
                );
                assert!(
                    (vl.normal[k] - vd.normal[k]).abs() <= 1e-5,
                    "single-bone normal mismatch: lbs={:?} dqs={:?}",
                    vl.normal,
                    vd.normal
                );
            }
        }
    }

    // 2. 150 deg axial forearm twist: LBS collapses mid-ring radius (candy-wrapper),
    //    whereas DQS preserves cylindrical radius >= 0.99 * rest_radius.
    let rest_r = 0.05_f32;
    let rings = 8usize;
    let segs = 16usize;
    let (verts, infs) = make_twist_cylinder(rest_r, 0.24, rings, segs);
    let twist_rad = 150.0_f32.to_radians();
    let palette = [
        trs_mat4(Vec3::ZERO, Quat::IDENTITY, Vec3::ONE),
        trs_mat4(Vec3::ZERO, quat_from_rotation_y(twist_rad), Vec3::ONE),
    ];
    let mut out_lbs = vec![Vertex::new([0.0; 3], [0.0, 1.0, 0.0], [0.0; 2]); verts.len()];
    let mut out_dqs = out_lbs.clone();
    skin_vertices_into(&verts, &infs, &palette, &mut out_lbs).expect("lbs twist");
    skin_vertices_dqs_into(
        &verts,
        &infs,
        &palette,
        &TierADeformParams::default(),
        &mut out_dqs,
    )
    .expect("dqs twist");

    let mid_start = (rings / 2) * segs;
    let mid_end = mid_start + segs;
    let mut min_lbs_ratio = f32::INFINITY;
    let mut min_dqs_ratio = f32::INFINITY;
    for i in mid_start..mid_end {
        let p_lbs = out_lbs[i].position;
        let r_lbs = (p_lbs[0] * p_lbs[0] + p_lbs[2] * p_lbs[2]).sqrt();
        min_lbs_ratio = dmath::min(min_lbs_ratio, r_lbs / rest_r);

        let p_dqs = out_dqs[i].position;
        let r_dqs = (p_dqs[0] * p_dqs[0] + p_dqs[2] * p_dqs[2]).sqrt();
        min_dqs_ratio = dmath::min(min_dqs_ratio, r_dqs / rest_r);

        let n = out_dqs[i].normal;
        let n_len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
        assert!((n_len - 1.0).abs() <= 1e-5, "dqs normal not unit: {n_len}");
    }
    assert!(
        min_lbs_ratio < 0.30,
        "LBS should suffer severe candy-wrapper collapse at 150 deg: {min_lbs_ratio}"
    );
    assert!(
        min_dqs_ratio >= 0.99,
        "DQS must preserve cylindrical radius >= 0.99 at 150 deg twist, got {min_dqs_ratio}"
    );
}

#[test]
fn tier_a_capsule_crease_soft_pad_volume_and_hill_muscle_bulge_with_fd_normals() {
    let identity_pal = [
        trs_mat4(Vec3::ZERO, Quat::IDENTITY, Vec3::ONE),
        trs_mat4(Vec3::ZERO, Quat::IDENTITY, Vec3::ONE),
    ];

    // 1. Capsule crease clamp + rim bulge + dorsal shielding.
    let crease_verts = vec![
        // Inner penetrating vertex owned by bone 0 inside both capsules with opposite gradients.
        Vertex::new([0.0, 0.005, 0.015], [0.0, 0.0, 1.0], [0.0, 0.0]),
        // Crease rim vertex near `f_a == f_b` on palmar side.
        Vertex::new([0.0, 0.0, 0.024], [0.0, 0.0, 1.0], [0.5, 0.5]),
        // Opposite dorsal vertex shielded by `dorsal_dir = -Z`.
        Vertex::new([0.0, 0.0, -0.024], [0.0, 0.0, -1.0], [1.0, 1.0]),
    ];
    let crease_infs = vec![
        SkinInfluence::from_two(0, 0.7, 1, 0.3).unwrap(),
        SkinInfluence::from_two(0, 0.5, 1, 0.5).unwrap(),
        SkinInfluence::from_two(0, 0.5, 1, 0.5).unwrap(),
    ];
    let crease_pair = CapsuleCreasePair {
        bone_a: 0,
        bone_b: 1,
        a_start: Vec3::new(0.0, 0.06, 0.0),
        a_end: Vec3::new(0.0, 0.01, 0.01),
        a_radius: 0.025,
        b_start: Vec3::new(0.0, -0.01, 0.01),
        b_end: Vec3::new(0.0, -0.05, 0.04),
        b_radius: 0.025,
        bend_angle_rad: 1.4,
        bulge_height: 0.004,
        crease_band: 0.25,
        dorsal_dir: Some(Vec3::NEG_Z),
    };
    let mut out_crease = crease_verts.clone();
    skin_vertices_dqs_into(
        &crease_verts,
        &crease_infs,
        &identity_pal,
        &TierADeformParams {
            crease_pairs: std::slice::from_ref(&crease_pair),
            soft_pads: &[],
            muscles: &[],
            recompute_normals_fd: true,
        },
        &mut out_crease,
    )
    .expect("crease deform");
    // Palmar rim bulged outward along +Z; dorsal vertex remained shielded (unchanged).
    assert!(
        out_crease[1].position[2] > crease_verts[1].position[2] + 1e-4,
        "palmar crease rim must bulge outward: {:?} vs {:?}",
        out_crease[1].position,
        crease_verts[1].position
    );
    assert!(
        (out_crease[2].position[2] - crease_verts[2].position[2]).abs() <= 1e-6,
        "dorsal vertex must be shielded from crease bulge: {:?}",
        out_crease[2].position
    );
    for v in &out_crease {
        let n = Vec3::from_array(v.normal);
        assert!((n.length() - 1.0).abs() <= 1e-5);
    }

    // 2. Soft-pad indentation flatten + exact `16 u^2 (1 - u)^2` annular lateral bulge + bone gating.
    let pad_verts = vec![
        // Center palmar penetrating vertex (`h = -0.002`, `r = 0`).
        Vertex::new([0.0, -0.002, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0]),
        // Annular mid-ring palmar vertex (`r = 0.0065` halfway between `0.004` and `0.009`, `h = 0.0`).
        Vertex::new([0.0065, 0.0, 0.0], [0.0, -1.0, 0.0], [0.5, 0.0]),
        // Off-peak annular vertex (`u = 0.25` => `r = 0.00525`) to test FD normal tilt!
        Vertex::new([0.00525, 0.0, 0.0], [0.0, -1.0, 0.0], [0.25, 0.0]),
        // Dorsal nail vertex at same `r = 0.0065` with normal `+Y` (opposite `palmar_dir = -Y`).
        Vertex::new([0.0065, 0.0, 0.0], [0.0, 1.0, 0.0], [0.5, 1.0]),
        // Adjacent finger vertex weighted purely to bone 1 (must be untouched by bone-0 pad).
        Vertex::new([0.0065, 0.0, 0.0], [0.0, -1.0, 0.0], [1.0, 1.0]),
    ];
    let pad_infs = vec![
        SkinInfluence::rigid(0),
        SkinInfluence::rigid(0),
        SkinInfluence::rigid(0),
        SkinInfluence::rigid(0),
        SkinInfluence::rigid(1),
    ];
    let pad_spec = SoftPadDeformSpec {
        bone_idx: Some(0),
        contact_center: Vec3::ZERO,
        prop_normal: Vec3::Y,
        palmar_dir: Vec3::NEG_Y,
        indentation: 0.002,
        patch_radius: 0.004,
        bulge_inner_radius: 0.004,
        bulge_outer_radius: 0.009,
        peak_radial_bulge: 0.0012,
        axial_flare: 0.15,
    };
    let mut out_pad = pad_verts.clone();
    skin_vertices_dqs_into(
        &pad_verts,
        &pad_infs,
        &identity_pal,
        &TierADeformParams {
            crease_pairs: &[],
            soft_pads: std::slice::from_ref(&pad_spec),
            muscles: &[],
            recompute_normals_fd: true,
        },
        &mut out_pad,
    )
    .expect("soft pad deform");
    // Center palmar vertex lifted flush to `y = 0.0`.
    assert!(
        out_pad[0].position[1].abs() <= 1e-6,
        "center should flatten to prop plane: {:?}",
        out_pad[0].position
    );
    // Mid-annulus (`u = 0.5`, `bell = 1.0`) shifted radially `+X` by exact `peak_radial_bulge = 0.0012`.
    assert!(
        ((out_pad[1].position[0] - 0.0065) - 0.0012).abs() <= 1e-5,
        "mid-annulus radial bulge mismatch: {:?}",
        out_pad[1].position
    );
    // Off-peak vertex (`u = 0.25`) gets tilted FD normal (non-zero X component) while remaining outward.
    assert!(
        out_pad[2].normal[0].abs() > 1e-3 && out_pad[2].normal[1] < 0.0,
        "FD normal on annular slope should tilt cleanly: {:?}",
        out_pad[2].normal
    );
    // Dorsal nail vertex and bone-1 adjacent vertex are 100% untouched.
    assert_eq!(out_pad[3].position, pad_verts[3].position);
    assert_eq!(out_pad[4].position, pad_verts[4].position);

    // 3. Hill muscle-belly radial bulge (shortened positive bulge vs relaxed vs stretched negative thinning).
    let mus_verts = vec![
        Vertex::new([0.03, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0]), // origin (t = 0)
        Vertex::new([0.03, 0.10, 0.0], [1.0, 0.0, 0.0], [0.5, 0.5]), // mid-belly (t = 0.5)
        Vertex::new([0.03, 0.20, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0]), // insertion (t = 1)
    ];
    let mus_infs = vec![SkinInfluence::rigid(0); 3];
    let run_mus = |bulge_ratio: f32, tension_norm: f32| {
        let mut out = mus_verts.clone();
        let spec = MuscleBellyDeformSpec {
            bone_idx: Some(0),
            origin: Vec3::ZERO,
            insertion: Vec3::new(0.0, 0.20, 0.0),
            belly_radius: 0.08,
            bulge_ratio,
            tension_norm,
            peak_displacement: 0.05,
        };
        skin_vertices_dqs_into(
            &mus_verts,
            &mus_infs,
            &identity_pal,
            &TierADeformParams {
                crease_pairs: &[],
                soft_pads: &[],
                muscles: std::slice::from_ref(&spec),
                recompute_normals_fd: true,
            },
            &mut out,
        )
        .expect("muscle deform");
        out
    };
    let m_relaxed = run_mus(0.25, 0.0);
    let m_taut = run_mus(0.25, 1.0);
    let m_stretched = run_mus(-0.15, 0.5);
    assert_eq!(m_taut[0].position, mus_verts[0].position);
    assert_eq!(m_taut[2].position, mus_verts[2].position);
    assert!(m_taut[1].position[0] > m_relaxed[1].position[0]);
    assert!(m_relaxed[1].position[0] > mus_verts[1].position[0]);
    assert!(m_stretched[1].position[0] < mus_verts[1].position[0]);

    // 4. Atomic negative validation matrix (`E-RENDER`, `out_vertices` completely untouched on error).
    let sentinel = vec![Vertex::new([99.0, 99.0, 99.0], [0.0, 1.0, 0.0], [0.0, 0.0]); 3];
    let check_atomic_err = |deform: TierADeformParams<'_>, label: &str| {
        let mut out = sentinel.clone();
        let err = skin_vertices_dqs_into(&mus_verts, &mus_infs, &identity_pal, &deform, &mut out)
            .expect_err(label);
        assert_eq!(err.code, "E-RENDER", "{label}: got {err:?}");
        assert_eq!(out, sentinel, "{label}: output mutated on error!");
    };

    let mut bad_cp = crease_pair;
    bad_cp.bone_b = bad_cp.bone_a;
    check_atomic_err(
        TierADeformParams {
            crease_pairs: std::slice::from_ref(&bad_cp),
            ..Default::default()
        },
        "same crease bone_a == bone_b",
    );
    let mut bad_cp_ang = crease_pair;
    bad_cp_ang.bend_angle_rad = 4.0;
    check_atomic_err(
        TierADeformParams {
            crease_pairs: std::slice::from_ref(&bad_cp_ang),
            ..Default::default()
        },
        "bend_angle_rad > PI",
    );
    let mut bad_pad = pad_spec;
    bad_pad.prop_normal = Vec3::new(0.0, 2.0, 0.0);
    check_atomic_err(
        TierADeformParams {
            soft_pads: std::slice::from_ref(&bad_pad),
            ..Default::default()
        },
        "non-unit prop_normal",
    );
    let mut bad_pad_rad = pad_spec;
    bad_pad_rad.bulge_outer_radius = 0.001;
    check_atomic_err(
        TierADeformParams {
            soft_pads: std::slice::from_ref(&bad_pad_rad),
            ..Default::default()
        },
        "bulge_outer < bulge_inner",
    );
    let mut bad_mus = MuscleBellyDeformSpec {
        bone_idx: Some(0),
        origin: Vec3::ZERO,
        insertion: Vec3::ZERO,
        belly_radius: 0.08,
        bulge_ratio: 0.2,
        tension_norm: 0.5,
        peak_displacement: 0.05,
    };
    check_atomic_err(
        TierADeformParams {
            muscles: std::slice::from_ref(&bad_mus),
            ..Default::default()
        },
        "degenerate muscle origin == insertion",
    );
    bad_mus.insertion = Vec3::Y;
    bad_mus.bulge_ratio = 0.5;
    check_atomic_err(
        TierADeformParams {
            muscles: std::slice::from_ref(&bad_mus),
            ..Default::default()
        },
        "bulge_ratio > 0.35",
    );
    check_atomic_err(
        TierADeformParams {
            crease_pairs: &vec![crease_pair; MAX_TIER_A_CREASE_PAIRS + 1],
            ..Default::default()
        },
        "exceeds MAX_TIER_A_CREASE_PAIRS",
    );
    check_atomic_err(
        TierADeformParams {
            soft_pads: &vec![pad_spec; MAX_TIER_A_SOFT_PADS + 1],
            ..Default::default()
        },
        "exceeds MAX_TIER_A_SOFT_PADS",
    );
    let valid_mus = MuscleBellyDeformSpec {
        bone_idx: Some(0),
        origin: Vec3::ZERO,
        insertion: Vec3::Y,
        belly_radius: 0.08,
        bulge_ratio: 0.1,
        tension_norm: 0.5,
        peak_displacement: 0.02,
    };
    check_atomic_err(
        TierADeformParams {
            muscles: &vec![valid_mus; MAX_TIER_A_MUSCLES + 1],
            ..Default::default()
        },
        "exceeds MAX_TIER_A_MUSCLES",
    );
}

#[test]
fn contact_shading_ir_serde_hash_stability_and_negative_validation() {
    let base = Frame {
        tick: 10,
        elapsed_s: 0.25,
        instances: vec![Instance::new(
            1,
            "skin_pad",
            Primitive::sphere(0.35),
            Vec3::new(0.0, 0.5, 0.0),
            Material::matte(0.75, 0.42, 0.34, 0.48).with_sss(0.8, 0.65),
        )],
        ..Default::default()
    };
    // Default ContactShadingConfig omits `contact_shading` key on the wire.
    let val = serde_json::to_value(&base).expect("base json");
    let mat_obj = val["instances"][0]["material"]
        .as_object()
        .expect("mat obj");
    assert!(!mat_obj.contains_key("contact_shading"));
    let base_hash = base.ir_hash().expect("base hash");

    // Enabling Layer 4 contact shading changes ir_hash, round-trips cleanly, and appears in inspect JSON.
    let mut cs_frame = base.clone();
    cs_frame.instances[0].material =
        cs_frame.instances[0]
            .material
            .with_contact_shading(ContactShadingConfig {
                blanch_intensity: 0.72,
                shear_norm: 0.35,
                crease_darkening: 0.45,
                motion_fold_slope: 0.60,
                contact_ao_weight: 0.50,
                tension_norm: 0.40,
                subcutaneous_contrast: 0.55,
                fold_frequency: 18.0,
            });
    let cs_hash = cs_frame.ir_hash().expect("cs hash");
    assert_ne!(cs_hash, base_hash);
    let wire = serde_json::to_vec(&cs_frame).expect("encode cs");
    let decoded: Frame = serde_json::from_slice(&wire).expect("decode cs");
    assert_eq!(decoded, cs_frame);
    assert_eq!(decoded.ir_hash().expect("round hash"), cs_hash);

    let inspect = cs_frame.to_inspect_json(160, 90).expect("inspect");
    let blanch_val = inspect["instances"][0]["contact_shading"]["blanch_intensity"]
        .as_f64()
        .expect("blanch f64");
    assert!((blanch_val - 0.72).abs() <= 1e-6);
    assert_eq!(
        inspect["instances"][0]["contact_shading"]["fold_frequency"],
        18.0
    );

    // Reject unknown field (`deny_unknown_fields`).
    let bad_json = r#"{"blanch_intensity": 0.5, "unknown_extra": 1.0}"#;
    assert!(serde_json::from_str::<ContactShadingConfig>(bad_json).is_err());

    // Reject out-of-range / NaN fields with `E-RENDER`.
    for bad in [
        ContactShadingConfig {
            blanch_intensity: -0.1,
            ..Default::default()
        },
        ContactShadingConfig {
            crease_darkening: 1.2,
            ..Default::default()
        },
        ContactShadingConfig {
            motion_fold_slope: f32::NAN,
            ..Default::default()
        },
        ContactShadingConfig {
            fold_frequency: 0.0,
            ..Default::default()
        },
        ContactShadingConfig {
            fold_frequency: 300.0,
            ..Default::default()
        },
    ] {
        let mut f = base.clone();
        f.instances[0].material = f.instances[0].material.with_contact_shading(bad);
        let err = f
            .validate()
            .expect_err("must reject invalid ContactShadingConfig");
        assert_eq!(err.code, "E-RENDER");
    }
}

#[cfg(feature = "gpu")]
#[test]
fn gpu_lavapipe_contact_shading_parity_blanching_crease_and_fold_slope() {
    use scrim_render::{
        Camera, DirectionalLight, Environment, MeshData, RenderConfig, Renderer, SkinInfluenceData,
        SkinPaletteData, TextureData, build_sphere,
    };

    let cfg = RenderConfig {
        width: 96,
        height: 96,
        shadow_size: 256,
        ..RenderConfig::default()
    };
    let mut renderer = Renderer::new(cfg).expect("headless Lavapipe renderer");

    let make_scene = |cs: ContactShadingConfig| Frame {
        tick: 1,
        elapsed_s: 0.0,
        camera: Camera {
            eye: Vec3::new(0.0, 0.35, 1.55),
            target: Vec3::new(0.0, 0.0, 0.0),
            up: Vec3::Y,
            fov_y_deg: 42.0,
            near: 0.05,
            far: 20.0,
        },
        environment: Environment {
            ambient_intensity: 0.55,
            fog_density: 0.0,
            ..Default::default()
        },
        sun: DirectionalLight {
            direction: Vec3::new(-0.35, -0.75, -0.55).normalize(),
            color: [1.0, 0.98, 0.95],
            intensity: 2.8,
            casts_shadow: true,
            shadow_bounds: None,
            shadow_bias: None,
            shadow_cascade: None,
            light_filter: None,
        },
        instances: vec![Instance::new(
            1,
            "skin_sphere",
            Primitive::Sphere {
                radius: 0.45,
                segments: 32,
                rings: 18,
            },
            Vec3::ZERO,
            Material::matte(0.72, 0.34, 0.28, 0.45)
                .with_sss(0.85, 0.65)
                .with_contact_shading(cs),
        )],
        ..Default::default()
    };

    let roi_rgb_mean = |img: &scrim_render::RenderedImage| -> [f64; 3] {
        let mut sum = [0.0_f64; 3];
        let mut count = 0.0_f64;
        for y in 34..62u32 {
            for x in 34..62u32 {
                let idx = ((y * img.width() + x) * 4) as usize;
                let px = &img.rgba()[idx..idx + 4];
                sum[0] += f64::from(px[0]);
                sum[1] += f64::from(px[1]);
                sum[2] += f64::from(px[2]);
                count += 1.0;
            }
        }
        [sum[0] / count, sum[1] / count, sum[2] / count]
    };

    // 1. Default zero-cost gate parity (two renders with ContactShadingConfig::DEFAULT match bit-exact).
    let base_a = renderer
        .render(&make_scene(ContactShadingConfig::DEFAULT))
        .expect("base a");
    let base_b = renderer
        .render(&make_scene(ContactShadingConfig::DEFAULT))
        .expect("base b");
    assert_eq!(base_a.rgba(), base_b.rgba());
    let base_rgb = roi_rgb_mean(&base_a);

    // 2. Capillary blanching shifts pressed red skin paler (higher G/B relative to R and brighter luma).
    let blanched = renderer
        .render(&make_scene(ContactShadingConfig {
            blanch_intensity: 0.95,
            ..Default::default()
        }))
        .expect("blanched");
    let blanch_rgb = roi_rgb_mean(&blanched);
    assert!(
        blanch_rgb[1] > base_rgb[1] + 5.0 && blanch_rgb[2] > base_rgb[2] + 5.0,
        "blanching must pale skin (raise G/B): base={base_rgb:?} blanched={blanch_rgb:?}"
    );
    assert!(
        (blanch_rgb[2] / blanch_rgb[0]) > (base_rgb[2] / base_rgb[0]),
        "blanching must reduce red dominance: base={base_rgb:?} blanched={blanch_rgb:?}"
    );

    // 3. Crease darkening + contact AO darkens ROI cleanly.
    let creased = renderer
        .render(&make_scene(ContactShadingConfig {
            crease_darkening: 0.9,
            contact_ao_weight: 0.85,
            ..Default::default()
        }))
        .expect("creased");
    let crease_rgb = roi_rgb_mean(&creased);
    assert!(
        crease_rgb[0] < base_rgb[0] - 10.0 && crease_rgb[1] < base_rgb[1] - 5.0,
        "crease+AO must darken ROI: base={base_rgb:?} creased={crease_rgb:?}"
    );

    // 4. Existing motion_fold_slope relief visibly modulates lighting on curved surface.
    let folded = renderer
        .render(&make_scene(ContactShadingConfig {
            motion_fold_slope: 0.95,
            fold_frequency: 10.0,
            ..Default::default()
        }))
        .expect("folded");
    let fold_diff = base_a.diff(&folded).expect("fold diff");
    assert!(
        fold_diff.diff_pixels > 100
            && fold_diff.mean_abs_error > 0.01
            && fold_diff.max_channel_diff >= 20,
        "motion_fold_slope must produce measurable relief shading: {fold_diff:?}"
    );

    // 5. Skinned + alpha-cutout shadow pipelines validate cleanly with 272-byte InstanceGpu!
    let sphere_mesh = build_sphere(0.30, 16, 10);
    let infs = vec![SkinInfluence::rigid(0); sphere_mesh.vertices.len()];
    let mut dqs_verts = sphere_mesh.vertices.clone();
    let pal_mats = vec![trs_mat4(Vec3::ZERO, quat_from_rotation_y(0.4), Vec3::ONE)];
    skin_vertices_dqs_into(
        &sphere_mesh.vertices,
        &infs,
        &pal_mats,
        &TierADeformParams::default(),
        &mut dqs_verts,
    )
    .expect("dqs mesh");

    let mut combo = make_scene(ContactShadingConfig {
        blanch_intensity: 0.5,
        motion_fold_slope: 0.4,
        ..Default::default()
    });
    combo.custom_meshes.insert(
        "dqs_skin".to_string(),
        MeshData {
            vertices: dqs_verts,
            indices: sphere_mesh.indices,
        },
    );
    combo
        .skin_palettes
        .insert(1, SkinPaletteData::new(pal_mats).unwrap());
    combo.skin_influences.insert(
        "dqs_skin".to_string(),
        SkinInfluenceData::new(infs).unwrap(),
    );
    combo.textures.insert(
        7,
        TextureData::from_rgba_srgb(
            2,
            2,
            [
                220, 170, 150, 255, 220, 170, 150, 0, 220, 170, 150, 255, 220, 170, 150, 255,
            ],
        )
        .unwrap(),
    );
    combo.instances.push(
        Instance::new(
            2,
            "skinned_cutout_shadow",
            Primitive::Custom("dqs_skin".to_string()),
            Vec3::new(0.5, 0.0, 0.0),
            Material::matte(0.8, 0.6, 0.5, 0.5)
                .with_base_color_texture(7, [2.0, 2.0], [0.0, 0.0])
                .with_alpha_cutoff(0.5)
                .with_contact_shading(ContactShadingConfig {
                    tension_norm: 0.7,
                    subcutaneous_contrast: 0.6,
                    ..Default::default()
                }),
        )
        .with_skin_palette(1),
    );
    let combo_img = renderer
        .render(&combo)
        .expect("combo 272B InstanceGpu render");
    assert!(combo_img.metrics().luma_std > 0.01);

    // 6. Isolated GPU checks for tension_norm, shear_norm, and subcutaneous_contrast.
    let tension_img = renderer
        .render(&make_scene(ContactShadingConfig {
            tension_norm: 0.95,
            ..Default::default()
        }))
        .expect("tension");
    let tension_rgb = roi_rgb_mean(&tension_img);
    assert!(
        tension_rgb[0] > base_rgb[0] + 0.5
            && tension_rgb[1] > base_rgb[1] + 1.0
            && tension_rgb[2] > base_rgb[2] + 1.0,
        "tension_norm must subtly lift ROI luminance across RGB: base={base_rgb:?} tension={tension_rgb:?}"
    );
    assert!(
        base_a.diff(&tension_img).unwrap().diff_pixels > 50,
        "tension_norm must measurably change rendered pixels"
    );

    // Glossy specular scene contrasting shear roughness widening vs subcutaneous tightening.
    let mut glossy_base = make_scene(ContactShadingConfig::DEFAULT);
    glossy_base.instances[0].material = Material::matte(0.55, 0.42, 0.36, 0.25);
    let g_base = renderer.render(&glossy_base).expect("glossy base");

    let mut glossy_shear = glossy_base.clone();
    glossy_shear.instances[0].material =
        glossy_shear.instances[0]
            .material
            .with_contact_shading(ContactShadingConfig {
                shear_norm: 1.0,
                ..Default::default()
            });
    let g_shear = renderer.render(&glossy_shear).expect("glossy shear");
    assert!(
        g_base.diff(&g_shear).unwrap().diff_pixels > 50,
        "shear_norm must measurably widen specular roughness"
    );

    let mut glossy_sub = glossy_base.clone();
    glossy_sub.instances[0].material =
        glossy_sub.instances[0]
            .material
            .with_contact_shading(ContactShadingConfig {
                subcutaneous_contrast: 1.0,
                ..Default::default()
            });
    let g_sub = renderer.render(&glossy_sub).expect("glossy sub");
    assert!(
        g_base.diff(&g_sub).unwrap().diff_pixels > 50,
        "subcutaneous_contrast must measurably tighten specular roughness"
    );
    assert!(
        g_shear.diff(&g_sub).unwrap().diff_pixels > 50,
        "shear_norm and subcutaneous_contrast must diverge on specular highlight"
    );
}

#[test]
fn adversarial_pass1_antipodality_voronoi_clamp_shear_neg_zero_and_full_8field_hash() {
    use std::collections::BTreeSet;

    // 1. P1 #2B: Shortest-hemisphere antipodality (`dot4 < 0`) across -170 deg vs +170 deg seam.
    //    Canonical w >= 0 quaternions have dot4 = cos(170 deg) = -0.9848 < 0; without sign flip
    //    a 50/50 blend would collapse to 0 deg instead of taking the 20 deg short arc through 180 deg!
    let q_neg170 = quat_from_rotation_y((-170.0_f32).to_radians());
    let q_pos170 = quat_from_rotation_y((170.0_f32).to_radians());
    let anti_pal = [
        trs_mat4(Vec3::ZERO, q_neg170, Vec3::ONE),
        trs_mat4(Vec3::ZERO, q_pos170, Vec3::ONE),
    ];
    let v_x = [Vertex::new([1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0])];
    let inf_half = [SkinInfluence::from_two(0, 0.5, 1, 0.5).unwrap()];
    let mut out_anti = v_x;
    skin_vertices_dqs_into(
        &v_x,
        &inf_half,
        &anti_pal,
        &TierADeformParams::default(),
        &mut out_anti,
    )
    .expect("antipodality short-arc");
    assert!(
        (out_anti[0].position[0] + 1.0).abs() <= 1e-5 && out_anti[0].position[2].abs() <= 1e-5,
        "(-170, +170) 50/50 DQS blend must land at 180 deg (-1, 0, 0), got {:?}",
        out_anti[0].position
    );

    // 2. P1 #1A: Strict -0.0 -> +0.0 bit canonicalization on 180 deg rotation outputs.
    let rot180_pal = [trs_mat4(
        Vec3::ZERO,
        quat_from_rotation_y(std::f32::consts::PI),
        Vec3::ONE,
    )];
    let zero_verts = [
        Vertex::new([-0.0, 0.0, -0.0], [0.0, 1.0, -0.0], [-0.0, 0.0]),
        Vertex::new([0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, -0.0]),
    ];
    let rigid0 = [SkinInfluence::rigid(0); 2];
    let mut out_zero = zero_verts;
    skin_vertices_dqs_into(
        &zero_verts,
        &rigid0,
        &rot180_pal,
        &TierADeformParams::default(),
        &mut out_zero,
    )
    .expect("neg zero canonicalization");
    for v in &out_zero {
        for c in v.position.into_iter().chain(v.normal).chain(v.uv) {
            if c == 0.0 {
                assert_eq!(c.to_bits(), 0, "leaked -0.0 bit in DQS output: {v:?}");
            }
        }
    }

    // 3. P1 #2A: Live Voronoi capsule crease self-intersection clamp + equal-weight tie-break.
    let identity_pal = [
        trs_mat4(Vec3::ZERO, Quat::IDENTITY, Vec3::ONE),
        trs_mat4(Vec3::ZERO, Quat::IDENTITY, Vec3::ONE),
    ];
    let cp_voronoi = CapsuleCreasePair {
        bone_a: 0,
        bone_b: 1,
        a_start: Vec3::new(0.0, 0.05, 0.0),
        a_end: Vec3::new(0.0, 0.02, 0.0),
        a_radius: 0.03,
        b_start: Vec3::new(0.0, -0.02, 0.0),
        b_end: Vec3::new(0.0, -0.05, 0.0),
        b_radius: 0.03,
        bend_angle_rad: 1.2,
        bulge_height: 0.0, // isolate pure Voronoi clamp without rim bulge
        crease_band: 0.25,
        dorsal_dir: None,
    };
    let vor_verts = [
        Vertex::new([0.0, -0.008, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0]),
        Vertex::new([0.0, -0.008, 0.0], [0.0, 0.0, 1.0], [0.5, 0.5]),
    ];
    let vor_infs = [
        SkinInfluence::from_two(0, 0.8, 1, 0.2).unwrap(),
        SkinInfluence::from_two(0, 0.5, 1, 0.5).unwrap(),
    ];
    let mut vor_out = vor_verts;
    skin_vertices_dqs_into(
        &vor_verts,
        &vor_infs,
        &identity_pal,
        &TierADeformParams {
            crease_pairs: std::slice::from_ref(&cp_voronoi),
            soft_pads: &[],
            muscles: &[],
            recompute_normals_fd: false,
        },
        &mut vor_out,
    )
    .expect("voronoi crease clamp");
    for (idx, v) in vor_out.iter().enumerate() {
        assert!(
            v.position[1].abs() <= 1e-5,
            "voronoi clamp[{idx}] should push y=-0.008 onto bisector y=0.0, got {:?}",
            v.position
        );
    }

    // 4. P1 #1B + #3: Sheared matrix, degenerate scale, OOB bone_idx, non-unit dorsal_dir rejected atomically.
    let sentinel = [Vertex::new([42.0; 3], [0.0, 1.0, 0.0], [0.0; 2])];
    let sheared_pal = [[
        1.0, 0.0, 0.0, 0.0, // c0
        0.0, 1.0, 0.0, 0.0, // c1
        0.8, 0.0, 1.0, 0.0, // c2 sheared
        0.0, 0.0, 0.0, 1.0, // t
    ]];
    let mut out_s = sentinel;
    let err = skin_vertices_dqs_into(
        &v_x,
        &[SkinInfluence::rigid(0)],
        &sheared_pal,
        &TierADeformParams::default(),
        &mut out_s,
    )
    .expect_err("sheared matrix must fail loudly");
    assert_eq!(err.code, "E-RENDER");
    assert_eq!(out_s, sentinel);

    let degen_scale_pal = [[
        1.0e-7, 0.0, 0.0, 0.0, //
        0.0, 1.0e4, 0.0, 0.0, //
        0.0, 0.0, 1.0e4, 0.0, //
        0.0, 0.0, 0.0, 1.0, //
    ]];
    let err = skin_vertices_dqs_into(
        &v_x,
        &[SkinInfluence::rigid(0)],
        &degen_scale_pal,
        &TierADeformParams::default(),
        &mut out_s,
    )
    .expect_err("degenerate column scale must fail");
    assert_eq!(err.code, "E-RENDER");
    assert_eq!(out_s, sentinel);

    let oob_pad = SoftPadDeformSpec {
        bone_idx: Some(5),
        contact_center: Vec3::ZERO,
        prop_normal: Vec3::Y,
        palmar_dir: Vec3::NEG_Y,
        indentation: 0.001,
        patch_radius: 0.004,
        bulge_inner_radius: 0.004,
        bulge_outer_radius: 0.008,
        peak_radial_bulge: 0.001,
        axial_flare: 0.1,
    };
    assert_eq!(
        skin_vertices_dqs_into(
            &v_x,
            &[SkinInfluence::rigid(0)],
            &identity_pal,
            &TierADeformParams {
                soft_pads: &[oob_pad],
                ..Default::default()
            },
            &mut out_s,
        )
        .expect_err("oob pad bone")
        .code,
        "E-RENDER"
    );
    let oob_mus = MuscleBellyDeformSpec {
        bone_idx: Some(5),
        origin: Vec3::ZERO,
        insertion: Vec3::Y,
        belly_radius: 0.05,
        bulge_ratio: 0.1,
        tension_norm: 0.5,
        peak_displacement: 0.01,
    };
    assert_eq!(
        skin_vertices_dqs_into(
            &v_x,
            &[SkinInfluence::rigid(0)],
            &identity_pal,
            &TierADeformParams {
                muscles: &[oob_mus],
                ..Default::default()
            },
            &mut out_s,
        )
        .expect_err("oob muscle bone")
        .code,
        "E-RENDER"
    );
    let mut bad_dorsal_cp = cp_voronoi;
    bad_dorsal_cp.dorsal_dir = Some(Vec3::new(0.0, 0.0, 2.0));
    assert_eq!(
        skin_vertices_dqs_into(
            &v_x,
            &[SkinInfluence::rigid(0)],
            &identity_pal,
            &TierADeformParams {
                crease_pairs: &[bad_dorsal_cp],
                ..Default::default()
            },
            &mut out_s,
        )
        .expect_err("non-unit dorsal_dir")
        .code,
        "E-RENDER"
    );

    // 5. P1 #3 + P2 #2: ContactShadingConfig -0.0 parity, pairwise-unique 8-field ir_hash sweep,
    //    and complete NaN/Inf/range validation across all 8 fields.
    let make_frame = |cs: ContactShadingConfig| Frame {
        tick: 5,
        elapsed_s: 0.1,
        instances: vec![Instance::new(
            1,
            "pad",
            Primitive::sphere(0.2),
            Vec3::ZERO,
            Material::matte(0.7, 0.5, 0.4, 0.5).with_contact_shading(cs),
        )],
        ..Default::default()
    };
    let neg_zero_cs = ContactShadingConfig {
        blanch_intensity: -0.0,
        shear_norm: -0.0,
        crease_darkening: -0.0,
        motion_fold_slope: -0.0,
        contact_ao_weight: -0.0,
        tension_norm: -0.0,
        subcutaneous_contrast: -0.0,
        fold_frequency: 16.0,
    };
    assert!(neg_zero_cs.is_default());
    assert_eq!(
        make_frame(neg_zero_cs).ir_hash().unwrap(),
        make_frame(ContactShadingConfig::DEFAULT).ir_hash().unwrap()
    );

    let variants = [
        ContactShadingConfig::DEFAULT,
        ContactShadingConfig {
            blanch_intensity: 0.3,
            ..Default::default()
        },
        ContactShadingConfig {
            shear_norm: 0.3,
            ..Default::default()
        },
        ContactShadingConfig {
            crease_darkening: 0.3,
            ..Default::default()
        },
        ContactShadingConfig {
            motion_fold_slope: 0.3,
            ..Default::default()
        },
        ContactShadingConfig {
            contact_ao_weight: 0.3,
            ..Default::default()
        },
        ContactShadingConfig {
            tension_norm: 0.3,
            ..Default::default()
        },
        ContactShadingConfig {
            subcutaneous_contrast: 0.3,
            ..Default::default()
        },
        ContactShadingConfig {
            fold_frequency: 24.0,
            ..Default::default()
        },
    ];
    let mut hashes = BTreeSet::new();
    for v in variants {
        hashes.insert(make_frame(v).ir_hash().unwrap());
    }
    assert_eq!(
        hashes.len(),
        variants.len(),
        "every single ContactShadingConfig field must affect ir_hash uniquely"
    );

    for bad_val in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -0.01, 1.01] {
        for bad_cs in [
            ContactShadingConfig {
                blanch_intensity: bad_val,
                ..Default::default()
            },
            ContactShadingConfig {
                shear_norm: bad_val,
                ..Default::default()
            },
            ContactShadingConfig {
                crease_darkening: bad_val,
                ..Default::default()
            },
            ContactShadingConfig {
                motion_fold_slope: bad_val,
                ..Default::default()
            },
            ContactShadingConfig {
                contact_ao_weight: bad_val,
                ..Default::default()
            },
            ContactShadingConfig {
                tension_norm: bad_val,
                ..Default::default()
            },
            ContactShadingConfig {
                subcutaneous_contrast: bad_val,
                ..Default::default()
            },
        ] {
            assert_eq!(
                make_frame(bad_cs).validate().expect_err("bad field").code,
                "E-RENDER"
            );
        }
    }
    for bad_freq in [
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        0.0,
        5.0e-4,
        256.1,
    ] {
        let bad_cs = ContactShadingConfig {
            fold_frequency: bad_freq,
            ..Default::default()
        };
        assert_eq!(
            make_frame(bad_cs)
                .validate()
                .expect_err("bad fold_frequency")
                .code,
            "E-RENDER"
        );
    }
}

#[test]
fn issue_337_dqs_distant_muscle_culling_matches_bit_exact_and_validates_atomically() {
    let bind: Vec<Vertex> = (0..128)
        .flat_map(|j| {
            (0..256).map(move |i| {
                Vertex::new(
                    [(i as f32 - 128.0) * 0.001, 0.0, (j as f32 - 64.0) * 0.001],
                    [0.0, 1.0, 0.0],
                    [0.0, 0.0],
                )
            })
        })
        .collect();
    let weights = vec![SkinInfluence::rigid(0); bind.len()];
    let pose = [Mat4::IDENTITY.to_cols_array(); 2];
    let local = MuscleBellyDeformSpec {
        origin: Vec3::new(-0.13, 0.0, 0.0),
        insertion: Vec3::new(0.13, 0.0, 0.0),
        belly_radius: 0.03,
        peak_displacement: 0.008,
        bulge_ratio: 0.2,
        tension_norm: 0.7,
        bone_idx: Some(0),
    };

    let mut reference = bind.clone();
    skin_vertices_dqs_into(
        &bind,
        &weights,
        &pose,
        &TierADeformParams {
            muscles: &[local],
            ..Default::default()
        },
        &mut reference,
    )
    .expect("reference 1-muscle DQS");

    let changed = bind
        .iter()
        .zip(&reference)
        .filter(|(b, r)| {
            b.position.map(f32::to_bits) != r.position.map(f32::to_bits)
                || b.normal.map(f32::to_bits) != r.normal.map(f32::to_bits)
        })
        .count();
    assert_eq!(
        changed, 15_360,
        "Issue #337 synthetic grid should deform 15,360 / 32,768 vertices"
    );

    for (count, extra_bone) in [(8usize, 0u16), (64, 0), (64, 1)] {
        let mut muscles = vec![local];
        for i in 1..count {
            let dz = Vec3::Z * (0.5 + i as f32 * 0.08);
            muscles.push(MuscleBellyDeformSpec {
                origin: local.origin + dz,
                insertion: local.insertion + dz,
                bone_idx: Some(extra_bone),
                ..local
            });
        }
        let mut out = bind.clone();
        skin_vertices_dqs_into(
            &bind,
            &weights,
            &pose,
            &TierADeformParams {
                muscles: &muscles,
                ..Default::default()
            },
            &mut out,
        )
        .expect("distant muscle DQS");
        for (vi, (got, exp)) in out.iter().zip(&reference).enumerate() {
            assert_eq!(
                got.position.map(f32::to_bits),
                exp.position.map(f32::to_bits),
                "pos mismatch at vertex {vi} for ({count}, {extra_bone})"
            );
            assert_eq!(
                got.normal.map(f32::to_bits),
                exp.normal.map(f32::to_bits),
                "normal mismatch at vertex {vi} for ({count}, {extra_bone})"
            );
            assert_eq!(
                got.uv.map(f32::to_bits),
                exp.uv.map(f32::to_bits),
                "uv mismatch at vertex {vi} for ({count}, {extra_bone})"
            );
        }
    }

    // Sequential overlapping muscles: modifier 0 pushes a vertex from outside
    // modifier 1's rest radius into modifier 1's active belly, plus a zero-weight
    // bone muscle that must be a no-op.
    let push_verts = vec![
        Vertex::new([0.0, 0.05, 0.0], [0.0, 1.0, 0.0], [0.1, 0.2]),
        Vertex::new([0.0, 0.089, 0.0], [0.0, 1.0, 0.0], [0.3, 0.4]),
        Vertex::new([0.0, 0.091, 0.0], [0.0, 1.0, 0.0], [0.5, 0.6]),
    ];
    let push_infs = vec![SkinInfluence::rigid(0); push_verts.len()];
    let pusher = MuscleBellyDeformSpec {
        origin: Vec3::new(-0.2, 0.0, 0.0),
        insertion: Vec3::new(0.2, 0.0, 0.0),
        belly_radius: 0.10,
        peak_displacement: 0.08,
        bulge_ratio: 0.35,
        tension_norm: 1.0,
        bone_idx: Some(0),
    };
    let receiver = MuscleBellyDeformSpec {
        origin: Vec3::new(-0.2, 0.088, 0.0),
        insertion: Vec3::new(0.2, 0.088, 0.0),
        belly_radius: 0.035,
        peak_displacement: 0.025,
        bulge_ratio: 0.35,
        tension_norm: 1.0,
        bone_idx: Some(0),
    };
    let zero_weight_bone = MuscleBellyDeformSpec {
        bone_idx: Some(1),
        ..receiver
    };

    let mut out_only_second = push_verts.clone();
    skin_vertices_dqs_into(
        &push_verts,
        &push_infs,
        &pose,
        &TierADeformParams {
            muscles: &[receiver],
            ..Default::default()
        },
        &mut out_only_second,
    )
    .expect("second muscle only");
    assert_eq!(
        out_only_second[0].position[1].to_bits(),
        push_verts[0].position[1].to_bits(),
        "vertex 0 must start strictly outside receiver before pusher moves it"
    );

    let mut out_only_first = push_verts.clone();
    skin_vertices_dqs_into(
        &push_verts,
        &push_infs,
        &pose,
        &TierADeformParams {
            muscles: &[pusher],
            ..Default::default()
        },
        &mut out_only_first,
    )
    .expect("first muscle only");
    let mut out_pair = push_verts.clone();
    skin_vertices_dqs_into(
        &push_verts,
        &push_infs,
        &pose,
        &TierADeformParams {
            muscles: &[pusher, receiver],
            ..Default::default()
        },
        &mut out_pair,
    )
    .expect("sequential overlapping pair");
    let mut out_pair_plus_zero = push_verts.clone();
    skin_vertices_dqs_into(
        &push_verts,
        &push_infs,
        &pose,
        &TierADeformParams {
            muscles: &[pusher, receiver, zero_weight_bone],
            ..Default::default()
        },
        &mut out_pair_plus_zero,
    )
    .expect("sequential pair plus zero-weight bone");

    assert!(
        out_pair[0].position[1] != out_only_first[0].position[1],
        "first muscle must push vertex 0 into second muscle's active belly (got {:?} vs {:?})",
        out_pair[0].position,
        out_only_first[0].position
    );
    for (vi, (a, b)) in out_pair.iter().zip(&out_pair_plus_zero).enumerate() {
        assert_eq!(
            a.position.map(f32::to_bits),
            b.position.map(f32::to_bits),
            "v{vi}"
        );
        assert_eq!(
            a.normal.map(f32::to_bits),
            b.normal.map(f32::to_bits),
            "v{vi}"
        );
    }

    // Atomicity: an invalid 64th descriptor must fail validation before any vertex
    // in `out` is overwritten, leaving sentinel contents bit-for-bit untouched.
    let sentinel = vec![Vertex::new([9.0, -8.0, 7.0], [0.0, 0.0, 1.0], [0.25, 0.75]); bind.len()];
    let mut muscles_bad = vec![local; MAX_TIER_A_MUSCLES];
    muscles_bad[MAX_TIER_A_MUSCLES - 1] = MuscleBellyDeformSpec {
        belly_radius: 0.0,
        ..local
    };
    let mut out_untouched = sentinel.clone();
    let err = skin_vertices_dqs_into(
        &bind,
        &weights,
        &pose,
        &TierADeformParams {
            muscles: &muscles_bad,
            ..Default::default()
        },
        &mut out_untouched,
    )
    .expect_err("invalid late muscle must fail");
    assert_eq!(err.code, "E-RENDER");
    for (vi, (got, exp)) in out_untouched.iter().zip(&sentinel).enumerate() {
        assert_eq!(
            got.position.map(f32::to_bits),
            exp.position.map(f32::to_bits),
            "out[{vi}] mutated on invalid late muscle"
        );
        assert_eq!(
            got.normal.map(f32::to_bits),
            exp.normal.map(f32::to_bits),
            "out[{vi}] normal mutated on invalid late muscle"
        );
    }
}
