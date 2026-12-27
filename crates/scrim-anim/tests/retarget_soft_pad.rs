#![forbid(unsafe_code)]

use std::f64::consts::PI;

use scrim_anim::{
    Bone, ContactPadSpec, ContactSolverConfig, HILL_MAX_REST_PENNATION_RAD, HillMusclePathPoint,
    HillMuscleSpec, JointAxisKind, JointFrame, JointLimitSpec, MAX_HILL_ITERS, MAX_MUSCLES,
    MAX_SOFT_PADS, MAX_VIA_POINTS, ModelPose, PadContactDiagnostic, Skeleton, SoftPadEvalInput,
    SoftPadMaterial, SoftPadMaterialSpec, Trs, build_contact_shading_channels,
    eval_hill_mtu_length, evaluate_hill_muscles, evaluate_soft_pad, evaluate_soft_pad_clip_step,
    evaluate_soft_pads, hill_active_force_length, hill_force_velocity, hill_passive_force_length,
    hill_tendon_force_strain, pad_annular_bulge_profile, pad_palmar_mask,
    solve_hill_mtu_equilibrium, solve_multi_contact_lm,
};
use scrim_math::dmath;
use scrim_math::glam::{Quat, Vec3};
use scrim_math::sdf::{SdfNode, SdfPrimitive};
use scrim_math::spatial::quat_from_rotation_x;

fn make_contact(penetration: f32, r_prop: f32, enabled: bool) -> PadContactDiagnostic {
    PadContactDiagnostic {
        pad_idx: 0,
        bone_idx: 1,
        enabled,
        signed_distance: -penetration,
        gap: if penetration < 0.0 { -penetration } else { 0.0 },
        penetration: if penetration > 0.0 { penetration } else { 0.0 },
        target_error: 0.0,
        normal_alignment_deg: 0.0,
        engagement_alpha: if enabled && penetration > 0.0 {
            1.0
        } else {
            0.0
        },
        world_point: Vec3::ZERO,
        world_normal: Vec3::NEG_Y,
        sdf_normal: Vec3::Y,
        min_curvature_radius: r_prop,
        force_world: Vec3::new(0.15, -1.0, 0.0),
        normal_force: 1.0,
        tangent_force: Vec3::new(0.15, 0.0, 0.0),
    }
}

fn make_biceps_spec() -> HillMuscleSpec {
    HillMuscleSpec {
        muscle_id: 7,
        path: vec![
            HillMusclePathPoint {
                bone_idx: 0,
                local_point: Vec3::new(0.0, 0.25, 0.02),
            },
            HillMusclePathPoint {
                bone_idx: 1,
                local_point: Vec3::new(0.0, -0.04, 0.03),
            },
        ],
        max_isometric_force: 500.0,
        optimal_fiber_length: 0.12,
        tendon_slack_length: 0.16,
        rest_pennation_rad: 0.20,
        max_shortening_speed: 10.0,
        parallel_damping: 0.1,
        tendon_linear_stiffness: 37.5,
        tendon_toe_strain: 0.02,
        max_iters: 24,
    }
}

#[test]
fn oracle2_hertz_scaling_curvatures_hunt_crossley_restitution_ciocarlie_and_volume_conservation() {
    let mat = SoftPadMaterial::fingertip_default();

    // 1. Exact Hertz f_n(2δ) / f_n(δ) == 2^(3/2) on flat surface (R_2 = ∞, δ <= 0.45 h_pad).
    let d1 = 0.0005_f32;
    let d2 = 0.0010_f32;
    let out1 = evaluate_soft_pad(
        &mat,
        &SoftPadEvalInput {
            contact: make_contact(d1, f32::INFINITY, true),
            friction_mu: 0.7,
            delta_dot: 0.0,
            spin_torque_nm: 0.0,
            tangent_force_override: Some(Vec3::ZERO),
            dorsal_normal_world: None,
        },
    )
    .expect("hertz d1");
    let out2 = evaluate_soft_pad(
        &mat,
        &SoftPadEvalInput {
            contact: make_contact(d2, f32::INFINITY, true),
            friction_mu: 0.7,
            delta_dot: 0.0,
            spin_torque_nm: 0.0,
            tangent_force_override: Some(Vec3::ZERO),
            dorsal_normal_world: None,
        },
    )
    .expect("hertz d2");
    assert!((out1.effective_radius - mat.pad_radius()).abs() <= 1e-6);
    assert_eq!(out1.backing_multiplier, 1.0);
    assert_eq!(out2.backing_multiplier, 1.0);
    let ratio = f64::from(out2.normal_force) / f64::from(out1.normal_force);
    let exact_ratio = 2.0_f64 * 2.0_f64.sqrt();
    assert!(
        (ratio - exact_ratio).abs() / exact_ratio <= 1e-5,
        "Hertz 2^(3/2) scaling mismatch: got {ratio} expected {exact_ratio}"
    );
    // Peak pressure == 1.5 * mean pressure == 1.5 * f_n / (π a^2).
    let r_a = f64::from(out2.patch_radius);
    let expected_mean = f64::from(out2.normal_force) / (PI * r_a * r_a);
    assert!((f64::from(out2.mean_pressure_pa) - expected_mean).abs() / expected_mean <= 1e-5);
    assert!(
        (f64::from(out2.peak_pressure_pa) - 1.5 * expected_mean).abs() / (1.5 * expected_mean)
            <= 1e-5
    );

    // 2. Curvature handling: convex sphere, sharp edge R_2 = 0.0, concave socket R_2 = -R_1.
    let out_conv = evaluate_soft_pad(
        &mat,
        &SoftPadEvalInput {
            contact: make_contact(0.001, 0.008, true),
            friction_mu: 0.7,
            delta_dot: 0.0,
            spin_torque_nm: 0.0,
            tangent_force_override: Some(Vec3::ZERO),
            dorsal_normal_world: None,
        },
    )
    .expect("convex");
    assert!(
        (out_conv.effective_radius - 0.004).abs() <= 1e-5,
        "equal spheres should give R_eff = R/2: {}",
        out_conv.effective_radius
    );

    let out_sharp = evaluate_soft_pad(
        &mat,
        &SoftPadEvalInput {
            contact: make_contact(0.001, 0.0, true),
            friction_mu: 0.7,
            delta_dot: 0.0,
            spin_torque_nm: 0.0,
            tangent_force_override: Some(Vec3::ZERO),
            dorsal_normal_world: None,
        },
    )
    .expect("sharp edge");
    assert!(out_sharp.effective_radius.is_finite() && out_sharp.effective_radius > 0.0);
    assert!(out_sharp.normal_force.is_finite() && out_sharp.normal_force > 0.0);

    let out_concave = evaluate_soft_pad(
        &mat,
        &SoftPadEvalInput {
            contact: make_contact(0.0015, -mat.pad_radius(), true),
            friction_mu: 0.7,
            delta_dot: 0.0,
            spin_torque_nm: 0.0,
            tangent_force_override: Some(Vec3::ZERO),
            dorsal_normal_world: None,
        },
    )
    .expect("concave socket");
    assert!(
        (out_concave.effective_radius - 10.0 * mat.pad_radius()).abs() <= 1e-5,
        "conforming concave socket should cap at 10 * R_1: {}",
        out_concave.effective_radius
    );
    assert!(out_concave.peak_radial_bulge.is_finite() && out_concave.peak_radial_bulge < 0.01);

    // 3. Dorsal backing stiffening activates smoothly past 0.45 * h_pad and stays finite at δ >= h_pad.
    let out_deep = evaluate_soft_pad(
        &mat,
        &SoftPadEvalInput {
            contact: make_contact(0.005, f32::INFINITY, true), // > h_pad = 0.004
            friction_mu: 0.7,
            delta_dot: 0.0,
            spin_torque_nm: 0.0,
            tangent_force_override: Some(Vec3::ZERO),
            dorsal_normal_world: None,
        },
    )
    .expect("deep backing");
    assert!(out_deep.backing_multiplier > 10.0 && out_deep.normal_force.is_finite());

    // 4. Hunt–Crossley non-adhesion and RK4 bounce restitution verification across e ∈ {0.5, 0.7, 1.0}.
    let out_zero = evaluate_soft_pad(
        &mat,
        &SoftPadEvalInput {
            contact: make_contact(0.0, f32::INFINITY, true),
            friction_mu: 0.7,
            delta_dot: 5.0,
            spin_torque_nm: 0.0,
            tangent_force_override: Some(Vec3::ZERO),
            dorsal_normal_world: None,
        },
    )
    .expect("zero delta");
    assert_eq!(out_zero.normal_force, 0.0);
    assert_eq!(out_zero.peak_radial_bulge, 0.0);

    let out_sep = evaluate_soft_pad(
        &mat,
        &SoftPadEvalInput {
            contact: make_contact(0.001, f32::INFINITY, true),
            friction_mu: 0.7,
            delta_dot: -10.0,
            spin_torque_nm: 0.0,
            tangent_force_override: Some(Vec3::ZERO),
            dorsal_normal_world: None,
        },
    )
    .expect("fast separation");
    assert_eq!(out_sep.normal_force, 0.0, "Hunt-Crossley must never adhere");

    for target_e in [0.5_f32, 0.7, 1.0] {
        let bounce_mat = SoftPadMaterial::new(SoftPadMaterialSpec {
            e1_pa: 80_000.0,
            pad_radius: 0.010,
            pad_thickness: 0.020, // keep δ < 0.45 h_pad during bounce so pure Hunt–Crossley applies
            restitution: target_e,
            ref_impact_speed: 0.5,
            dorsal_backing_stiffness: 0.0,
            ..SoftPadMaterialSpec::default()
        })
        .expect("bounce mat");
        let mass = 0.02_f64;
        let v_in = 0.5_f64;
        let k_h = (4.0 / 3.0) * bounce_mat.effective_modulus_pa() * f64::from(0.010_f32).sqrt();
        let alpha = bounce_mat.alpha_hc();
        let acc = |delta: f64, v: f64| -> f64 {
            if delta <= 0.0 {
                0.0
            } else {
                let f = dmath::max_f64(k_h * delta * delta.sqrt() * (1.0 + alpha * v), 0.0);
                -f / mass
            }
        };
        let dt = 2.0e-5_f64;
        let mut delta = 1.0e-9_f64;
        let mut vel = v_in;
        for _ in 0..20_000 {
            let k1x = vel;
            let k1v = acc(delta, vel);
            let k2x = vel + 0.5 * dt * k1v;
            let k2v = acc(delta + 0.5 * dt * k1x, k2x);
            let k3x = vel + 0.5 * dt * k2v;
            let k3v = acc(delta + 0.5 * dt * k2x, k3x);
            let k4x = vel + dt * k3v;
            let k4v = acc(delta + dt * k3x, k4x);
            delta += (dt / 6.0) * (k1x + 2.0 * k2x + 2.0 * k3x + k4x);
            vel += (dt / 6.0) * (k1v + 2.0 * k2v + 2.0 * k3v + k4v);
            if delta <= 0.0 && vel < 0.0 {
                break;
            }
        }
        let measured_e = (-vel) / v_in;
        assert!(
            (measured_e - f64::from(target_e)).abs() <= 0.025,
            "Hunt–Crossley bounce restitution mismatch for e={target_e}: measured={measured_e}"
        );
    }

    // e = 0.0 remains finite and heavily damped via HC_MIN_RESTITUTION_FLOOR.
    let dead_mat = SoftPadMaterial::new(SoftPadMaterialSpec {
        restitution: 0.0,
        ..SoftPadMaterialSpec::default()
    })
    .expect("e=0 mat");
    assert!(dead_mat.alpha_hc().is_finite() && dead_mat.alpha_hc() > 10.0);

    // 5. Ciocarlie elliptic limit surface: mu=0 zeroes shear/spin; over-limit projects to s_ls == 1.0;
    //    pure spin capacity equals (3π/16) μ a f_n; normal component is stripped from tangent_force_override.
    let out_mu0 = evaluate_soft_pad(
        &mat,
        &SoftPadEvalInput {
            contact: make_contact(0.001, f32::INFINITY, true),
            friction_mu: 0.0,
            delta_dot: 0.0,
            spin_torque_nm: 0.05,
            tangent_force_override: Some(Vec3::new(10.0, 5.0, 0.0)),
            dorsal_normal_world: None,
        },
    )
    .expect("mu=0");
    assert_eq!(out_mu0.tangent_force, Vec3::ZERO);
    assert_eq!(out_mu0.spin_torque_nm, 0.0);
    assert_eq!(out_mu0.max_spin_torque_nm, 0.0);
    assert!(!out_mu0.is_slipping);

    let mu = 0.7_f32;
    let out_slip = evaluate_soft_pad(
        &mat,
        &SoftPadEvalInput {
            contact: make_contact(0.0015, f32::INFINITY, true),
            friction_mu: mu,
            delta_dot: 0.0,
            spin_torque_nm: 0.01,
            // Include a spurious normal component (+5 Y) that must be stripped cleanly.
            tangent_force_override: Some(Vec3::new(4.0, 5.0, 3.0)),
            dorsal_normal_world: None,
        },
    )
    .expect("ciocarlie slip");
    assert!(out_slip.is_slipping && out_slip.limit_surface_ratio > 1.0);
    assert!(
        out_slip.tangent_force.y.abs() <= 1e-6,
        "tangent force must be orthogonal to sdf_normal: {:?}",
        out_slip.tangent_force
    );
    let expected_tau_max = (3.0 * PI / 16.0)
        * f64::from(mu)
        * f64::from(out_slip.patch_radius)
        * f64::from(out_slip.normal_force);
    assert!(
        (f64::from(out_slip.max_spin_torque_nm) - expected_tau_max).abs() / expected_tau_max
            <= 1e-5
    );
    let ft_norm = f64::from(out_slip.tangent_force.length());
    let rt_post = ft_norm / (f64::from(mu) * f64::from(out_slip.normal_force));
    let rtau_post = f64::from(out_slip.spin_torque_nm) / expected_tau_max;
    let post_ls = (rt_post * rt_post + rtau_post * rtau_post).sqrt();
    assert!(
        (post_ls - 1.0).abs() <= 1e-4,
        "Ciocarlie projected limit-surface norm should be 1.0, got {post_ls}"
    );

    // 6. Exact volume conservation of annular lateral bulge across both flat and concave contacts.
    for out_case in [&out2, &out_concave] {
        let r_in = f64::from(out_case.bulge_inner_radius);
        let r_out = f64::from(out_case.bulge_outer_radius);
        let n_steps = 1024usize;
        let dr = (r_out - r_in) / (n_steps as f64);
        let mut v_num = 0.0_f64;
        for i in 0..n_steps {
            let r = r_in + ((i as f64) + 0.5) * dr;
            let b = f64::from(pad_annular_bulge_profile(
                r as f32,
                out_case.bulge_inner_radius,
                out_case.bulge_outer_radius,
                out_case.peak_radial_bulge,
            ));
            v_num += 2.0 * PI * r * b * dr;
        }
        let target_v = f64::from(out_case.bulge_volume);
        assert!(
            (v_num - target_v).abs() / target_v <= 1e-3,
            "annular bulge volume mismatch: integrated={v_num} target={target_v}"
        );
    }

    // 7. Palmar mask keeps dorsal nail rigidly anchored (0.0) and palmar pulp active (1.0).
    assert_eq!(pad_palmar_mask(Vec3::NEG_Z, Vec3::Z), 0.0);
    assert_eq!(pad_palmar_mask(Vec3::Z, Vec3::Z), 1.0);
    let mid_mask = pad_palmar_mask(Vec3::new(1.0, 0.0, 0.1), Vec3::Z);
    assert!(mid_mask > 0.0 && mid_mask < 1.0);

    // 8. Stateless clip-step seek-order invariance.
    let step_inp = SoftPadEvalInput {
        contact: make_contact(0.0012, f32::INFINITY, true),
        friction_mu: 0.7,
        delta_dot: 0.0,
        spin_torque_nm: 0.0,
        tangent_force_override: None,
        dorsal_normal_world: None,
    };
    let s_a = evaluate_soft_pad_clip_step(&mat, &step_inp, 0.0006, 1.0 / 60.0).expect("clip a");
    let s_b = evaluate_soft_pad_clip_step(&mat, &step_inp, 0.0006, 1.0 / 60.0).expect("clip b");
    assert_eq!(s_a, s_b);
    assert!(
        s_a.normal_force > out2.normal_force,
        "closing velocity delta_dot > 0 must raise Hunt–Crossley normal force"
    );
}

#[test]
fn oracle4_hill_1d_mtu_curves_equilibrium_residuals_pennation_and_bulge() {
    // 1. Exact analytical curve properties.
    assert_eq!(hill_active_force_length(0.45).0, 0.0);
    assert!((hill_active_force_length(1.0).0 - 1.0).abs() <= 1e-12);
    assert_eq!(hill_active_force_length(1.55).0, 0.0);
    assert_eq!(hill_passive_force_length(1.0).0, 0.0);
    assert!((hill_passive_force_length(1.6).0 - 1.0).abs() <= 1e-12);
    assert!((hill_tendon_force_strain(1.04, 37.5, 0.02).0 - 1.0).abs() <= 1e-12);
    assert_eq!(hill_force_velocity(-1.0), 0.0);
    assert!((hill_force_velocity(0.0) - 1.0).abs() <= 1e-12);
    assert!(hill_force_velocity(1.0) > 1.4 && hill_force_velocity(1.0) <= 1.5);

    // 2. Equilibrium residual <= 1e-9 across slack, passive, isometric, concentric, eccentric,
    //    steep descending limb, high pennation, and extreme stretch!
    let spec = make_biceps_spec();
    let cases = [
        // (mtu_length, activation, vel_norm, expect_slack)
        (0.10_f32, 1.0_f32, 0.0_f32, true), // L_mt < L_t0 -> slack
        (0.24_f32, 0.0_f32, 0.0_f32, true), // relaxed unstretched -> slack
        (0.28_f32, 0.8_f32, 0.0_f32, false), // isometric near optimal
        (0.28_f32, 0.8_f32, -0.4_f32, false), // concentric shortening
        (0.28_f32, 0.8_f32, 0.5_f32, false), // eccentric lengthening
        (0.32_f32, 1.0_f32, 0.0_f32, false), // steep descending limb (l_m > 1.2)
        (0.35_f32, 0.0_f32, 0.0_f32, false), // pure passive stretch (a = 0, f_PE > 0)
        (0.70_f32, 1.0_f32, 0.0_f32, false), // extreme 2.5x stretch (overflow-proof!)
    ];
    for (mtu_len, act, vel, expect_slack) in cases {
        let ev = solve_hill_mtu_equilibrium(&spec, mtu_len, act, vel)
            .unwrap_or_else(|e| panic!("failed case ({mtu_len}, {act}, {vel}): {e}"));
        assert_eq!(
            ev.is_slack, expect_slack,
            "slack mismatch on ({mtu_len}, {act}, {vel}): {ev:?}"
        );
        assert!(
            ev.residual <= 1e-9,
            "equilibrium residual too large on ({mtu_len}, {act}, {vel}): res={}",
            ev.residual
        );
        assert!(ev.tendon_force_n.is_finite() && ev.tendon_force_n >= 0.0);
        assert!(ev.bulge_ratio >= -0.20 && ev.bulge_ratio <= 0.35);
    }

    // Concentric force < isometric force < eccentric force at identical (L_mt, a).
    let ev_con = solve_hill_mtu_equilibrium(&spec, 0.28, 0.8, -0.4).unwrap();
    let ev_iso = solve_hill_mtu_equilibrium(&spec, 0.28, 0.8, 0.0).unwrap();
    let ev_ecc = solve_hill_mtu_equilibrium(&spec, 0.28, 0.8, 0.4).unwrap();
    assert!(ev_con.tendon_force_n < ev_iso.tendon_force_n);
    assert!(ev_iso.tendon_force_n < ev_ecc.tendon_force_n);

    // High pennation angle (70°) stays bounded and convergent with zero NaN.
    let mut steep_pen = spec.clone();
    steep_pen.rest_pennation_rad = 70.0_f32.to_radians();
    let ev_pen = solve_hill_mtu_equilibrium(&steep_pen, 0.26, 0.9, 0.0).expect("steep pennation");
    assert!(ev_pen.residual <= 1e-9 && ev_pen.pennation_rad.is_finite());

    // 3. Polyline path length + batch muscle evaluation across posed skeleton.
    let skel = Skeleton::new(
        "arm",
        vec![
            Bone::new("upper", None, Trs::IDENTITY),
            Bone::new(
                "forearm",
                Some(0),
                Trs::from_translation(Vec3::new(0.0, 0.0, 0.0)),
            ),
        ],
    )
    .unwrap();
    let mut lp_ext = skel.bind_local_pose();
    lp_ext.bones[1].rotation = Quat::IDENTITY;
    let mut mp_ext = ModelPose::default();
    skel.eval_model_pose(&lp_ext, &mut mp_ext);

    let mut lp_flex = skel.bind_local_pose();
    lp_flex.bones[1].rotation = quat_from_rotation_x(-1.1);
    let mut mp_flex = ModelPose::default();
    skel.eval_model_pose(&lp_flex, &mut mp_flex);

    let l_ext = eval_hill_mtu_length(&mp_ext, &spec.path).expect("ext len");
    let l_flex = eval_hill_mtu_length(&mp_flex, &spec.path).expect("flex len");
    assert!(
        l_flex < l_ext,
        "elbow flexion should shorten biceps path: flex={l_flex} ext={l_ext}"
    );
    let batch_ext =
        evaluate_hill_muscles(std::slice::from_ref(&spec), &mp_ext, &[0.9], &[0.0]).unwrap();
    let batch_flex = evaluate_hill_muscles(&[spec], &mp_flex, &[0.9], &[0.0]).unwrap();
    assert!(
        batch_flex[0].bulge_ratio > batch_ext[0].bulge_ratio,
        "shortening muscle must bulge more radially: flex={} ext={}",
        batch_flex[0].bulge_ratio,
        batch_ext[0].bulge_ratio
    );
}

#[test]
fn end_to_end_m8_2c_to_m8_3a_handoff_shading_channels_and_negative_validation() {
    // 1. Live M8.2c solve -> M8.3a soft-pad + Hill MTU -> Layer 4 ContactShadingChannels.
    let skel = Skeleton::new(
        "finger_chain",
        vec![
            Bone::new("base", None, Trs::IDENTITY),
            Bone::new(
                "seg",
                Some(0),
                Trs::from_translation(Vec3::new(0.0, 0.04, 0.0)),
            ),
        ],
    )
    .unwrap();
    let frame = JointFrame {
        long_axis: Vec3::Y,
        flex_axis: Vec3::X,
        lateral_axis: Vec3::NEG_Z,
    };
    let spec = JointLimitSpec {
        bone_idx: 1,
        frame,
        neutral_offset: Quat::IDENTITY,
        kind: JointAxisKind::Hinge1,
        primary_rad: [-0.2, 1.5],
        secondary_rad: [0.0, 0.0],
        preferred_rad: [0.2, 0.0, 0.0],
    };
    let pad = ContactPadSpec {
        bone_idx: 1,
        local_point: Vec3::new(0.0, 0.025, 0.006),
        local_normal: Vec3::Z,
        target_depth: -0.0018,
        seat_weight: 500.0,
        pen_weight: 5_000.0,
        align_weight: 0.01,
        friction_mu: 0.7,
        opposition_strength: 1.0,
        contact_enabled: true,
    };
    let sphere = SdfNode::Transform {
        child: Box::new(SdfNode::Primitive(SdfPrimitive::Sphere { radius: 0.025 })),
        rotation_xyzw: [0.0, 0.0, 0.0, 1.0],
        translation: [0.0, 0.055, 0.036],
    };
    let mut lp = skel.bind_local_pose();
    let mut q = [0.3_f32];
    let rep = solve_multi_contact_lm(
        &skel,
        &[spec],
        &[],
        &[pad],
        &[],
        &[],
        &sphere,
        &ContactSolverConfig {
            max_iters: 8,
            coarse_start_radius: 0.0,
            wrench_force_weight: 0.0,
            wrench_torque_weight: 0.0,
            com_world: Vec3::new(0.0, 0.055, 0.036),
            characteristic_radius: 0.025,
            ..ContactSolverConfig::default()
        },
        &[0.2_f32],
        &mut lp,
        &mut q,
    )
    .expect("m8.2c solve");
    let mat = SoftPadMaterial::fingertip_default();
    let pad_inputs = vec![SoftPadEvalInput {
        contact: rep.pads[0],
        friction_mu: pad.friction_mu,
        delta_dot: 0.0,
        spin_torque_nm: 0.0,
        tangent_force_override: None,
        dorsal_normal_world: Some(Vec3::NEG_Z),
    }];
    let soft_outs = evaluate_soft_pads(&[mat], &pad_inputs).expect("soft pads");
    assert!(soft_outs[0].normal_force > 0.0 && soft_outs[0].peak_radial_bulge > 0.0);
    assert!(
        soft_outs[0].palmar_mask > 0.9,
        "palmar contact should have near-1.0 palmar_mask, got {}",
        soft_outs[0].palmar_mask
    );
    let mut nail_input = pad_inputs[0];
    nail_input.dorsal_normal_world = Some(Vec3::Z); // dorsal nail facing sphere
    let nail_out = evaluate_soft_pad(&mat, &nail_input).expect("nail-side contact");
    assert_eq!(nail_out.palmar_mask, 0.0);
    assert_eq!(nail_out.bulge_volume, 0.0);
    assert_eq!(nail_out.peak_radial_bulge, 0.0);

    let muscle = make_biceps_spec();
    let m_eval = solve_hill_mtu_equilibrium(&muscle, 0.28, 0.75, 0.0).expect("hill eval");
    let channels = build_contact_shading_channels(&soft_outs, &[m_eval], &[0.4], 0.015)
        .expect("shading channels");
    assert_eq!(channels.pads.len(), 1);
    assert_eq!(channels.muscles.len(), 1);
    let pc = channels.pads[0];
    assert!((0.0..=1.0).contains(&pc.blanch_intensity));
    assert!((0.0..=1.0).contains(&pc.shear_norm));
    assert!((0.0..=1.0).contains(&pc.crease_darkening));
    assert!((0.0..=0.015).contains(&pc.contact_ao_radius));
    assert!((0.0..=1.0).contains(&pc.contact_ao_weight));
    assert!((0.0..=1.0).contains(&pc.motion_fold_slope));
    let mc = channels.muscles[0];
    assert!((0.0..=1.0).contains(&mc.tension_norm));
    assert!((-0.20..=0.35).contains(&mc.bulge_ratio));
    assert!((0.0..=1.0).contains(&mc.subcutaneous_contrast));

    // 2. Comprehensive negative validation matrix (`E-ANIM`).
    let assert_e_anim = |res: Result<(), scrim_core::Error>, label: &str| {
        let err = res.expect_err(label);
        assert_eq!(err.code, "E-ANIM", "{label}: got {err:?}");
    };

    assert_e_anim(
        SoftPadMaterial::new(SoftPadMaterialSpec {
            e1_pa: 0.0,
            ..SoftPadMaterialSpec::default()
        })
        .map(|_| ()),
        "zero e1_pa",
    );
    assert_e_anim(
        SoftPadMaterial::new(SoftPadMaterialSpec {
            nu1: 0.55,
            ..SoftPadMaterialSpec::default()
        })
        .map(|_| ()),
        "nu1 > 0.5",
    );
    assert_e_anim(
        SoftPadMaterial::new(SoftPadMaterialSpec {
            restitution: -0.1,
            ..SoftPadMaterialSpec::default()
        })
        .map(|_| ()),
        "negative restitution",
    );
    assert_e_anim(
        SoftPadMaterial::new(SoftPadMaterialSpec {
            max_effective_radius_scale: 0.5,
            ..SoftPadMaterialSpec::default()
        })
        .map(|_| ()),
        "scale < 1.0",
    );
    assert_e_anim(
        evaluate_soft_pad(
            &mat,
            &SoftPadEvalInput {
                contact: make_contact(0.001, f32::NEG_INFINITY, true),
                friction_mu: 0.7,
                delta_dot: 0.0,
                spin_torque_nm: 0.0,
                tangent_force_override: None,
                dorsal_normal_world: None,
            },
        )
        .map(|_| ()),
        "neg inf curvature",
    );
    assert_e_anim(
        evaluate_soft_pad(
            &mat,
            &SoftPadEvalInput {
                contact: make_contact(0.001, f32::INFINITY, true),
                friction_mu: -0.1,
                delta_dot: 0.0,
                spin_torque_nm: 0.0,
                tangent_force_override: None,
                dorsal_normal_world: None,
            },
        )
        .map(|_| ()),
        "negative mu",
    );
    assert_e_anim(
        evaluate_soft_pad(
            &mat,
            &SoftPadEvalInput {
                contact: make_contact(0.001, f32::INFINITY, true),
                friction_mu: 0.7,
                delta_dot: 0.0,
                spin_torque_nm: 0.0,
                tangent_force_override: None,
                dorsal_normal_world: Some(Vec3::new(0.0, 2.0, 0.0)),
            },
        )
        .map(|_| ()),
        "non-unit dorsal normal",
    );
    assert_e_anim(
        evaluate_soft_pad_clip_step(&mat, &pad_inputs[0], 0.001, 0.0).map(|_| ()),
        "zero dt",
    );
    assert_e_anim(
        evaluate_soft_pad_clip_step(&mat, &pad_inputs[0], -0.001, 0.016).map(|_| ()),
        "negative prev_penetration",
    );
    assert_e_anim(
        evaluate_soft_pads(
            &vec![mat; MAX_SOFT_PADS + 1],
            &vec![pad_inputs[0]; MAX_SOFT_PADS + 1],
        )
        .map(|_| ()),
        "exceeds MAX_SOFT_PADS",
    );

    // Hill MTU negative validation.
    let mut bad_m = muscle.clone();
    bad_m.path.truncate(1);
    assert_e_anim(bad_m.validate(), "path < 2");
    let mut long_path = muscle.clone();
    long_path.path = vec![muscle.path[0]; MAX_VIA_POINTS + 1];
    assert_e_anim(long_path.validate(), "path > MAX_VIA_POINTS");
    let mut bad_pen = muscle.clone();
    bad_pen.rest_pennation_rad = HILL_MAX_REST_PENNATION_RAD + 0.1;
    assert_e_anim(bad_pen.validate(), "pennation > 80 deg");
    let mut bad_iters = muscle.clone();
    bad_iters.max_iters = MAX_HILL_ITERS + 1;
    assert_e_anim(bad_iters.validate(), "iters > MAX_HILL_ITERS");
    assert_e_anim(
        solve_hill_mtu_equilibrium(&muscle, 0.28, 1.5, 0.0).map(|_| ()),
        "activation > 1.0",
    );
    assert_e_anim(
        solve_hill_mtu_equilibrium(&muscle, -0.01, 0.5, 0.0).map(|_| ()),
        "negative mtu_length",
    );
    assert_e_anim(
        evaluate_hill_muscles(
            &vec![muscle.clone(); MAX_MUSCLES + 1],
            &ModelPose::default(),
            &vec![0.5; MAX_MUSCLES + 1],
            &vec![0.0; MAX_MUSCLES + 1],
        )
        .map(|_| ()),
        "exceeds MAX_MUSCLES",
    );
    assert_e_anim(
        build_contact_shading_channels(&soft_outs, &[m_eval], &[1.2], 0.015).map(|_| ()),
        "crease > 1.0",
    );
    assert_e_anim(
        build_contact_shading_channels(&soft_outs, &[m_eval], &[0.5], -0.01).map(|_| ()),
        "negative max_ao_radius_m",
    );
}

#[test]
fn adversarial_pass1_edge_branches_and_validation_regressions() {
    let assert_e_anim = |res: Result<(), scrim_core::Error>, label: &str| {
        let err = res.expect_err(label);
        assert_eq!(err.code, "E-ANIM", "{label}: got {err:?}");
    };
    let mat = SoftPadMaterial::fingertip_default();

    // 1. P1 #2: Non-unit / zero sdf_normal rejected on enabled contacts.
    for bad_n in [Vec3::ZERO, Vec3::new(0.0, 2.0, 0.0)] {
        let mut c = make_contact(0.001, f32::INFINITY, true);
        c.sdf_normal = bad_n;
        assert_e_anim(
            evaluate_soft_pad(
                &mat,
                &SoftPadEvalInput {
                    contact: c,
                    friction_mu: 0.7,
                    delta_dot: 0.0,
                    spin_torque_nm: 0.0,
                    tangent_force_override: None,
                    dorsal_normal_world: None,
                },
            )
            .map(|_| ()),
            "non-unit sdf_normal",
        );
    }

    // 2. Disabled contact with penetration > 0 zeroes forces & bulge while retaining palmar_mask.
    let disabled_out = evaluate_soft_pad(
        &mat,
        &SoftPadEvalInput {
            contact: make_contact(0.002, f32::INFINITY, false),
            friction_mu: 0.7,
            delta_dot: 0.5,
            spin_torque_nm: 0.01,
            tangent_force_override: Some(Vec3::new(1.0, 0.0, 0.0)),
            dorsal_normal_world: Some(Vec3::Y),
        },
    )
    .expect("disabled pad with penetration");
    assert_eq!(disabled_out.normal_force, 0.0);
    assert_eq!(disabled_out.peak_radial_bulge, 0.0);
    assert_eq!(disabled_out.indentation, 0.0);
    assert_eq!(disabled_out.palmar_mask, 1.0);

    // 3. tangent_force_override: None scales contact.tangent_force proportionally by f_n / c.normal_force.
    let mut c_prop = make_contact(0.001, f32::INFINITY, true);
    c_prop.normal_force = 2.0;
    c_prop.tangent_force = Vec3::new(0.4, 0.0, 0.0);
    let out_prop = evaluate_soft_pad(
        &mat,
        &SoftPadEvalInput {
            contact: c_prop,
            friction_mu: 0.8,
            delta_dot: 0.0,
            spin_torque_nm: 0.0,
            tangent_force_override: None,
            dorsal_normal_world: None,
        },
    )
    .expect("proportional tangent scaling");
    assert!(!out_prop.is_slipping);
    let expected_tx = out_prop.normal_force * (0.4 / 2.0);
    assert!((out_prop.tangent_force.x - expected_tx).abs() <= 1e-5);

    // 4. Pure spin slip (raw_ft == 0, raw_tau > tau_max) clamps spin_torque_nm to ±tau_max.
    let out_spin = evaluate_soft_pad(
        &mat,
        &SoftPadEvalInput {
            contact: make_contact(0.0015, f32::INFINITY, true),
            friction_mu: 0.7,
            delta_dot: 0.0,
            spin_torque_nm: 0.25,
            tangent_force_override: Some(Vec3::ZERO),
            dorsal_normal_world: None,
        },
    )
    .expect("pure spin slip");
    assert!(out_spin.is_slipping && out_spin.limit_surface_ratio > 1.0);
    assert_eq!(out_spin.tangent_force, Vec3::ZERO);
    assert!(
        (out_spin.spin_torque_nm - out_spin.max_spin_torque_nm).abs() <= 1e-6,
        "pure spin slip must clamp to tau_max: {} vs {}",
        out_spin.spin_torque_nm,
        out_spin.max_spin_torque_nm
    );

    // 5. Separating clip-step (delta_dot < 0) lowers or zeroes normal force (non-adhesive).
    let sep_inp = SoftPadEvalInput {
        contact: make_contact(0.001, f32::INFINITY, true),
        friction_mu: 0.7,
        delta_dot: 0.0,
        spin_torque_nm: 0.0,
        tangent_force_override: None,
        dorsal_normal_world: None,
    };
    let out_static = evaluate_soft_pad(&mat, &sep_inp).unwrap();
    let out_sep_mild =
        evaluate_soft_pad_clip_step(&mat, &sep_inp, 0.0015, 1.0 / 60.0).expect("mild sep");
    let out_sep_fast =
        evaluate_soft_pad_clip_step(&mat, &sep_inp, 0.05, 1.0 / 60.0).expect("fast sep");
    assert!(out_sep_mild.normal_force < out_static.normal_force);
    assert_eq!(out_sep_fast.normal_force, 0.0);

    // 6. f32 overflow guard rejects extreme modulus + deep penetration cleanly with E-ANIM.
    let stiff_mat = SoftPadMaterial::new(SoftPadMaterialSpec {
        e1_pa: 1.0e14,
        e2_pa: 1.0e14,
        pad_radius: 1.0e4,
        pad_thickness: 1.0,
        restitution: 0.0,
        ref_impact_speed: 1.0e-5,
        dorsal_backing_stiffness: 1.0e4,
        ..SoftPadMaterialSpec::default()
    })
    .expect("extreme stiff mat");
    let mut c_huge = make_contact(1.0e6, 1.0e6, true);
    c_huge.min_curvature_radius = f32::INFINITY;
    assert_e_anim(
        evaluate_soft_pad(
            &stiff_mat,
            &SoftPadEvalInput {
                contact: c_huge,
                friction_mu: 1.0,
                delta_dot: 1.0e4,
                spin_torque_nm: 0.0,
                tangent_force_override: None,
                dorsal_normal_world: None,
            },
        )
        .map(|_| ()),
        "derived f32 overflow guard",
    );

    // 7. P1 #1: 45 deg pennated active slack muscle reports `is_slack && is_clamped_min`.
    let mut pen45 = make_biceps_spec();
    pen45.rest_pennation_rad = 45.0_f32.to_radians();
    let ev_pen45_slack = solve_hill_mtu_equilibrium(&pen45, 0.10, 1.0, 0.0).expect("45deg slack");
    assert!(ev_pen45_slack.is_slack);
    assert!(ev_pen45_slack.is_clamped_min);
    assert_eq!(ev_pen45_slack.tendon_force_n, 0.0);
    assert!(ev_pen45_slack.residual.is_finite() && ev_pen45_slack.residual > 0.0);

    // Unpennated active slack muscle is slack and NOT clamped (exact zero residual).
    let mut pen0 = make_biceps_spec();
    pen0.rest_pennation_rad = 0.0;
    let ev_pen0_slack = solve_hill_mtu_equilibrium(&pen0, 0.10, 1.0, 0.0).expect("0deg slack");
    assert!(ev_pen0_slack.is_slack && !ev_pen0_slack.is_clamped_min);
    assert_eq!(ev_pen0_slack.residual, 0.0);

    // 8. Active non-slack `is_clamped_min == true` branch (`g_lo >= 0.0`) with high pennation + eccentric load.
    let mut pen_clamp = make_biceps_spec();
    pen_clamp.rest_pennation_rad = 75.0_f32.to_radians();
    pen_clamp.tendon_linear_stiffness = 1.0; // soft tendon so f_m(l_lo)*cos(a) > f_t(l_lo)
    let ev_clamped =
        solve_hill_mtu_equilibrium(&pen_clamp, 0.175, 1.0, 0.8).expect("active clamped min");
    assert!(!ev_clamped.is_slack && ev_clamped.is_clamped_min);
    assert!(ev_clamped.tendon_force_n > 0.0 && ev_clamped.residual.is_finite());

    // 9. P2 #1: Exact 80 deg rest pennation is preserved (not silently clipped to 79.92 deg).
    let mut pen80 = make_biceps_spec();
    pen80.rest_pennation_rad = HILL_MAX_REST_PENNATION_RAD;
    let ev_80 = solve_hill_mtu_equilibrium(&pen80, 0.25, 0.8, 0.0).expect("80deg pennation");
    assert!(ev_80.pennation_rad.is_finite() && ev_80.residual <= 1e-9);

    // 10. Negative fiber force clamp (`raw_fm < 0.0` at activation = 0, v_norm = -1.0 -> zero tension).
    let ev_neg_fm = solve_hill_mtu_equilibrium(&make_biceps_spec(), 0.25, 0.0, -1.0)
        .expect("compression-free clamp");
    assert!(ev_neg_fm.is_slack);
    assert_eq!(ev_neg_fm.tendon_force_n, 0.0);

    // 11. `eval_hill_mtu_length` negative paths (< 2 via points, OOB bone_idx, > MAX_ANIM_COORD).
    let pose = ModelPose {
        bones: vec![scrim_anim::Trs::IDENTITY],
    };
    assert_e_anim(
        eval_hill_mtu_length(
            &pose,
            &[HillMusclePathPoint {
                bone_idx: 0,
                local_point: Vec3::ZERO,
            }],
        )
        .map(|_| ()),
        "mtu path < 2",
    );
    assert_e_anim(
        eval_hill_mtu_length(
            &pose,
            &[
                HillMusclePathPoint {
                    bone_idx: 0,
                    local_point: Vec3::ZERO,
                },
                HillMusclePathPoint {
                    bone_idx: 2,
                    local_point: Vec3::Y,
                },
            ],
        )
        .map(|_| ()),
        "mtu OOB bone_idx",
    );
    assert_e_anim(
        eval_hill_mtu_length(
            &pose,
            &[
                HillMusclePathPoint {
                    bone_idx: 0,
                    local_point: Vec3::new(-900_000.0, 0.0, 0.0),
                },
                HillMusclePathPoint {
                    bone_idx: 0,
                    local_point: Vec3::new(900_000.0, 0.0, 0.0),
                },
            ],
        )
        .map(|_| ()),
        "mtu total length > MAX_ANIM_COORD",
    );

    // 12. `build_contact_shading_channels` negative paths (> MAX_SOFT_PADS, len mismatch, non-finite muscle).
    assert_e_anim(
        build_contact_shading_channels(
            &vec![out_static; MAX_SOFT_PADS + 1],
            &[],
            &vec![0.0; MAX_SOFT_PADS + 1],
            0.02,
        )
        .map(|_| ()),
        "shading > MAX_SOFT_PADS",
    );
    assert_e_anim(
        build_contact_shading_channels(&[out_static], &[], &[0.0, 0.5], 0.02).map(|_| ()),
        "shading crease_norm length mismatch",
    );
    let mut bad_m_eval = ev_pen0_slack;
    bad_m_eval.tendon_force_norm = f32::NAN;
    assert_e_anim(
        build_contact_shading_channels(&[out_static], &[bad_m_eval], &[0.0], 0.02).map(|_| ()),
        "shading non-finite muscle field",
    );
}
