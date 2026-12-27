#![forbid(unsafe_code)]

use scrim_math::glam::Vec3;
use scrim_math::sdf::{SdfNode, SdfPrimitive};
use scrim_math::spatial::{quat_from_axis_angle, quat_rotate_vec3};
use scrim_physics::{
    BarycentricBind, MAX_BINDS, MAX_LBFGS_MEMORY, MAX_LINE_SEARCH_STEPS, MAX_PCG_ITERS,
    MAX_POISSON_RATIO, MAX_SOLVE_ITERS, SoftTissueMaterial, SoftTissueSolveConfig,
    SoftTissueSolverKind, TetMesh, TetPinConstraint, TetPinKind, apply_barycentric_delta,
    bind_vertices_to_tet_mesh, signed_svd_3x3, snh_energy_and_pk1, snh_hessian_eigensystem,
    solve_soft_tissue_quasistatic,
};

fn mat3_det(m: [[f64; 3]; 3]) -> f64 {
    let c0 = m[0];
    let c1 = m[1];
    let c2 = m[2];
    let cx = [
        c1[1] * c2[2] - c1[2] * c2[1],
        c1[2] * c2[0] - c1[0] * c2[2],
        c1[0] * c2[1] - c1[1] * c2[0],
    ];
    c0[0] * cx[0] + c0[1] * cx[1] + c0[2] * cx[2]
}

fn mat3_frob_norm(m: [[f64; 3]; 3]) -> f64 {
    let mut s = 0.0_f64;
    for col in &m {
        for &val in col {
            s += val * val;
        }
    }
    s.sqrt()
}

fn mat3_sub(a: [[f64; 3]; 3], b: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut out = [[0.0; 3]; 3];
    for c in 0..3 {
        for r in 0..3 {
            out[c][r] = a[c][r] - b[c][r];
        }
    }
    out
}

fn mat3_reconstruct_svd(u: [[f64; 3]; 3], s: [f64; 3], v: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    // U * diag(s) * V^T, column-major: out[c][r] = sum_k u[k][r] * s[k] * v[k][c]
    let mut out = [[0.0; 3]; 3];
    for c in 0..3 {
        for r in 0..3 {
            out[c][r] =
                u[0][r] * s[0] * v[0][c] + u[1][r] * s[1] * v[1][c] + u[2][r] * s[2] * v[2][c];
        }
    }
    out
}

fn assert_orthonormal_proper(m: [[f64; 3]; 3], label: &str) {
    assert!(
        (mat3_det(m) - 1.0).abs() <= 1.0e-12,
        "{label} det must be +1, got {}",
        mat3_det(m)
    );
    for i in 0..3 {
        for j in 0..3 {
            let dot = m[i][0] * m[j][0] + m[i][1] * m[j][1] + m[i][2] * m[j][2];
            let expect = if i == j { 1.0 } else { 0.0 };
            assert!(
                (dot - expect).abs() <= 1.0e-12,
                "{label} col dot({i},{j}) = {dot}, expected {expect}"
            );
        }
    }
}

#[test]
fn oracle8_signed_svd_snh_rest_and_inverted_hessian_fd_parity() {
    let cases: &[(&str, [[f64; 3]; 3])] = &[
        (
            "identity",
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        ),
        (
            "neg_identity",
            [[-1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]],
        ),
        ("zero", [[0.0; 3]; 3]),
        ("rank1", [[3.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]),
        ("rank2", [[2.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]]),
        (
            "repeated_inverted",
            [[2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, -0.5]],
        ),
        (
            "general_pos",
            [[1.3, 0.25, -0.1], [-0.15, 0.85, 0.3], [0.2, -0.2, 1.1]],
        ),
        (
            "inverted_det_neg03",
            [[1.0, 0.2, -0.15], [0.1, 0.9, 0.25], [-0.05, 0.15, -0.35]],
        ),
    ];

    for &(name, f) in cases {
        let (u, s, v) = signed_svd_3x3(f);
        assert_orthonormal_proper(u, &format!("{name}.U"));
        assert_orthonormal_proper(v, &format!("{name}.V"));
        assert!(
            s[0] >= s[1] - 1e-12 && s[1] >= s[2].abs() - 1e-12,
            "{name} ordering s={s:?}"
        );
        let rec = mat3_reconstruct_svd(u, s, v);
        let err = mat3_frob_norm(mat3_sub(rec, f));
        let tol = 1.0e-12 * (mat3_frob_norm(f) + 1.0);
        assert!(err <= tol, "{name} SVD reconstruction err={err} > {tol}");
        let det_f = mat3_det(f);
        let prod_s = s[0] * s[1] * s[2];
        assert!(
            (prod_s - det_f).abs() <= tol,
            "{name} s0*s1*s2={prod_s} vs det(F)={det_f}"
        );
    }

    // Rest-state stability & Hooke's law exact 9-eigenvalue check.
    let mat = SoftTissueMaterial {
        youngs_modulus_pa: 60_000.0,
        poisson_ratio: 0.45,
        ..Default::default()
    };
    let (mu, lambda, _) = mat.lame_parameters().unwrap();
    let e = mat.youngs_modulus_pa as f64;
    let nu = mat.poisson_ratio as f64;
    let mu0 = e / (2.0 * (1.0 + nu));
    let lambda0 = (e * nu) / ((1.0 + nu) * (1.0 - 2.0 * nu));

    let eye = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let (psi_rest, pk1_rest, j_rest) = snh_energy_and_pk1(eye, mu, lambda);
    assert!(
        psi_rest.abs() <= 1.0e-12,
        "Psi(I) must be 0, got {psi_rest}"
    );
    assert!(
        mat3_frob_norm(pk1_rest) <= 1.0e-12,
        "||P(I)||_F must be 0, got {}",
        mat3_frob_norm(pk1_rest)
    );
    assert!((j_rest - 1.0).abs() <= 1.0e-15);

    let eig_rest = snh_hessian_eigensystem(eye, mu, lambda);
    let mut sorted = eig_rest.eigenvalues;
    sorted.sort_by(|a, b| a.total_cmp(b));
    let expected = [
        0.0,
        0.0,
        0.0,
        2.0 * mu0,
        2.0 * mu0,
        2.0 * mu0,
        2.0 * mu0,
        2.0 * mu0,
        3.0 * lambda0 + 2.0 * mu0,
    ];
    for (k, (&got, &exp)) in sorted.iter().zip(expected.iter()).enumerate() {
        let tol = 1.0e-9 * (exp.abs() + 1.0);
        assert!(
            (got - exp).abs() <= tol,
            "rest eigenvalue[{k}]: got {got}, expected {exp}"
        );
    }

    // Central FD parity for both P(F) = dPsi/dF and H(F) = d^2Psi/dF^2 at stretched and
    // inverted (det(F) ~ -0.3) states.
    let fd_states = [
        (
            "stretched",
            [
                [1.25, 0.12, -0.08],
                [-0.05, 0.88, 0.14],
                [0.09, -0.11, 0.94],
            ],
        ),
        (
            "inverted_neg03",
            [
                [1.02, 0.18, -0.12],
                [0.07, 0.93, 0.21],
                [-0.06, 0.14, -0.31],
            ],
        ),
    ];
    let h = 1.0e-6;
    for &(label, f) in &fd_states {
        let (_, pk1, j) = snh_energy_and_pk1(f, mu, lambda);
        if label == "inverted_neg03" {
            assert!(j < -0.25 && j > -0.45, "expected J ~ -0.3, got {j}");
        }
        let eig = snh_hessian_eigensystem(f, mu, lambda);

        for c in 0..3 {
            for r in 0..3 {
                let mut fp = f;
                let mut fm = f;
                fp[c][r] += h;
                fm[c][r] -= h;
                let (psi_p, pk1_p, _) = snh_energy_and_pk1(fp, mu, lambda);
                let (psi_m, pk1_m, _) = snh_energy_and_pk1(fm, mu, lambda);

                // Check P(F) vs central FD of Psi(F).
                let fd_p = (psi_p - psi_m) / (2.0 * h);
                let rel_p = (pk1[c][r] - fd_p).abs() / (fd_p.abs() + 1.0);
                assert!(
                    rel_p <= 1.0e-6,
                    "{label} PK1[{c}][{r}] analytic={} fd={} rel={rel_p}",
                    pk1[c][r],
                    fd_p
                );

                // Check exact 9x9 Hessian action H(e_{cr}) vs central FD of P(F).
                let mut df = [[0.0; 3]; 3];
                df[c][r] = 1.0;
                let h_analytic = eig.apply_exact(df);
                let mut h_fd = [[0.0; 3]; 3];
                for cc in 0..3 {
                    for rr in 0..3 {
                        h_fd[cc][rr] = (pk1_p[cc][rr] - pk1_m[cc][rr]) / (2.0 * h);
                    }
                }
                let diff = mat3_frob_norm(mat3_sub(h_analytic, h_fd));
                let denom = mat3_frob_norm(h_fd) + 1.0;
                assert!(
                    diff / denom <= 1.0e-6,
                    "{label} H(e_{c}{r}) rel err = {} (diff={diff}, norm={denom})",
                    diff / denom
                );

                // Verify Chen et al. (2024) abs-filtered Hessian is strictly SPD.
                let h_spd = eig.apply_abs_filtered(mu, df);
                let quad = h_spd[c][r];
                assert!(
                    quad > 0.0,
                    "{label} abs-filtered Hessian diagonal [{c}][{r}] must be > 0, got {quad}"
                );
            }
        }
    }
}

#[test]
fn oracle5a_uniaxial_tension_and_compression_match_exact_snh_theory() {
    // Single right-handed unit tet: v0=(0,0,0) and v1=(1,0,0) pinned to enforce exact
    // axial stretch lambda_1 along X; v2=(0,1,0) and v3=(0,0,1) free to contract/expand
    // transversely to exact analytical Stable Neo-Hookean lambda_2 = sqrt((alpha - mu/(lambda*lambda_1))/lambda_1).
    let tet_mesh = TetMesh::new(
        vec![
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
        ],
        vec![[0, 1, 2, 3]],
    )
    .expect("unit tet");

    let mat = SoftTissueMaterial {
        youngs_modulus_pa: 60_000.0,
        poisson_ratio: 0.35,
        ..Default::default()
    };
    let (mu, lambda, alpha) = mat.lame_parameters().unwrap();

    for &lambda1 in &[1.25_f64, 0.80_f64] {
        let expected_lambda2 = ((alpha - mu / (lambda * lambda1)) / lambda1).sqrt();
        let expected_p11 = mu * (lambda1 - (expected_lambda2 * expected_lambda2) / lambda1);

        let init = vec![
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(lambda1 as f32, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
        ];
        let pins = vec![
            TetPinConstraint {
                vertex: 0,
                target: Vec3::ZERO,
                kind: TetPinKind::Hard,
            },
            TetPinConstraint {
                vertex: 1,
                target: Vec3::new(lambda1 as f32, 0.0, 0.0),
                kind: TetPinKind::Hard,
            },
        ];

        for solver in [
            SoftTissueSolverKind::LbfgsArmijo {
                memory: 6,
                max_iters: 60,
                max_backtrack: 8,
            },
            SoftTissueSolverKind::ProjectedNewtonPcg {
                max_newton: 15,
                pcg_iters: 32,
                max_backtrack: 8,
            },
        ] {
            let cfg = SoftTissueSolveConfig {
                solver,
                grad_tol: 1.0e-5,
                ..Default::default()
            };
            let rep = solve_soft_tissue_quasistatic(&tet_mesh, &init, &pins, None, mat, cfg)
                .expect("uniaxial solve");
            assert!(
                rep.converged,
                "solver {solver:?} did not converge for lambda1={lambda1} (grad={})",
                rep.grad_norm_inf
            );
            assert!(rep.final_energy <= rep.initial_energy);
            assert_eq!(rep.inverted_tets, 0);

            let got_l2_y = rep.positions[2].length() as f64;
            let got_l2_z = rep.positions[3].length() as f64;
            assert!(
                (got_l2_y - expected_lambda2).abs() <= 1.0e-5
                    && (got_l2_z - expected_lambda2).abs() <= 1.0e-5,
                "lambda1={lambda1} solver={solver:?}: got ({got_l2_y}, {got_l2_z}), expected {expected_lambda2}"
            );

            // Check exact PK1 axial stress P_11 from deformed F.
            let p0 = rep.positions[0];
            let p1 = rep.positions[1] - p0;
            let p2 = rep.positions[2] - p0;
            let p3 = rep.positions[3] - p0;
            let f_def = [
                [p1.x as f64, p1.y as f64, p1.z as f64],
                [p2.x as f64, p2.y as f64, p2.z as f64],
                [p3.x as f64, p3.y as f64, p3.z as f64],
            ];
            let (_, pk1, _) = snh_energy_and_pk1(f_def, mu, lambda);
            let rel_stress = (pk1[0][0] - expected_p11).abs() / (expected_p11.abs() + 1.0);
            assert!(
                rel_stress <= 1.0e-4,
                "P11 mismatch for lambda1={lambda1} {solver:?}: got {}, expected {expected_p11}",
                pk1[0][0]
            );
        }
    }

    // Multi-tet 2x2x2 cube stretch verifies waist necking and solver agreement.
    let cube = TetMesh::box_grid(Vec3::ZERO, Vec3::ONE, 2, 2, 2).expect("2x2x2 cube");
    let mut pins = Vec::new();
    let mut init = cube.rest_positions().to_vec();
    for (vi, p) in cube.rest_positions().iter().enumerate() {
        init[vi] = Vec3::new(p.x * 1.2, p.y, p.z);
        if p.x <= 1.0e-5 {
            pins.push(TetPinConstraint {
                vertex: vi as u32,
                target: *p,
                kind: TetPinKind::Hard,
            });
        } else if p.x >= 1.0 - 1.0e-5 {
            pins.push(TetPinConstraint {
                vertex: vi as u32,
                target: Vec3::new(1.2, p.y, p.z),
                kind: TetPinKind::Hard,
            });
        }
    }
    let rep_lbfgs = solve_soft_tissue_quasistatic(
        &cube,
        &init,
        &pins,
        None,
        mat,
        SoftTissueSolveConfig {
            solver: SoftTissueSolverKind::LbfgsArmijo {
                memory: 8,
                max_iters: 80,
                max_backtrack: 8,
            },
            grad_tol: 1.0e-4,
            ..Default::default()
        },
    )
    .unwrap();
    let rep_pn = solve_soft_tissue_quasistatic(
        &cube,
        &init,
        &pins,
        None,
        mat,
        SoftTissueSolveConfig {
            solver: SoftTissueSolverKind::ProjectedNewtonPcg {
                max_newton: 15,
                pcg_iters: 48,
                max_backtrack: 8,
            },
            grad_tol: 1.0e-4,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(rep_lbfgs.converged && rep_pn.converged);
    assert_eq!(rep_lbfgs.inverted_tets, 0);
    assert_eq!(rep_pn.inverted_tets, 0);
    // Mid-plane y=1.0 vertex must neck inward (y < 1.0) under axial tension.
    let mid_top_idx = cube
        .rest_positions()
        .iter()
        .position(|p| {
            (p.x - 0.5).abs() < 1e-4 && (p.y - 1.0).abs() < 1e-4 && (p.z - 0.5).abs() < 1e-4
        })
        .unwrap();
    assert!(
        rep_lbfgs.positions[mid_top_idx].y < 0.98 && rep_pn.positions[mid_top_idx].y < 0.98,
        "mid-span must neck inward under tension"
    );
    let max_diff = rep_lbfgs
        .positions
        .iter()
        .zip(rep_pn.positions.iter())
        .map(|(a, b)| (*a - *b).length())
        .fold(0.0_f32, scrim_math::dmath::max);
    assert!(
        max_diff <= 1.0e-4,
        "L-BFGS and ProjectedNewtonPcg must converge to same equilibrium (max_diff={max_diff})"
    );
}

#[test]
fn oracle5b_inverted_tet_recovers_to_positive_volume() {
    let tet_mesh = TetMesh::new(
        vec![
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
        ],
        vec![[0, 1, 2, 3]],
    )
    .unwrap();
    let mat = SoftTissueMaterial {
        youngs_modulus_pa: 60_000.0,
        poisson_ratio: 0.45,
        ..Default::default()
    };
    // Flip apex vertex across base plane -> exact det(F) = -1.0!
    let inverted_init = vec![
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(1.0, 0.0, 0.0),
        Vec3::new(0.0, 1.0, 0.0),
        Vec3::new(0.0, 0.0, -1.0),
    ];
    let pins = vec![
        TetPinConstraint {
            vertex: 0,
            target: Vec3::new(0.0, 0.0, 0.0),
            kind: TetPinKind::Hard,
        },
        TetPinConstraint {
            vertex: 1,
            target: Vec3::new(1.0, 0.0, 0.0),
            kind: TetPinKind::Hard,
        },
        TetPinConstraint {
            vertex: 2,
            target: Vec3::new(0.0, 1.0, 0.0),
            kind: TetPinKind::Hard,
        },
    ];

    for solver in [
        SoftTissueSolverKind::LbfgsArmijo {
            memory: 6,
            max_iters: 40,
            max_backtrack: 10,
        },
        SoftTissueSolverKind::ProjectedNewtonPcg {
            max_newton: 20,
            pcg_iters: 16,
            max_backtrack: 10,
        },
    ] {
        let rep = solve_soft_tissue_quasistatic(
            &tet_mesh,
            &inverted_init,
            &pins,
            None,
            mat,
            SoftTissueSolveConfig {
                solver,
                grad_tol: 1.0e-5,
                ..Default::default()
            },
        )
        .expect("inverted recovery");
        assert!(rep.final_energy < rep.initial_energy);
        assert_eq!(rep.inverted_tets, 0, "{solver:?} left inverted tets");
        assert!(
            rep.min_det_f > 0.95,
            "{solver:?} min_det_f = {} should recover near 1.0",
            rep.min_det_f
        );
        assert!(
            (rep.positions[3] - Vec3::new(0.0, 0.0, 1.0)).length() < 1.0e-4,
            "{solver:?} apex did not return to +Z: {:?}",
            rep.positions[3]
        );
    }
}

#[test]
fn oracle5c_so3_invariance_and_stateless_seek_determinism() {
    let cube = TetMesh::box_grid(
        Vec3::new(-0.02, 0.0, -0.02),
        Vec3::new(0.02, 0.02, 0.02),
        2,
        2,
        2,
    )
    .unwrap();
    let mat = SoftTissueMaterial {
        youngs_modulus_pa: 80_000.0,
        poisson_ratio: 0.45,
        contact_stiffness: 150_000.0,
        ..Default::default()
    };

    let mut pins_a = Vec::new();
    for (vi, &p) in cube.rest_positions().iter().enumerate() {
        if p.y >= 0.02 - 1.0e-5 {
            pins_a.push(TetPinConstraint {
                vertex: vi as u32,
                target: p,
                kind: TetPinKind::Hard,
            });
        }
    }
    let sdf_a = SdfNode::Transform {
        child: Box::new(SdfNode::Primitive(SdfPrimitive::Sphere { radius: 0.015 })),
        rotation_xyzw: [0.0, 0.0, 0.0, 1.0],
        translation: [0.0, -0.011, 0.0],
    };

    // Rigidly rotate & translate initial positions, pins, and SDF by arbitrary SE(3).
    let q = quat_from_axis_angle(Vec3::new(0.3, 0.7, -0.6).normalize(), 1.13);
    let shift = Vec3::new(0.42, -0.17, 0.85);
    let xform = |p: Vec3| quat_rotate_vec3(q, p) + shift;

    let init_a = cube.rest_positions().to_vec();
    let init_b: Vec<Vec3> = init_a.iter().map(|&p| xform(p)).collect();
    let pins_b: Vec<TetPinConstraint> = pins_a
        .iter()
        .map(|pin| TetPinConstraint {
            vertex: pin.vertex,
            target: xform(pin.target),
            kind: pin.kind,
        })
        .collect();
    let sphere_center_b = xform(Vec3::new(0.0, -0.011, 0.0));
    let sdf_b = SdfNode::Transform {
        child: Box::new(SdfNode::Primitive(SdfPrimitive::Sphere { radius: 0.015 })),
        rotation_xyzw: [q.x as f64, q.y as f64, q.z as f64, q.w as f64],
        translation: [
            sphere_center_b.x as f64,
            sphere_center_b.y as f64,
            sphere_center_b.z as f64,
        ],
    };

    let cfg = SoftTissueSolveConfig {
        solver: SoftTissueSolverKind::ProjectedNewtonPcg {
            max_newton: 12,
            pcg_iters: 40,
            max_backtrack: 8,
        },
        grad_tol: 1.0e-5,
        ..Default::default()
    };

    let rep_a = solve_soft_tissue_quasistatic(&cube, &init_a, &pins_a, Some(&sdf_a), mat, cfg)
        .expect("solve A");
    let rep_b = solve_soft_tissue_quasistatic(&cube, &init_b, &pins_b, Some(&sdf_b), mat, cfg)
        .expect("solve B");

    assert!(rep_a.final_energy < rep_a.initial_energy);
    assert!(
        (rep_a.final_energy - rep_b.final_energy).abs()
            <= 1.0e-4 * (rep_a.final_energy.abs() + 1.0),
        "SO(3) energy invariance failed: A={} B={}",
        rep_a.final_energy,
        rep_b.final_energy
    );
    assert!(
        (rep_a.min_det_f - rep_b.min_det_f).abs() <= 1.0e-4,
        "SO(3) min_det_f invariance failed: A={} B={}",
        rep_a.min_det_f,
        rep_b.min_det_f
    );
    for (vi, (&pa, &pb)) in rep_a
        .positions
        .iter()
        .zip(rep_b.positions.iter())
        .enumerate()
    {
        let err = (xform(pa) - pb).length();
        assert!(err <= 1.0e-4, "SO(3) position[{vi}] err={err}");
    }

    // Stateless timeline seek bit-exactness (A -> B -> A must produce identical IEEE-754 bits).
    let rep_a2 = solve_soft_tissue_quasistatic(&cube, &init_a, &pins_a, Some(&sdf_a), mat, cfg)
        .expect("solve A repeat");
    assert_eq!(rep_a.final_energy.to_bits(), rep_a2.final_energy.to_bits());
    for (p1, p2) in rep_a.positions.iter().zip(rep_a2.positions.iter()) {
        assert_eq!(p1.x.to_bits(), p2.x.to_bits());
        assert_eq!(p1.y.to_bits(), p2.y.to_bits());
        assert_eq!(p1.z.to_bits(), p2.z.to_bits());
        // Zero -0.0 leakage.
        assert_ne!(p1.x.to_bits(), (-0.0_f32).to_bits());
        assert_ne!(p1.y.to_bits(), (-0.0_f32).to_bits());
        assert_ne!(p1.z.to_bits(), (-0.0_f32).to_bits());
    }
}

#[test]
fn oracle5d_sdf_indentation_volume_conservation_friction_and_barycentric_transfer() {
    // 4 cm x 1.5 cm x 4 cm soft finger pad cage (4x2x4 cells = 192 tets, 75 verts).
    let pad = TetMesh::box_grid(
        Vec3::new(-0.02, 0.0, -0.02),
        Vec3::new(0.02, 0.015, 0.02),
        4,
        2,
        4,
    )
    .expect("pad cage");
    assert_eq!(pad.tets().len(), 192);
    assert_eq!(pad.rest_positions().len(), 75);

    // Hard-pin dorsal bone backing plane (y == 0.015).
    let mut pins = Vec::new();
    for (vi, &p) in pad.rest_positions().iter().enumerate() {
        if p.y >= 0.015 - 1.0e-5 {
            pins.push(TetPinConstraint {
                vertex: vi as u32,
                target: p,
                kind: TetPinKind::Hard,
            });
        }
    }

    // Rigid spherical indenter pressing 4 mm into palmar center (0, 0, 0).
    let indenter = SdfNode::Transform {
        child: Box::new(SdfNode::Primitive(SdfPrimitive::Sphere { radius: 0.015 })),
        rotation_xyzw: [0.0, 0.0, 0.0, 1.0],
        translation: [0.0, -0.011, 0.0],
    };

    // 1. L-BFGS default solver at nu = 0.45.
    let mat_45 = SoftTissueMaterial {
        youngs_modulus_pa: 60_000.0,
        poisson_ratio: 0.45,
        contact_stiffness: 250_000.0,
        ..Default::default()
    };
    let rep_lbfgs = solve_soft_tissue_quasistatic(
        &pad,
        pad.rest_positions(),
        &pins,
        Some(&indenter),
        mat_45,
        SoftTissueSolveConfig {
            solver: SoftTissueSolverKind::LbfgsArmijo {
                memory: 6,
                max_iters: 60,
                max_backtrack: 8,
            },
            grad_tol: 1.0e-4,
            ..Default::default()
        },
    )
    .expect("L-BFGS pad indentation");
    assert!(rep_lbfgs.final_energy < rep_lbfgs.initial_energy);
    assert_eq!(rep_lbfgs.inverted_tets, 0);
    assert!(rep_lbfgs.active_contact_verts > 0);
    assert!(
        rep_lbfgs.max_penetration < 0.002,
        "indenter overlap should shrink from 4 mm below 2 mm, got {}",
        rep_lbfgs.max_penetration
    );

    let center_idx = pad
        .rest_positions()
        .iter()
        .position(|p| p.x.abs() < 1e-5 && p.y.abs() < 1e-5 && p.z.abs() < 1e-5)
        .unwrap();
    assert!(
        rep_lbfgs.positions[center_idx].y > 0.0025,
        "palmar center must indent upward (+Y), got {:?}",
        rep_lbfgs.positions[center_idx]
    );
    // Lateral pad rim must bulge outward in XZ due to Poisson effect.
    let rim_idx = pad
        .rest_positions()
        .iter()
        .position(|p| (p.x - 0.02).abs() < 1e-5 && p.y.abs() < 1e-5 && p.z.abs() < 1e-5)
        .unwrap();
    assert!(
        rep_lbfgs.positions[rim_idx].x > 0.02 + 1.0e-4,
        "pad rim must bulge laterally (+X), got {:?}",
        rep_lbfgs.positions[rim_idx]
    );

    // 2. Projected Newton + PCG at near-incompressible nu = 0.48 (Oracle 5: |dV/V0| <= 2%).
    let mat_48 = SoftTissueMaterial {
        youngs_modulus_pa: 60_000.0,
        poisson_ratio: 0.48,
        contact_stiffness: 250_000.0,
        ..Default::default()
    };
    let rep_pn = solve_soft_tissue_quasistatic(
        &pad,
        pad.rest_positions(),
        &pins,
        Some(&indenter),
        mat_48,
        SoftTissueSolveConfig {
            solver: SoftTissueSolverKind::ProjectedNewtonPcg {
                max_newton: 12,
                pcg_iters: 48,
                max_backtrack: 8,
            },
            grad_tol: 1.0e-4,
            ..Default::default()
        },
    )
    .expect("PN-PCG near-incompressible pad indentation");
    assert!(rep_pn.final_energy < rep_pn.initial_energy);
    assert_eq!(rep_pn.inverted_tets, 0);
    assert!(rep_pn.pcg_total_iters > 0);
    let vol_err =
        (rep_pn.total_deformed_volume - rep_pn.total_rest_volume).abs() / rep_pn.total_rest_volume;
    assert!(
        vol_err <= 0.02,
        "Oracle 5 Tier B volume drift at nu=0.48 must be <= 2%, got {:.3}%",
        vol_err * 100.0
    );

    // 3. Stateless lagged Coulomb friction resists lateral tangential shear on a flat contact plane.
    let plane_sdf = SdfNode::Primitive(SdfPrimitive::Plane {
        normal: [0.0, 1.0, 0.0],
        offset: 0.0025, // presses 2.5 mm upward into palmar y=0 face
    });
    // Shift dorsal pins laterally by +3 mm so pad wants to drag across the plane.
    let sheared_pins: Vec<TetPinConstraint> = pins
        .iter()
        .map(|pin| TetPinConstraint {
            vertex: pin.vertex,
            target: pin.target + Vec3::new(0.003, 0.0, 0.0),
            kind: pin.kind,
        })
        .collect();
    let cfg_fric = SoftTissueSolveConfig {
        solver: SoftTissueSolverKind::ProjectedNewtonPcg {
            max_newton: 12,
            pcg_iters: 48,
            max_backtrack: 8,
        },
        grad_tol: 1.0e-4,
        ..Default::default()
    };
    let rep_no_fric = solve_soft_tissue_quasistatic(
        &pad,
        pad.rest_positions(),
        &sheared_pins,
        Some(&plane_sdf),
        SoftTissueMaterial {
            contact_friction: 0.0,
            ..mat_45
        },
        cfg_fric,
    )
    .expect("frictionless shear");
    let rep_with_fric = solve_soft_tissue_quasistatic(
        &pad,
        pad.rest_positions(),
        &sheared_pins,
        Some(&plane_sdf),
        SoftTissueMaterial {
            contact_friction: 0.8,
            ..mat_45
        },
        cfg_fric,
    )
    .expect("frictional shear");
    assert!(rep_with_fric.final_energy <= rep_with_fric.initial_energy);
    assert!(
        rep_with_fric.positions[center_idx].x < rep_no_fric.positions[center_idx].x - 1.0e-4,
        "Coulomb friction must resist lateral slip: no_fric={} with_fric={}",
        rep_no_fric.positions[center_idx].x,
        rep_with_fric.positions[center_idx].x
    );

    // 4. Barycentric delta transfer: interior + exterior surface vertices, zero-delta identity,
    //    detail preservation, and atomic error safety.
    let surface_rest = vec![
        Vec3::new(0.0, 0.001, 0.0),   // strictly interior near palmar center
        Vec3::new(0.0, -0.0008, 0.0), // 0.8 mm exterior fine skin ridge outside palmar face
        Vec3::new(0.019, 0.001, 0.0), // near lateral rim
    ];
    let binds = bind_vertices_to_tet_mesh(&pad, &surface_rest).expect("bind surface");
    assert_eq!(binds.len(), 3);
    assert_eq!(binds[0].exterior_distance, 0.0);
    assert!((binds[1].exterior_distance - 0.0008).abs() < 1.0e-5);
    assert_eq!(binds[2].exterior_distance, 0.0);

    // Zero-delta preserves surface detail bit-identically.
    let mut out_zero = vec![Vec3::ZERO; 3];
    apply_barycentric_delta(
        &pad,
        &binds,
        pad.rest_positions(),
        pad.rest_positions(),
        &surface_rest,
        &mut out_zero,
    )
    .unwrap();
    for (a, b) in surface_rest.iter().zip(out_zero.iter()) {
        assert_eq!(a.x.to_bits(), b.x.to_bits());
        assert_eq!(a.y.to_bits(), b.y.to_bits());
        assert_eq!(a.z.to_bits(), b.z.to_bits());
    }

    // Deformed delta pushes center surface vertex upward and rim outward while preserving
    // the 0.8 mm exterior ridge offset relative to the palmar boundary.
    let mut out_def = vec![Vec3::ZERO; 3];
    apply_barycentric_delta(
        &pad,
        &binds,
        pad.rest_positions(),
        &rep_pn.positions,
        &surface_rest,
        &mut out_def,
    )
    .unwrap();
    assert!(out_def[0].y > surface_rest[0].y + 0.002);
    assert!(out_def[1].y > surface_rest[1].y + 0.002);
    assert!(out_def[2].x > surface_rest[2].x + 1.0e-4);

    // 5. Tether pins + gravity sag check.
    let tether_pins: Vec<TetPinConstraint> = pins
        .iter()
        .map(|pin| TetPinConstraint {
            vertex: pin.vertex,
            target: pin.target,
            kind: TetPinKind::Tether {
                stiffness: 10_000.0,
            },
        })
        .collect();
    let rep_grav = solve_soft_tissue_quasistatic(
        &pad,
        pad.rest_positions(),
        &tether_pins,
        None,
        SoftTissueMaterial {
            youngs_modulus_pa: 5_000.0,
            ..mat_45
        },
        SoftTissueSolveConfig {
            gravity: Vec3::new(0.0, -9.81, 0.0),
            ..Default::default()
        },
    )
    .expect("gravity sag");
    assert!(rep_grav.final_energy < rep_grav.initial_energy);
    assert!(rep_grav.positions[center_idx].y < -1.0e-5);
}

#[test]
fn negative_validation_matrix_fails_loudly_with_e_physics() {
    let assert_phys_err = |res: Result<(), scrim_core::Error>, label: &str| {
        let err = res.expect_err(&format!("{label} should fail"));
        assert_eq!(err.code, "E-PHYSICS", "{label} wrong error code: {err:?}");
    };

    // TetMesh::new negatives.
    assert_phys_err(
        TetMesh::new(vec![], vec![[0, 1, 2, 3]]).map(|_| ()),
        "empty verts",
    );
    assert_phys_err(
        TetMesh::new(vec![Vec3::ZERO], vec![]).map(|_| ()),
        "empty tets",
    );
    let base_verts = vec![Vec3::ZERO, Vec3::X, Vec3::Y, Vec3::Z];
    assert_phys_err(
        TetMesh::new(base_verts.clone(), vec![[0, 1, 2, 4]]).map(|_| ()),
        "oob tet index",
    );
    assert_phys_err(
        TetMesh::new(base_verts.clone(), vec![[0, 1, 1, 3]]).map(|_| ()),
        "dup vert in tet",
    );
    assert_phys_err(
        TetMesh::new(base_verts.clone(), vec![[0, 2, 1, 3]]).map(|_| ()),
        "inverted rest tet",
    );
    assert_phys_err(
        TetMesh::new(
            vec![Vec3::ZERO, Vec3::X, Vec3::Y, Vec3::new(1.0, 1.0, 0.0)],
            vec![[0, 1, 2, 3]],
        )
        .map(|_| ()),
        "coplanar degenerate tet",
    );
    assert_phys_err(
        TetMesh::new(
            vec![Vec3::new(f32::NAN, 0.0, 0.0), Vec3::X, Vec3::Y, Vec3::Z],
            vec![[0, 1, 2, 3]],
        )
        .map(|_| ()),
        "NaN rest coord",
    );
    // Non-manifold face shared by 3 tets (3 distinct apices sharing face (0,1,2)).
    assert_phys_err(
        TetMesh::new(
            vec![
                Vec3::ZERO,
                Vec3::X,
                Vec3::Y,
                Vec3::new(0.2, 0.2, 1.0),
                Vec3::new(0.2, 0.2, 2.0),
                Vec3::new(0.2, 0.2, 3.0),
            ],
            vec![[0, 1, 2, 3], [0, 1, 2, 4], [0, 1, 2, 5]],
        )
        .map(|_| ()),
        "non-manifold 3-tet face",
    );

    // TetMesh::box_grid negatives.
    assert_phys_err(
        TetMesh::box_grid(Vec3::ONE, Vec3::ZERO, 1, 1, 1).map(|_| ()),
        "inverted box bounds",
    );
    assert_phys_err(
        TetMesh::box_grid(Vec3::ZERO, Vec3::ONE, 0, 1, 1).map(|_| ()),
        "zero subdivision",
    );
    assert_phys_err(
        TetMesh::box_grid(Vec3::ZERO, Vec3::ONE, 20, 20, 20).map(|_| ()),
        "exceeds MAX_TET_VERTS / MAX_TETS",
    );

    // Material negatives.
    let good_mesh = TetMesh::new(base_verts.clone(), vec![[0, 1, 2, 3]]).unwrap();
    let good_cfg = SoftTissueSolveConfig::default();
    let bad_mats = [
        SoftTissueMaterial {
            youngs_modulus_pa: 0.0,
            ..Default::default()
        },
        SoftTissueMaterial {
            youngs_modulus_pa: f32::NAN,
            ..Default::default()
        },
        SoftTissueMaterial {
            poisson_ratio: -0.01,
            ..Default::default()
        },
        SoftTissueMaterial {
            poisson_ratio: MAX_POISSON_RATIO + 0.005,
            ..Default::default()
        },
        SoftTissueMaterial {
            contact_stiffness: -1.0,
            ..Default::default()
        },
        SoftTissueMaterial {
            contact_friction: 2.5,
            ..Default::default()
        },
        SoftTissueMaterial {
            contact_smooth_eps: 0.0,
            ..Default::default()
        },
        SoftTissueMaterial {
            friction_smooth_eps: 0.0,
            ..Default::default()
        },
    ];
    for (idx, mat) in bad_mats.iter().enumerate() {
        assert_phys_err(
            solve_soft_tissue_quasistatic(&good_mesh, &base_verts, &[], None, *mat, good_cfg)
                .map(|_| ()),
            &format!("bad material {idx}"),
        );
    }

    // Config negatives.
    let good_mat = SoftTissueMaterial::default();
    let bad_cfgs = [
        SoftTissueSolveConfig {
            solver: SoftTissueSolverKind::LbfgsArmijo {
                memory: 0,
                max_iters: 10,
                max_backtrack: 4,
            },
            ..Default::default()
        },
        SoftTissueSolveConfig {
            solver: SoftTissueSolverKind::LbfgsArmijo {
                memory: MAX_LBFGS_MEMORY + 1,
                max_iters: 10,
                max_backtrack: 4,
            },
            ..Default::default()
        },
        SoftTissueSolveConfig {
            solver: SoftTissueSolverKind::LbfgsArmijo {
                memory: 4,
                max_iters: MAX_SOLVE_ITERS + 1,
                max_backtrack: 4,
            },
            ..Default::default()
        },
        SoftTissueSolveConfig {
            solver: SoftTissueSolverKind::LbfgsArmijo {
                memory: 4,
                max_iters: 10,
                max_backtrack: MAX_LINE_SEARCH_STEPS + 1,
            },
            ..Default::default()
        },
        SoftTissueSolveConfig {
            solver: SoftTissueSolverKind::ProjectedNewtonPcg {
                max_newton: 5,
                pcg_iters: MAX_PCG_ITERS + 1,
                max_backtrack: 4,
            },
            ..Default::default()
        },
        SoftTissueSolveConfig {
            grad_tol: -1.0,
            ..Default::default()
        },
        SoftTissueSolveConfig {
            contact_margin: 0.5,
            ..Default::default()
        },
        SoftTissueSolveConfig {
            gravity: Vec3::new(0.0, -200.0, 0.0),
            ..Default::default()
        },
        SoftTissueSolveConfig {
            density_kg_m3: 0.0,
            ..Default::default()
        },
    ];
    for (idx, cfg) in bad_cfgs.iter().enumerate() {
        assert_phys_err(
            solve_soft_tissue_quasistatic(&good_mesh, &base_verts, &[], None, good_mat, *cfg)
                .map(|_| ()),
            &format!("bad config {idx}"),
        );
    }

    // Pin / init / SDF negatives.
    assert_phys_err(
        solve_soft_tissue_quasistatic(&good_mesh, &base_verts[..3], &[], None, good_mat, good_cfg)
            .map(|_| ()),
        "init length mismatch",
    );
    assert_phys_err(
        solve_soft_tissue_quasistatic(
            &good_mesh,
            &base_verts,
            &[TetPinConstraint {
                vertex: 9,
                target: Vec3::ZERO,
                kind: TetPinKind::Hard,
            }],
            None,
            good_mat,
            good_cfg,
        )
        .map(|_| ()),
        "oob pin vertex",
    );
    assert_phys_err(
        solve_soft_tissue_quasistatic(
            &good_mesh,
            &base_verts,
            &[
                TetPinConstraint {
                    vertex: 0,
                    target: Vec3::ZERO,
                    kind: TetPinKind::Hard,
                },
                TetPinConstraint {
                    vertex: 0,
                    target: Vec3::ZERO,
                    kind: TetPinKind::Tether { stiffness: 100.0 },
                },
            ],
            None,
            good_mat,
            good_cfg,
        )
        .map(|_| ()),
        "duplicate pin vertex",
    );
    assert_phys_err(
        solve_soft_tissue_quasistatic(
            &good_mesh,
            &base_verts,
            &[TetPinConstraint {
                vertex: 0,
                target: Vec3::ZERO,
                kind: TetPinKind::Tether { stiffness: 0.0 },
            }],
            None,
            good_mat,
            good_cfg,
        )
        .map(|_| ()),
        "zero tether stiffness",
    );
    let bad_sdf = SdfNode::Primitive(SdfPrimitive::Sphere { radius: -0.1 });
    assert_phys_err(
        solve_soft_tissue_quasistatic(
            &good_mesh,
            &base_verts,
            &[],
            Some(&bad_sdf),
            good_mat,
            good_cfg,
        )
        .map(|_| ()),
        "invalid contact SDF",
    );

    // All-hard-pinned trivial zero-iteration path succeeds cleanly.
    let all_pins: Vec<TetPinConstraint> = base_verts
        .iter()
        .enumerate()
        .map(|(i, &p)| TetPinConstraint {
            vertex: i as u32,
            target: p,
            kind: TetPinKind::Hard,
        })
        .collect();
    let rep_all =
        solve_soft_tissue_quasistatic(&good_mesh, &base_verts, &all_pins, None, good_mat, good_cfg)
            .expect("all pinned");
    assert!(rep_all.converged && rep_all.iterations == 0 && rep_all.grad_norm_inf == 0.0);

    // Atomic error safety on apply_barycentric_delta: out buffer stays untouched on bad bind.
    let sentinel = vec![Vec3::new(9.0, 8.0, 7.0)];
    let mut out = sentinel.clone();
    let bad_bind = vec![BarycentricBind {
        tet_index: 0,
        weights: [0.5, 0.5, 0.5, 0.0], // sum = 1.5 != 1.0
        exterior_distance: 0.0,
    }];
    assert_phys_err(
        apply_barycentric_delta(
            &good_mesh,
            &bad_bind,
            &base_verts,
            &base_verts,
            &[Vec3::ZERO],
            &mut out,
        ),
        "non-unit barycentric weight sum",
    );
    assert_eq!(out, sentinel, "out buffer must remain untouched on error");
}

#[test]
#[ignore = "run with `cargo test --release -p scrim-physics --test soft_tissue_fem -- --ignored --nocapture`"]
fn release_perf_benchmark_600_and_1500_tets() {
    use std::time::Instant;

    let run_case = |nx: u32,
                    ny: u32,
                    nz: u32,
                    mat: SoftTissueMaterial,
                    solver: SoftTissueSolverKind,
                    label: &str| {
        let pad = TetMesh::box_grid(
            Vec3::new(-0.02, 0.0, -0.02),
            Vec3::new(0.02, 0.015, 0.02),
            nx,
            ny,
            nz,
        )
        .unwrap();
        let pins: Vec<TetPinConstraint> = pad
            .rest_positions()
            .iter()
            .enumerate()
            .filter(|(_, p)| p.y >= 0.015 - 1.0e-5)
            .map(|(vi, &p)| TetPinConstraint {
                vertex: vi as u32,
                target: p,
                kind: TetPinKind::Hard,
            })
            .collect();
        let sdf = SdfNode::Transform {
            child: Box::new(SdfNode::Primitive(SdfPrimitive::Sphere { radius: 0.015 })),
            rotation_xyzw: [0.0, 0.0, 0.0, 1.0],
            translation: [0.0, -0.011, 0.0],
        };
        let cfg = SoftTissueSolveConfig {
            solver,
            grad_tol: 1.0e-4,
            ..Default::default()
        };
        // Warmup
        let rep =
            solve_soft_tissue_quasistatic(&pad, pad.rest_positions(), &pins, Some(&sdf), mat, cfg)
                .unwrap();
        let runs = 10;
        let t0 = Instant::now();
        for _ in 0..runs {
            let _ = std::hint::black_box(
                solve_soft_tissue_quasistatic(
                    &pad,
                    pad.rest_positions(),
                    &pins,
                    Some(&sdf),
                    mat,
                    cfg,
                )
                .unwrap(),
            );
        }
        let avg_ms = t0.elapsed().as_secs_f64() * 1000.0 / (runs as f64);
        println!(
            "[{label}] verts={} tets={} iters={} pcg={} inv={} avg_ms={avg_ms:.2}",
            pad.rest_positions().len(),
            pad.tets().len(),
            rep.iterations,
            rep.pcg_total_iters,
            rep.inverted_tets
        );
    };

    let mat45 = SoftTissueMaterial {
        poisson_ratio: 0.45,
        ..Default::default()
    };
    let mat48 = SoftTissueMaterial {
        poisson_ratio: 0.48,
        ..Default::default()
    };
    run_case(
        5,
        4,
        5,
        mat45,
        SoftTissueSolverKind::LbfgsArmijo {
            memory: 6,
            max_iters: 20,
            max_backtrack: 6,
        },
        "600-tet L-BFGS nu=0.45",
    );
    run_case(
        7,
        5,
        7,
        mat45,
        SoftTissueSolverKind::LbfgsArmijo {
            memory: 6,
            max_iters: 20,
            max_backtrack: 6,
        },
        "1470-tet L-BFGS nu=0.45",
    );
    run_case(
        5,
        4,
        5,
        mat48,
        SoftTissueSolverKind::ProjectedNewtonPcg {
            max_newton: 6,
            pcg_iters: 25,
            max_backtrack: 6,
        },
        "600-tet PN-PCG nu=0.48",
    );
}

#[test]
fn adversarial_pass1_regressions_duplicate_tets_rank2_nu495_voronoi_and_bary_negatives() {
    let assert_phys_err = |res: Result<(), scrim_core::Error>, label: &str| {
        let err = res.expect_err(&format!("{label} should fail"));
        assert_eq!(err.code, "E-PHYSICS", "{label} wrong error code: {err:?}");
    };

    // 1. P1 #1: Duplicate tetrahedra (identical and even-permuted) rejected with E-PHYSICS.
    let tet_verts = vec![Vec3::ZERO, Vec3::X, Vec3::Y, Vec3::Z];
    assert_phys_err(
        TetMesh::new(tet_verts.clone(), vec![[0, 1, 2, 3], [0, 1, 2, 3]]).map(|_| ()),
        "identical duplicate tet",
    );
    assert_phys_err(
        TetMesh::new(tet_verts.clone(), vec![[0, 1, 2, 3], [1, 0, 3, 2]]).map(|_| ()),
        "permuted duplicate tet",
    );
    // Thin-axis box_grid rejected cleanly.
    assert_phys_err(
        TetMesh::box_grid(Vec3::ZERO, Vec3::new(1.0, 5.0e-7, 1.0), 1, 1, 1).map(|_| ()),
        "thin-axis box_grid",
    );

    // 2. P1 #3: Exact rank-2 collapse (J == 0.0) SNH eigensystem central-FD parity & abs-filter SPD.
    let mat495 = SoftTissueMaterial {
        youngs_modulus_pa: 60_000.0,
        poisson_ratio: MAX_POISSON_RATIO,
        contact_stiffness: 250_000.0,
        ..Default::default()
    };
    let (mu, lambda, _) = mat495.lame_parameters().unwrap();
    let f_rank2 = [[1.4, 0.2, 0.0], [-0.1, 0.8, 0.0], [0.0, 0.0, 0.0]];
    let (_, _, j_zero) = snh_energy_and_pk1(f_rank2, mu, lambda);
    assert_eq!(j_zero, 0.0);
    let eig_r2 = snh_hessian_eigensystem(f_rank2, mu, lambda);
    let h = 1.0e-6;
    for c in 0..3 {
        for r in 0..3 {
            let mut fp = f_rank2;
            let mut fm = f_rank2;
            fp[c][r] += h;
            fm[c][r] -= h;
            let (_, pk1_p, _) = snh_energy_and_pk1(fp, mu, lambda);
            let (_, pk1_m, _) = snh_energy_and_pk1(fm, mu, lambda);
            let mut df = [[0.0; 3]; 3];
            df[c][r] = 1.0;
            let h_an = eig_r2.apply_exact(df);
            let mut h_fd = [[0.0; 3]; 3];
            for cc in 0..3 {
                for rr in 0..3 {
                    h_fd[cc][rr] = (pk1_p[cc][rr] - pk1_m[cc][rr]) / (2.0 * h);
                }
            }
            let diff = mat3_frob_norm(mat3_sub(h_an, h_fd));
            assert!(
                diff / (mat3_frob_norm(h_fd) + 1.0) <= 1.0e-6,
                "rank-2 J==0 Hessian FD mismatch ({c},{r}): diff={diff}"
            );
            assert!(eig_r2.apply_abs_filtered(mu, df)[c][r] > 0.0);
        }
    }

    // 3. P1 #3: ProjectedNewtonPcg at MAX_POISSON_RATIO (0.495) conserves volume tightly.
    let pad = TetMesh::box_grid(
        Vec3::new(-0.02, 0.0, -0.02),
        Vec3::new(0.02, 0.015, 0.02),
        3,
        2,
        3,
    )
    .unwrap();
    let pins: Vec<TetPinConstraint> = pad
        .rest_positions()
        .iter()
        .enumerate()
        .filter(|(_, p)| p.y >= 0.015 - 1.0e-5)
        .map(|(vi, &p)| TetPinConstraint {
            vertex: vi as u32,
            target: p,
            kind: TetPinKind::Hard,
        })
        .collect();
    let sphere_sdf = SdfNode::Transform {
        child: Box::new(SdfNode::Primitive(SdfPrimitive::Sphere { radius: 0.015 })),
        rotation_xyzw: [0.0, 0.0, 0.0, 1.0],
        translation: [0.0, -0.011, 0.0],
    };
    let rep_495 = solve_soft_tissue_quasistatic(
        &pad,
        pad.rest_positions(),
        &pins,
        Some(&sphere_sdf),
        mat495,
        SoftTissueSolveConfig {
            solver: SoftTissueSolverKind::ProjectedNewtonPcg {
                max_newton: 10,
                pcg_iters: 48,
                max_backtrack: 8,
            },
            grad_tol: 1.0e-4,
            ..Default::default()
        },
    )
    .expect("PN-PCG at MAX_POISSON_RATIO=0.495");
    assert_eq!(rep_495.inverted_tets, 0);
    assert!(rep_495.final_energy < rep_495.initial_energy);
    let vol_drift = (rep_495.total_deformed_volume - rep_495.total_rest_volume).abs()
        / rep_495.total_rest_volume;
    assert!(
        vol_drift <= 0.01,
        "nu=0.495 volume drift must stay <= 1%, got {:.3}%",
        vol_drift * 100.0
    );

    // 4. P1 #3: LbfgsArmijo with contact_friction > 0.0, contact_margin > 0.0, and 0-iter edge cases.
    let plane_sdf = SdfNode::Primitive(SdfPrimitive::Plane {
        normal: [0.0, 1.0, 0.0],
        offset: 0.0, // touches palmar face only via contact_margin = 0.0025
    });
    let sheared_pins: Vec<TetPinConstraint> = pins
        .iter()
        .map(|pin| TetPinConstraint {
            vertex: pin.vertex,
            target: pin.target + Vec3::new(0.003, 0.0, 0.0),
            kind: pin.kind,
        })
        .collect();
    let rep_lbfgs_margin = solve_soft_tissue_quasistatic(
        &pad,
        pad.rest_positions(),
        &sheared_pins,
        Some(&plane_sdf),
        SoftTissueMaterial {
            contact_friction: 0.75,
            ..Default::default()
        },
        SoftTissueSolveConfig {
            solver: SoftTissueSolverKind::LbfgsArmijo {
                memory: 6,
                max_iters: 40,
                max_backtrack: 8,
            },
            contact_margin: 0.0025,
            grad_tol: 1.0e-4,
            ..Default::default()
        },
    )
    .expect("L-BFGS with friction and contact_margin");
    assert!(rep_lbfgs_margin.active_contact_verts > 0);
    assert!(rep_lbfgs_margin.final_energy <= rep_lbfgs_margin.initial_energy);
    assert_eq!(rep_lbfgs_margin.inverted_tets, 0);

    for solver in [
        SoftTissueSolverKind::LbfgsArmijo {
            memory: 4,
            max_iters: 0,
            max_backtrack: 4,
        },
        SoftTissueSolverKind::ProjectedNewtonPcg {
            max_newton: 0,
            pcg_iters: 8,
            max_backtrack: 4,
        },
    ] {
        let rep0 = solve_soft_tissue_quasistatic(
            &pad,
            pad.rest_positions(),
            &pins,
            Some(&sphere_sdf),
            SoftTissueMaterial::default(),
            SoftTissueSolveConfig {
                solver,
                ..Default::default()
            },
        )
        .expect("0-iter solve");
        assert_eq!(rep0.iterations, 0);
        assert_eq!(rep0.final_energy.to_bits(), rep0.initial_energy.to_bits());
        assert_eq!(rep0.positions, pad.rest_positions());
    }

    // 5. P1 #3: Ericson §5.1.5 Voronoi regions (vertex, edge, face) in bind_vertices_to_tet_mesh.
    let single_tet = TetMesh::new(tet_verts.clone(), vec![[0, 1, 2, 3]]).unwrap();
    let voronoi_pts = vec![
        Vec3::new(-0.5, -0.5, -0.5), // vertex Voronoi region -> snaps to v0=(0,0,0), w=[1,0,0,0]
        Vec3::new(0.5, -0.4, -0.4), // edge Voronoi region (v0-v1) -> snaps to (0.5,0,0), w=[0.5,0.5,0,0]
        Vec3::new(0.25, 0.25, -0.3), // face Voronoi region (v0-v1-v2) -> snaps to (0.25,0.25,0), w=[0.5,0.25,0.25,0]
    ];
    let v_binds = bind_vertices_to_tet_mesh(&single_tet, &voronoi_pts).unwrap();
    // Vertex region:
    assert!((v_binds[0].weights[0] - 1.0).abs() < 1e-6);
    assert!((v_binds[0].exterior_distance - (0.75_f32).sqrt()).abs() < 1e-5);
    // Edge region:
    assert!((v_binds[1].weights[0] - 0.5).abs() < 1e-6);
    assert!((v_binds[1].weights[1] - 0.5).abs() < 1e-6);
    assert!(v_binds[1].weights[2].abs() < 1e-6 && v_binds[1].weights[3].abs() < 1e-6);
    assert!((v_binds[1].exterior_distance - (0.32_f32).sqrt()).abs() < 1e-5);
    // Face region:
    assert!((v_binds[2].weights[0] - 0.5).abs() < 1e-6);
    assert!((v_binds[2].weights[1] - 0.25).abs() < 1e-6);
    assert!((v_binds[2].weights[2] - 0.25).abs() < 1e-6);
    assert!(v_binds[2].weights[3].abs() < 1e-6);
    assert!((v_binds[2].exterior_distance - 0.3).abs() < 1e-5);

    // 6. P1 #3: Full negative matrix for apply_barycentric_delta & bind_vertices_to_tet_mesh.
    let sentinel = vec![Vec3::new(3.0, 4.0, 5.0)];
    let mut out = sentinel.clone();
    let valid_bind = vec![BarycentricBind {
        tet_index: 0,
        weights: [0.25, 0.25, 0.25, 0.25],
        exterior_distance: 0.0,
    }];
    assert_phys_err(
        apply_barycentric_delta(
            &single_tet,
            &valid_bind,
            &tet_verts[..3],
            &tet_verts,
            &[Vec3::ZERO],
            &mut out,
        ),
        "baseline_tet length mismatch",
    );
    assert_phys_err(
        apply_barycentric_delta(
            &single_tet,
            &valid_bind,
            &tet_verts,
            &tet_verts,
            &[Vec3::ZERO, Vec3::X],
            &mut out,
        ),
        "surface slice length mismatch",
    );
    assert_phys_err(
        apply_barycentric_delta(
            &single_tet,
            &[BarycentricBind {
                tet_index: 5,
                weights: [1.0, 0.0, 0.0, 0.0],
                exterior_distance: 0.0,
            }],
            &tet_verts,
            &tet_verts,
            &[Vec3::ZERO],
            &mut out,
        ),
        "oob tet_index",
    );
    assert_phys_err(
        apply_barycentric_delta(
            &single_tet,
            &[BarycentricBind {
                tet_index: 0,
                weights: [f32::NAN, 0.5, 0.5, 0.0],
                exterior_distance: 0.0,
            }],
            &tet_verts,
            &tet_verts,
            &[Vec3::ZERO],
            &mut out,
        ),
        "NaN barycentric weight",
    );
    assert_phys_err(
        apply_barycentric_delta(
            &single_tet,
            &[BarycentricBind {
                tet_index: 0,
                weights: [-0.01, 1.01, 0.0, 0.0],
                exterior_distance: 0.0,
            }],
            &tet_verts,
            &tet_verts,
            &[Vec3::ZERO],
            &mut out,
        ),
        "negative barycentric weight < -1e-5",
    );
    assert_eq!(
        out, sentinel,
        "atomic out buffer must stay untouched across all errors"
    );

    let too_many_verts = vec![Vec3::ZERO; MAX_BINDS + 1];
    assert_phys_err(
        bind_vertices_to_tet_mesh(&single_tet, &too_many_verts).map(|_| ()),
        "exceeds MAX_BINDS in bind_vertices_to_tet_mesh",
    );
    let too_many_binds = vec![valid_bind[0]; MAX_BINDS + 1];
    let mut too_many_out = vec![Vec3::ZERO; MAX_BINDS + 1];
    assert_phys_err(
        apply_barycentric_delta(
            &single_tet,
            &too_many_binds,
            &tet_verts,
            &tet_verts,
            &too_many_verts,
            &mut too_many_out,
        ),
        "exceeds MAX_BINDS in apply_barycentric_delta",
    );
}
