#![forbid(unsafe_code)]

use scrim_math::glam::Vec3;
use scrim_math::sdf::{
    MAX_SDF_DEPTH, MAX_SDF_NODES, MAX_SDF_UNION_CHILDREN, SdfNode, SdfPrimitive,
    closest_point_on_segment_f64, closest_points_segment_segment_f32,
    closest_points_segment_segment_f64,
};

fn assert_vec3_close(a: [f64; 3], b: [f64; 3], tol: f64, label: &str) {
    for k in 0..3 {
        assert!(
            (a[k] - b[k]).abs() <= tol,
            "{label}: axis {k} mismatch: got {} expected {} (tol {tol})",
            a[k],
            b[k]
        );
    }
}

fn check_fd_gradient(node: &SdfNode, p: [f64; 3], label: &str) {
    let q = node.query(p).expect(label);
    let n_len =
        (q.normal[0] * q.normal[0] + q.normal[1] * q.normal[1] + q.normal[2] * q.normal[2]).sqrt();
    assert!(
        (n_len - 1.0).abs() <= 1e-12,
        "{label}: normal must be unit length, got {n_len}"
    );
    // Closest point must lie on the zero isosurface.
    let cp_sd = node.signed_distance(q.closest_point).expect(label);
    assert!(
        cp_sd.abs() <= 1e-9,
        "{label}: sdf(closest_point) = {cp_sd} must be ~0"
    );
    // p - sd * normal == closest_point.
    let reconstructed = [
        p[0] - q.signed_distance * q.normal[0],
        p[1] - q.signed_distance * q.normal[1],
        p[2] - q.signed_distance * q.normal[2],
    ];
    assert_vec3_close(reconstructed, q.closest_point, 1e-9, label);

    // Central finite difference gradient check at smooth points.
    let h = 1e-6;
    let mut fd = [0.0; 3];
    for k in 0..3 {
        let mut p_hi = p;
        let mut p_lo = p;
        p_hi[k] += h;
        p_lo[k] -= h;
        let d_hi = node.signed_distance(p_hi).unwrap();
        let d_lo = node.signed_distance(p_lo).unwrap();
        fd[k] = (d_hi - d_lo) / (2.0 * h);
    }
    assert_vec3_close(q.normal, fd, 1e-5, label);
}

#[test]
fn segment_segment_closest_points_covers_skew_parallel_collinear_degenerate_and_scales() {
    // 1) Skew lines: X-axis vs elevated Z-axis.
    let skew = closest_points_segment_segment_f64(
        [-1.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 2.0, -1.0],
        [0.0, 2.0, 1.0],
    )
    .unwrap();
    assert_vec3_close(skew.c1, [0.0, 0.0, 0.0], 1e-12, "skew c1");
    assert_vec3_close(skew.c2, [0.0, 2.0, 0.0], 1e-12, "skew c2");
    assert!((skew.s - 0.5).abs() <= 1e-12);
    assert!((skew.t - 0.5).abs() <= 1e-12);
    assert!((skew.dist - 2.0).abs() <= 1e-12);

    // 2) Intersecting segments -> dist == 0.
    let cross = closest_points_segment_segment_f64(
        [-1.0, -1.0, 0.0],
        [1.0, 1.0, 0.0],
        [-1.0, 1.0, 0.0],
        [1.0, -1.0, 0.0],
    )
    .unwrap();
    assert!(cross.dist <= 1e-15, "cross.dist={}", cross.dist);
    assert_vec3_close(cross.c1, [0.0, 0.0, 0.0], 1e-12, "cross c1");
    assert_vec3_close(cross.c2, [0.0, 0.0, 0.0], 1e-12, "cross c2");

    // 3) Parallel overlapping (canonical s = 0, clamped onto overlap).
    let par_ov = closest_points_segment_segment_f64(
        [0.0, 0.0, 0.0],
        [2.0, 0.0, 0.0],
        [1.0, 1.5, 0.0],
        [3.0, 1.5, 0.0],
    )
    .unwrap();
    assert!((par_ov.dist - 1.5).abs() <= 1e-12);
    assert_vec3_close(par_ov.c1, [1.0, 0.0, 0.0], 1e-12, "par_ov c1");
    assert_vec3_close(par_ov.c2, [1.0, 1.5, 0.0], 1e-12, "par_ov c2");

    // 4) Parallel disjoint (endpoints closest).
    let par_dis = closest_points_segment_segment_f64(
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [3.0, 4.0, 0.0],
        [5.0, 4.0, 0.0],
    )
    .unwrap();
    assert_vec3_close(par_dis.c1, [1.0, 0.0, 0.0], 1e-12, "par_dis c1");
    assert_vec3_close(par_dis.c2, [3.0, 4.0, 0.0], 1e-12, "par_dis c2");
    assert!((par_dis.dist - (20.0_f64).sqrt()).abs() <= 1e-12);

    // 5) Collinear disjoint & touching.
    let col = closest_points_segment_segment_f64(
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [5.0, 0.0, 0.0],
        [7.0, 0.0, 0.0],
    )
    .unwrap();
    assert!((col.dist - 4.0).abs() <= 1e-12);
    assert_vec3_close(col.c1, [1.0, 0.0, 0.0], 1e-12, "col c1");
    assert_vec3_close(col.c2, [5.0, 0.0, 0.0], 1e-12, "col c2");

    // 6) Point-degenerate segments.
    let deg1 = closest_points_segment_segment_f64(
        [0.5, 2.0, 0.0],
        [0.5, 2.0, 0.0],
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
    )
    .unwrap();
    assert!((deg1.dist - 2.0).abs() <= 1e-12);
    assert_vec3_close(deg1.c2, [0.5, 0.0, 0.0], 1e-12, "deg1 c2");

    let deg_both = closest_points_segment_segment_f64(
        [1.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 3.0, 0.0],
        [1.0, 3.0, 0.0],
    )
    .unwrap();
    assert!((deg_both.dist - 3.0).abs() <= 1e-12);

    // 7) Micro-scale (1e-6 m) and macro-scale (1e4 m) accuracy (scale-relative parallel threshold).
    let micro = closest_points_segment_segment_f64(
        [0.0, 0.0, 0.0],
        [1e-6, 0.0, 0.0],
        [0.5e-6, 2e-6, -1e-6],
        [0.5e-6, 2e-6, 1e-6],
    )
    .unwrap();
    assert!((micro.dist - 2e-6).abs() <= 1e-18);
    assert!((micro.s - 0.5).abs() <= 1e-12);
    assert!((micro.t - 0.5).abs() <= 1e-12);

    let macro_seg = closest_points_segment_segment_f64(
        [0.0, 0.0, 0.0],
        [1e4, 0.0, 0.0],
        [5e3, 2e4, -1e4],
        [5e3, 2e4, 1e4],
    )
    .unwrap();
    assert!((macro_seg.dist - 2e4).abs() <= 1e-8);

    // 8) f32 wrapper & point-on-segment helper + non-finite rejection.
    let (v1, v2) = closest_points_segment_segment_f32(
        Vec3::new(-1.0, 0.0, 0.0),
        Vec3::new(1.0, 0.0, 0.0),
        Vec3::new(0.0, 2.0, -1.0),
        Vec3::new(0.0, 2.0, 1.0),
    )
    .unwrap();
    assert_eq!(v1, Vec3::ZERO);
    assert_eq!(v2, Vec3::new(0.0, 2.0, 0.0));

    let (cp, t) =
        closest_point_on_segment_f64([0.0, 0.0, 0.0], [0.0, 4.0, 0.0], [2.0, 3.0, 0.0]).unwrap();
    assert_vec3_close(cp, [0.0, 3.0, 0.0], 1e-12, "point on seg");
    assert!((t - 0.75).abs() <= 1e-12);

    assert!(
        closest_points_segment_segment_f64(
            [f64::NAN, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0; 3],
            [0.0, 1.0, 0.0]
        )
        .is_err()
    );
    assert!(closest_point_on_segment_f64([0.0; 3], [f64::INFINITY, 0.0, 0.0], [0.0; 3]).is_err());
}

#[test]
fn all_sdf_primitives_match_fd_gradients_curvatures_and_exact_surface_points() {
    // 1) Sphere
    let sphere = SdfNode::Primitive(SdfPrimitive::Sphere { radius: 0.75 });
    check_fd_gradient(&sphere, [1.2, -0.4, 0.8], "sphere outside");
    check_fd_gradient(&sphere, [0.2, 0.1, -0.15], "sphere inside");
    let sc = sphere.query([0.0, 0.0, 0.0]).unwrap();
    assert_eq!(sc.signed_distance, -0.75);
    assert_eq!(sc.normal, [0.0, 1.0, 0.0]);
    assert_eq!(sc.min_curvature_radius, 0.75);
    assert!(sphere.signed_distance(sc.closest_point).unwrap().abs() <= 1e-12);

    // 2) Capsule (including exact interior axis fallback -> closest_point still on surface!)
    let cap = SdfNode::Primitive(SdfPrimitive::Capsule {
        a: [0.0, -0.5, 0.0],
        b: [0.0, 0.5, 0.0],
        radius: 0.25,
    });
    check_fd_gradient(&cap, [0.6, 0.1, -0.2], "capsule barrel outside");
    check_fd_gradient(&cap, [0.1, 0.9, 0.15], "capsule cap outside");
    check_fd_gradient(&cap, [0.08, 0.2, 0.04], "capsule inside");
    let cap_axis = cap.query([0.0, 0.0, 0.0]).unwrap();
    assert_eq!(cap_axis.signed_distance, -0.25);
    assert!(
        cap.signed_distance(cap_axis.closest_point).unwrap().abs() <= 1e-12,
        "capsule interior-axis closest_point must lie on barrel surface"
    );

    // 3) Box (outside face, outside edge, outside corner, inside face, exact center tie-break)
    let bx = SdfNode::Primitive(SdfPrimitive::Box {
        half_extents: [1.0, 0.5, 0.75],
    });
    check_fd_gradient(&bx, [1.5, 0.1, -0.2], "box face outside");
    check_fd_gradient(&bx, [1.3, 0.9, 0.1], "box edge outside");
    check_fd_gradient(&bx, [1.3, 0.9, 1.1], "box corner outside");
    check_fd_gradient(&bx, [0.2, 0.35, -0.1], "box inside");
    assert!(
        bx.query([1.5, 0.1, -0.2])
            .unwrap()
            .min_curvature_radius
            .is_infinite()
    );
    assert_eq!(bx.query([1.3, 0.9, 0.1]).unwrap().min_curvature_radius, 0.0);
    // Cube center tie-break: X -> Y -> Z with positive sign.
    let cube = SdfNode::Primitive(SdfPrimitive::Box {
        half_extents: [1.0, 1.0, 1.0],
    });
    let cc = cube.query([0.0, 0.0, 0.0]).unwrap();
    assert_eq!(cc.signed_distance, -1.0);
    assert_eq!(cc.normal, [1.0, 0.0, 0.0]);
    assert_eq!(cc.closest_point, [1.0, 0.0, 0.0]);

    // 4) RoundedBox
    let rbox = SdfNode::Primitive(SdfPrimitive::RoundedBox {
        half_extents: [0.6, 0.4, 0.5],
        radius: 0.15,
    });
    check_fd_gradient(&rbox, [1.1, 0.1, -0.1], "rbox flat outside");
    check_fd_gradient(&rbox, [0.9, 0.7, 0.8], "rbox corner outside");
    check_fd_gradient(&rbox, [0.1, 0.3, -0.1], "rbox inside");
    assert!(
        rbox.query([1.1, 0.1, -0.1])
            .unwrap()
            .min_curvature_radius
            .is_infinite()
    );
    assert_eq!(
        rbox.query([0.9, 0.7, 0.8]).unwrap().min_curvature_radius,
        0.15
    );

    // 5) Cylinder (barrel, cap, rim, inside barrel, inside cap, center axis)
    let cyl = SdfNode::Primitive(SdfPrimitive::Cylinder {
        half_height: 0.8,
        radius: 0.3,
    });
    check_fd_gradient(&cyl, [0.7, 0.2, -0.4], "cyl barrel outside");
    check_fd_gradient(&cyl, [0.1, 1.2, -0.05], "cyl cap outside");
    check_fd_gradient(&cyl, [0.6, 1.1, 0.3], "cyl rim outside");
    check_fd_gradient(&cyl, [0.15, 0.1, 0.05], "cyl inside barrel");
    check_fd_gradient(&cyl, [0.05, 0.72, 0.02], "cyl inside cap");
    assert_eq!(
        cyl.query([0.7, 0.2, -0.4]).unwrap().min_curvature_radius,
        0.3
    );
    assert!(
        cyl.query([0.1, 1.2, -0.05])
            .unwrap()
            .min_curvature_radius
            .is_infinite()
    );
    assert_eq!(
        cyl.query([0.6, 1.1, 0.3]).unwrap().min_curvature_radius,
        0.0
    );
    let cyl_axis = cyl.query([0.0, 0.0, 0.0]).unwrap();
    assert_eq!(cyl_axis.signed_distance, -0.3);
    assert!(cyl.signed_distance(cyl_axis.closest_point).unwrap().abs() <= 1e-12);

    // 6) Plane
    let inv_s2 = 1.0 / (2.0_f64).sqrt();
    let plane = SdfNode::Primitive(SdfPrimitive::Plane {
        normal: [inv_s2, inv_s2, 0.0],
        offset: 0.5,
    });
    check_fd_gradient(&plane, [2.0, 1.0, -3.0], "plane outside");
    check_fd_gradient(&plane, [-1.0, -0.5, 0.2], "plane inside");
    assert!(
        plane
            .query([2.0, 1.0, -3.0])
            .unwrap()
            .min_curvature_radius
            .is_infinite()
    );
}

#[test]
fn sdf_transform_and_union_preserve_exact_distance_and_reject_invalid_trees() {
    // 90-degree rotation around +Z mapping local +Y to world -X, translated by (2, 1, 0).
    let s = (0.5_f64).sqrt();
    let rot_z_90 = [0.0, 0.0, s, s];
    let transformed_cyl = SdfNode::Transform {
        child: Box::new(SdfNode::Primitive(SdfPrimitive::Cylinder {
            half_height: 0.6,
            radius: 0.2,
        })),
        rotation_xyzw: rot_z_90,
        translation: [2.0, 1.0, 0.0],
    };
    check_fd_gradient(&transformed_cyl, [2.1, 1.6, 0.3], "transformed cyl outside");
    check_fd_gradient(&transformed_cyl, [2.8, 1.05, 0.05], "transformed cyl cap");

    let union = SdfNode::Union(vec![
        SdfNode::Primitive(SdfPrimitive::Sphere { radius: 0.5 }),
        transformed_cyl,
    ]);
    check_fd_gradient(&union, [-0.9, 0.2, 0.1], "union sphere branch");
    check_fd_gradient(&union, [2.1, 1.7, -0.2], "union cyl branch");

    // Tie-break determinism in Union: equidistant spheres pick index 0.
    let tie_union = SdfNode::Union(vec![
        SdfNode::Transform {
            child: Box::new(SdfNode::Primitive(SdfPrimitive::Sphere { radius: 0.5 })),
            rotation_xyzw: [0.0, 0.0, 0.0, 1.0],
            translation: [-1.0, 0.0, 0.0],
        },
        SdfNode::Transform {
            child: Box::new(SdfNode::Primitive(SdfPrimitive::Sphere { radius: 0.5 })),
            rotation_xyzw: [0.0, 0.0, 0.0, 1.0],
            translation: [1.0, 0.0, 0.0],
        },
    ]);
    let tie_q = tie_union.query([0.0, 0.0, 0.0]).unwrap();
    assert_vec3_close(tie_q.normal, [1.0, 0.0, 0.0], 1e-12, "tie chooses child 0");

    // Negative validation checks.
    assert!(SdfPrimitive::Sphere { radius: 0.0 }.validate().is_err());
    assert!(SdfPrimitive::Sphere { radius: -1.0 }.validate().is_err());
    assert!(
        SdfPrimitive::Sphere { radius: f64::NAN }
            .validate()
            .is_err()
    );
    assert!(
        SdfPrimitive::Box {
            half_extents: [1.0, 0.0, 1.0]
        }
        .validate()
        .is_err()
    );
    assert!(
        SdfPrimitive::RoundedBox {
            half_extents: [1.0, 1.0, 1.0],
            radius: -0.01
        }
        .validate()
        .is_err()
    );
    assert!(
        SdfPrimitive::Cylinder {
            half_height: 1.0,
            radius: 0.0
        }
        .validate()
        .is_err()
    );
    assert!(
        SdfPrimitive::Plane {
            normal: [2.0, 0.0, 0.0],
            offset: 0.0
        }
        .validate()
        .is_err()
    );
    assert!(SdfNode::Union(vec![]).validate().is_err());
    assert!(
        SdfNode::Transform {
            child: Box::new(SdfNode::Primitive(SdfPrimitive::Sphere { radius: 1.0 })),
            rotation_xyzw: [0.0, 0.0, 0.0, 2.0],
            translation: [0.0; 3],
        }
        .validate()
        .is_err()
    );

    // Depth cap guard (> MAX_SDF_DEPTH rejected).
    let mut deep = SdfNode::Primitive(SdfPrimitive::Sphere { radius: 1.0 });
    for _ in 0..=MAX_SDF_DEPTH {
        deep = SdfNode::Transform {
            child: Box::new(deep),
            rotation_xyzw: [0.0, 0.0, 0.0, 1.0],
            translation: [0.0; 3],
        };
    }
    assert!(deep.validate().is_err());

    // Union direct child fan-out cap (> MAX_SDF_UNION_CHILDREN rejected).
    let wide = SdfNode::Union(
        (0..=MAX_SDF_UNION_CHILDREN)
            .map(|_| SdfNode::Primitive(SdfPrimitive::Sphere { radius: 1.0 }))
            .collect(),
    );
    assert!(wide.validate().is_err());

    // Total node budget cap (> MAX_SDF_NODES across nested unions rejected).
    let leaf_group = SdfNode::Union(
        (0..200)
            .map(|_| SdfNode::Primitive(SdfPrimitive::Sphere { radius: 1.0 }))
            .collect(),
    );
    let too_many_nodes = SdfNode::Union(vec![leaf_group; 6]);
    assert!(too_many_nodes.validate().is_err());
    const { assert!(MAX_SDF_NODES < 6 * 201 + 1) };
}

#[test]
fn adversarial_scale_subnormal_micro_sdf_and_validated_handle_regressions() {
    // 1. P1 #4a: 1m segment vs distant 2e13m segment must NOT collapse seg 1 into a point.
    let far = closest_points_segment_segment_f64(
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.5, 1e13, -1e13],
        [0.5, 1e13, 1e13],
    )
    .expect("far segments");
    assert!((far.s - 0.5).abs() < 1e-12, "s={}", far.s);
    assert!((far.t - 0.5).abs() < 1e-12, "t={}", far.t);
    assert_vec3_close(far.c1, [0.5, 0.0, 0.0], 1e-12, "far c1");
    assert_vec3_close(far.c2, [0.5, 1e13, 0.0], 1e-1, "far c2");

    // 2. P1 #4b: subnormal separation must preserve exact non-zero distance.
    let sub = closest_points_segment_segment_f64(
        [0.0; 3],
        [0.0; 3],
        [1e-310, 0.0, 0.0],
        [1e-310, 0.0, 0.0],
    )
    .expect("subnormal points");
    assert!(
        (sub.dist - 1e-310).abs() <= 1e-320,
        "expected dist ~1e-310, got {}",
        sub.dist
    );

    // 3. P1 #5: micro-scale Sphere / Capsule / Cylinder satisfy p - sd * normal == closest_point.
    let micro_sphere = SdfPrimitive::Sphere { radius: 1e-13 };
    let p_s = [5e-13, 0.0, 0.0];
    let q_s = micro_sphere.query(p_s).expect("micro sphere");
    assert_vec3_close(q_s.normal, [1.0, 0.0, 0.0], 1e-12, "micro sphere normal");
    assert!((q_s.signed_distance - 4e-13).abs() <= 1e-24);
    assert_vec3_close(
        q_s.closest_point,
        [1e-13, 0.0, 0.0],
        1e-24,
        "micro sphere cp",
    );
    let reconstructed = [
        p_s[0] - q_s.signed_distance * q_s.normal[0],
        p_s[1] - q_s.signed_distance * q_s.normal[1],
        p_s[2] - q_s.signed_distance * q_s.normal[2],
    ];
    assert_vec3_close(reconstructed, q_s.closest_point, 1e-24, "p - sd*n == cp");

    let micro_cap = SdfPrimitive::Capsule {
        a: [0.0, -1e-13, 0.0],
        b: [0.0, 1e-13, 0.0],
        radius: 1e-13,
    };
    let q_c = micro_cap.query([4e-13, 0.0, 0.0]).expect("micro capsule");
    assert_vec3_close(q_c.normal, [1.0, 0.0, 0.0], 1e-12, "micro capsule normal");
    assert!((q_c.signed_distance - 3e-13).abs() <= 1e-24);

    let micro_cyl = SdfPrimitive::Cylinder {
        half_height: 2e-13,
        radius: 1e-13,
    };
    let q_y = micro_cyl.query([0.0, 0.0, 3e-13]).expect("micro cylinder");
    assert_vec3_close(q_y.normal, [0.0, 0.0, 1.0], 1e-12, "micro cyl normal");
    assert!((q_y.signed_distance - 2e-13).abs() <= 1e-24);

    // 4. RoundedBox with radius == 0.0 matches Box identically.
    let rb0 = SdfPrimitive::RoundedBox {
        half_extents: [0.5, 0.4, 0.3],
        radius: 0.0,
    };
    let bx = SdfPrimitive::Box {
        half_extents: [0.5, 0.4, 0.3],
    };
    for p in [[0.8, 0.6, 0.0], [0.1, -0.1, 0.05], [0.9, 0.0, 0.0]] {
        assert_eq!(rb0.query(p).unwrap(), bx.query(p).unwrap());
    }

    // 5. ValidatedSdf::query matches SdfNode::query bit-for-bit.
    let tree = SdfNode::Union(vec![
        SdfNode::Primitive(SdfPrimitive::Sphere { radius: 0.5 }),
        SdfNode::Primitive(bx),
    ]);
    let prepared = tree.prepare().expect("prepare valid sdf");
    let p_q = [0.6, 0.2, -0.1];
    assert_eq!(prepared.query(p_q).unwrap(), tree.query(p_q).unwrap());
    assert_eq!(
        prepared.signed_distance(p_q).unwrap().to_bits(),
        tree.signed_distance(p_q).unwrap().to_bits()
    );
}

#[test]
fn analytical_sdf_hessians_match_central_fd_across_all_primitives_and_transforms() {
    let check_fd_hessian = |node: &SdfNode, p: [f64; 3], label: &str| {
        let prepared = node.prepare().expect(label);
        let (q0, h_an) = prepared.query_with_hessian(p).expect(label);
        assert_eq!(q0, node.query(p).unwrap());
        assert_eq!(h_an, node.hessian(p).unwrap());
        // Verify exact symmetry.
        for r in 0..3 {
            for c in 0..3 {
                assert!(
                    (h_an[r][c] - h_an[c][r]).abs() <= 1e-12,
                    "{label}: Hessian not symmetric at ({r},{c})"
                );
            }
        }
        let step = 1e-6_f64;
        for col in 0..3 {
            let mut pp = p;
            let mut pm = p;
            pp[col] += step;
            pm[col] -= step;
            let np = prepared.query(pp).expect(label).normal;
            let nm = prepared.query(pm).expect(label).normal;
            for row in 0..3 {
                let fd = (np[row] - nm[row]) / (2.0 * step);
                assert!(
                    (h_an[row][col] - fd).abs() <= 1e-5,
                    "{label}: H[{row}][{col}] mismatch at p={p:?}: an={} fd={fd}",
                    h_an[row][col]
                );
            }
        }
    };

    // Sphere (outside + inside)
    let sph = SdfNode::Primitive(SdfPrimitive::Sphere { radius: 0.4 });
    check_fd_hessian(&sph, [0.5, -0.3, 0.25], "sphere out");
    check_fd_hessian(&sph, [0.15, 0.1, -0.12], "sphere in");

    // Capsule (barrel + cap)
    let cap = SdfNode::Primitive(SdfPrimitive::Capsule {
        a: [0.0, -0.3, 0.0],
        b: [0.0, 0.3, 0.0],
        radius: 0.15,
    });
    check_fd_hessian(&cap, [0.25, 0.1, -0.18], "capsule barrel");
    check_fd_hessian(&cap, [0.2, 0.55, -0.15], "capsule cap");

    // Box / RoundedBox (flat face, edge, corner)
    let rbox = SdfNode::Primitive(SdfPrimitive::RoundedBox {
        half_extents: [0.3, 0.2, 0.25],
        radius: 0.05,
    });
    check_fd_hessian(&rbox, [0.5, 0.05, -0.05], "rbox flat face");
    check_fd_hessian(&rbox, [0.55, 0.42, 0.05], "rbox edge");
    check_fd_hessian(&rbox, [0.55, 0.42, -0.48], "rbox corner");

    // Cylinder (barrel, flat cap, rim)
    let cyl = SdfNode::Primitive(SdfPrimitive::Cylinder {
        half_height: 0.3,
        radius: 0.2,
    });
    check_fd_hessian(&cyl, [0.35, 0.1, -0.22], "cyl barrel");
    check_fd_hessian(&cyl, [0.05, 0.5, -0.04], "cyl cap");
    check_fd_hessian(&cyl, [0.38, 0.48, -0.21], "cyl rim");

    // Plane (zero Hessian)
    let plane = SdfNode::Primitive(SdfPrimitive::Plane {
        normal: [0.0, 1.0, 0.0],
        offset: -0.2,
    });
    check_fd_hessian(&plane, [0.3, 0.4, -0.5], "plane");

    // Rotated & translated Transform + Union
    let q_rot = [0.25881904510252074, 0.0, 0.0, 0.9659258262890683]; // 30° about +X
    let tree = SdfNode::Union(vec![
        SdfNode::Transform {
            child: Box::new(cyl.clone()),
            rotation_xyzw: q_rot,
            translation: [0.5, -0.2, 0.3],
        },
        SdfNode::Transform {
            child: Box::new(cap),
            rotation_xyzw: [0.0, 0.3826834323650898, 0.0, 0.9238795325112867],
            translation: [-0.6, 0.1, -0.2],
        },
    ]);
    check_fd_hessian(&tree, [0.85, 0.25, 0.05], "union transform cyl rim");
    check_fd_hessian(&tree, [-0.4, 0.2, -0.05], "union transform cap barrel");

    // Unrounded Box: flat face, edge, and corner analytical Hessians match FD.
    let ubox = SdfNode::Primitive(SdfPrimitive::Box {
        half_extents: [0.3, 0.2, 0.25],
    });
    check_fd_hessian(&ubox, [0.55, 0.05, -0.05], "unrounded box face");
    check_fd_hessian(&ubox, [0.55, 0.42, 0.05], "unrounded box edge");
    check_fd_hessian(&ubox, [0.55, 0.42, -0.48], "unrounded box corner");

    // Union tie-break Hessian matches winning child 0.
    let tie_union = SdfNode::Union(vec![
        SdfNode::Transform {
            child: Box::new(SdfNode::Primitive(SdfPrimitive::Sphere { radius: 0.4 })),
            rotation_xyzw: [0.0, 0.0, 0.0, 1.0],
            translation: [-1.0, 0.0, 0.0],
        },
        SdfNode::Transform {
            child: Box::new(SdfNode::Primitive(SdfPrimitive::Sphere { radius: 0.4 })),
            rotation_xyzw: [0.0, 0.0, 0.0, 1.0],
            translation: [1.0, 0.0, 0.0],
        },
    ]);
    let (tq, th) = tie_union.query_with_hessian([0.0, 0.0, 0.0]).unwrap();
    let (c0q, c0h) = SdfNode::Transform {
        child: Box::new(SdfNode::Primitive(SdfPrimitive::Sphere { radius: 0.4 })),
        rotation_xyzw: [0.0, 0.0, 0.0, 1.0],
        translation: [-1.0, 0.0, 0.0],
    }
    .query_with_hessian([0.0, 0.0, 0.0])
    .unwrap();
    assert_eq!(tq, c0q);
    assert_eq!(th, c0h);

    // Cylinder axis-degenerate (rho == 0) and interior barrel/cap Hessians remain finite & symmetric.
    let (_, h_cyl_axis) = cyl.query_with_hessian([0.0, 0.1, 0.0]).unwrap();
    assert_eq!(h_cyl_axis, [[0.0; 3]; 3]);
    check_fd_hessian(&cyl, [0.16, 0.05, -0.04], "cyl interior barrel");
    check_fd_hessian(&cyl, [0.02, 0.28, -0.01], "cyl interior cap");
}

#[test]
fn subnormal_primitives_preserve_plain_query_and_fail_cleanly_on_hessian_overflow() {
    // Plain query() / signed_distance() must succeed even when 1/d overflows f64 for Hessian.
    let sub_sphere = SdfPrimitive::Sphere { radius: 1e-309 };
    let q_s = sub_sphere
        .query([1e-309, 0.0, 0.0])
        .expect("subnormal sphere query");
    assert_eq!(q_s.signed_distance, 0.0);
    assert_vec3_close(
        q_s.normal,
        [1.0, 0.0, 0.0],
        1e-12,
        "subnormal sphere normal",
    );
    assert!(sub_sphere.hessian([1e-309, 0.0, 0.0]).is_err());

    let sub_cap = SdfPrimitive::Capsule {
        a: [0.0, -1e-309, 0.0],
        b: [0.0, 1e-309, 0.0],
        radius: 1e-309,
    };
    assert!(sub_cap.query([1e-309, 0.0, 0.0]).is_ok());
    assert!(sub_cap.hessian([1e-309, 0.0, 0.0]).is_err());

    let sub_cyl = SdfPrimitive::Cylinder {
        half_height: 1e-309,
        radius: 1e-309,
    };
    assert!(sub_cyl.query([1e-309, 0.0, 0.0]).is_ok());
    assert!(sub_cyl.hessian([1e-309, 0.0, 0.0]).is_err());

    let sub_box = SdfPrimitive::Box {
        half_extents: [1e-309, 1e-309, 1e-309],
    };
    assert!(sub_box.query([2e-309, 2e-309, 0.0]).is_ok());
    assert!(sub_box.hessian([2e-309, 2e-309, 0.0]).is_err());
}

#[test]
fn offset_query_follows_rotations_and_validates_both_operands() {
    let root = SdfNode::Transform {
        translation: [0.25, 0.5, 1.0],
        rotation_xyzw: [0., 0., 1., 0.],
        child: Box::new(SdfNode::Transform {
            translation: [0.125, 0.25, 0.],
            rotation_xyzw: [0., 1., 0., 0.],
            child: Box::new(SdfNode::Primitive(SdfPrimitive::Box {
                half_extents: [0.25, 0.125, 0.25],
            })),
        }),
    };
    let sdf = root.prepare().unwrap();
    let p = [0.25, 0.5, 1.0];
    assert_eq!(
        sdf.query_with_offset(p, [0.5, -0.25, 0.0]).unwrap(),
        sdf.query([0.75, 0.25, 1.0]).unwrap()
    );
    assert!(sdf.query_with_offset([f64::NAN; 3], p).is_err());
    assert!(sdf.query_with_offset(p, [f64::INFINITY; 3]).is_err());
    assert!(sdf.query_with_offset([f64::MAX; 3], [f64::MAX; 3]).is_err());
}
