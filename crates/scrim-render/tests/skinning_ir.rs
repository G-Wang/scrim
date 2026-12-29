#![forbid(unsafe_code)]

use scrim_core::glam::{Mat4, Vec3};
use scrim_render::{
    Camera, Frame, Instance, MAX_SKIN_BONES, Material, MeshData, PreparedFrame, PreparedMesh,
    PreparedSkinStats, Primitive, SkinInfluence, SkinInfluenceData, SkinPaletteData, Vertex,
    compress_best_four, skin_vertices_into,
};

fn make_quad_mesh() -> MeshData {
    MeshData {
        vertices: vec![
            Vertex::new([-0.5, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0]),
            Vertex::new([0.5, 0.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0]),
            Vertex::new([0.5, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 1.0]),
            Vertex::new([-0.5, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0]),
        ],
        indices: vec![0, 1, 2, 0, 2, 3],
    }
}

fn identity_mat() -> [f32; 16] {
    Mat4::IDENTITY.to_cols_array()
}

fn translate_mat(t: Vec3) -> [f32; 16] {
    Mat4::from_translation(t).to_cols_array()
}

fn gram_error(w: &[f64], w_hat: &[f64], gram: &[f64]) -> f64 {
    let n = w.len();
    let mut err = 0.0_f64;
    for i in 0..n {
        let di = w[i] - w_hat[i];
        for j in 0..n {
            err += di * gram[i * n + j] * (w[j] - w_hat[j]);
        }
    }
    err
}

#[test]
fn compress_best_four_identity_gram_matches_exact_simplex_projection() {
    // 1) Duplicate joints merge before projection and produce exact normalized weights.
    let merged = compress_best_four(&[(2, 0.3), (5, 0.5), (2, 0.2)], None, 8).unwrap();
    let mut map = std::collections::BTreeMap::new();
    for (&j, &w) in merged.joints.iter().zip(&merged.weights) {
        if w > 0.0 {
            *map.entry(j).or_insert(0.0f32) += w;
        }
    }
    assert_eq!(map.len(), 2);
    assert!((map[&2] - 0.5).abs() < 1e-6);
    assert!((map[&5] - 0.5).abs() < 1e-6);

    // 2) N > 4 with G = I: exact L2 simplex projection keeps top-4 with additive shift
    // (NOT multiplicative renormalization!).
    let raw = [
        (0u16, 0.50f32),
        (1, 0.25),
        (2, 0.12),
        (3, 0.07),
        (4, 0.04),
        (5, 0.02),
    ];
    let got = compress_best_four(&raw, None, 8).unwrap();
    // Top 4 are 0..4 with sum = 0.94, missing mass = 0.06, exact Euclidean projection onto
    // the 4-simplex adds 0.06 / 4 = 0.015 to each of the 4 entries.
    assert_eq!(got.joints, [0, 1, 2, 3]);
    assert!((got.weights[0] - 0.515).abs() < 1e-5);
    assert!((got.weights[1] - 0.265).abs() < 1e-5);
    assert!((got.weights[2] - 0.135).abs() < 1e-5);
    assert!((got.weights[3] - 0.085).abs() < 1e-5);

    // 3) Huge and subnormal weight scales normalize cleanly without overflow/underflow.
    let huge = compress_best_four(
        &[(0, 1e30), (1, 1e30), (2, 1e30), (3, 1e30), (4, 1e29)],
        None,
        8,
    )
    .unwrap();
    let sum_huge: f32 = huge.weights.iter().sum();
    assert!((sum_huge - 1.0).abs() < 1e-5);

    let sub = compress_best_four(&[(3, 1e-40), (7, 3e-40)], None, 8).unwrap();
    assert_eq!(sub.joints[0], 7);
    assert_eq!(sub.joints[1], 3);
    assert!((sub.weights[0] - 0.75).abs() < 1e-5);
    assert!((sub.weights[1] - 0.25).abs() < 1e-5);
}

#[test]
fn compress_best_four_correlated_gram_beats_top4_and_enforces_nonnegativity() {
    let basis: [[f64; 3]; 6] = [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.6, 0.6, 0.5],
        [0.61, 0.59, 0.50], // near-collinear with bone 3
        [0.2, 0.8, 0.1],
    ];
    let n = 6;
    let mut gram = vec![0.0f64; n * n];
    for i in 0..n {
        for j in 0..n {
            gram[i * n + j] =
                basis[i][0] * basis[j][0] + basis[i][1] * basis[j][1] + basis[i][2] * basis[j][2];
        }
    }
    let influences = [
        (0u16, 0.30f32),
        (1, 0.22),
        (2, 0.16),
        (3, 0.12),
        (4, 0.11),
        (5, 0.09),
    ];
    let got = compress_best_four(&influences, Some(&gram), 8).unwrap();
    assert!(got.weights.iter().all(|&w| w.is_finite() && w >= 0.0));
    let sum: f32 = got.weights.iter().sum();
    assert!((sum - 1.0).abs() < 1e-5);

    let w_full: Vec<f64> = influences.iter().map(|&(_, w)| f64::from(w)).collect();
    let mut w_got = vec![0.0f64; n];
    for (&j, &w) in got.joints.iter().zip(&got.weights) {
        w_got[usize::from(j)] += f64::from(w);
    }
    let top4_sum = 0.30 + 0.22 + 0.16 + 0.12;
    let w_top4 = vec![
        0.30 / top4_sum,
        0.22 / top4_sum,
        0.16 / top4_sum,
        0.12 / top4_sum,
        0.0,
        0.0,
    ];
    let err_got = gram_error(&w_full, &w_got, &gram);
    let err_top4 = gram_error(&w_full, &w_top4, &gram);
    assert!(
        err_got <= err_top4 + 1e-9,
        "Gram-aware compression ({err_got}) must not underperform top-4 renorm ({err_top4})"
    );
    assert!(
        err_got < err_top4 * 0.5,
        "expected Gram-aware compression ({err_got}) to substantially beat top-4 renorm ({err_top4})"
    );

    // Scale invariance: scaling G by 1e-18 or 1e+18 must produce identical joints & weights.
    let gram_tiny: Vec<f64> = gram.iter().map(|&g| g * 1e-18).collect();
    let gram_huge: Vec<f64> = gram.iter().map(|&g| g * 1e18).collect();
    let got_tiny = compress_best_four(&influences, Some(&gram_tiny), 8).unwrap();
    let got_huge = compress_best_four(&influences, Some(&gram_huge), 8).unwrap();
    assert_eq!(got.joints, got_tiny.joints);
    assert_eq!(got.joints, got_huge.joints);
    for l in 0..4 {
        assert!((got.weights[l] - got_tiny.weights[l]).abs() < 1e-5);
        assert!((got.weights[l] - got_huge.weights[l]).abs() < 1e-5);
    }

    // Active-set boundary test: force unconstrained KKT solution onto a lower-dimensional face.
    let boundary_basis: [[f64; 2]; 5] = [
        [1.0, 0.0],
        [0.0, 1.0],
        [10.0, 10.0],
        [-5.0, 1.0],
        [1.0, -5.0],
    ];
    let mut g2 = vec![0.0f64; 25];
    for i in 0..5 {
        for j in 0..5 {
            g2[i * 5 + j] = boundary_basis[i][0] * boundary_basis[j][0]
                + boundary_basis[i][1] * boundary_basis[j][1];
        }
    }
    let inf2 = [(0u16, 0.35), (1, 0.30), (2, 0.15), (3, 0.10), (4, 0.10)];
    let res2 = compress_best_four(&inf2, Some(&g2), 8).unwrap();
    assert!(res2.weights.iter().all(|&w| w.is_finite() && w >= 0.0));
    assert!((res2.weights.iter().sum::<f32>() - 1.0).abs() < 1e-5);

    // Zero, subnormal (1e-315), and near-f64::MAX (1e305) Gram matrices stay finite & deterministic.
    let zero_gram = vec![0.0f64; n * n];
    let fallback = compress_best_four(&influences, Some(&zero_gram), 8).unwrap();
    assert_eq!(fallback.joints, [0, 1, 2, 3]);
    assert!((fallback.weights[0] as f64 - w_top4[0]).abs() < 1e-5);

    let subnormal_gram: Vec<f64> = gram.iter().map(|&g| g * 1e-315).collect();
    let sub_res = compress_best_four(&influences, Some(&subnormal_gram), 8).unwrap();
    assert_eq!(sub_res.joints, fallback.joints);

    let huge_gram: Vec<f64> = gram.iter().map(|&g| g * 1e305).collect();
    let huge_res = compress_best_four(&influences, Some(&huge_gram), 8).unwrap();
    assert_eq!(huge_res.joints, got.joints);
}

#[test]
fn compress_best_four_rejects_invalid_inputs() {
    let assert_e_render = |res: Result<SkinInfluence, scrim_core::Error>, label: &str| {
        let err = res.expect_err(label);
        assert_eq!(err.code, "E-RENDER", "{label}: {err}");
    };
    assert_e_render(compress_best_four(&[], None, 4), "empty");
    assert_e_render(compress_best_four(&[(0, 1.0)], None, 0), "zero palette");
    assert_e_render(
        compress_best_four(&[(0, 1.0)], None, MAX_SKIN_BONES + 1),
        "oversized palette",
    );
    assert_e_render(compress_best_four(&[(4, 1.0)], None, 4), "oob joint");
    assert_e_render(compress_best_four(&[(0, -0.1)], None, 4), "negative weight");
    assert_e_render(compress_best_four(&[(0, f32::NAN)], None, 4), "nan weight");
    assert_e_render(
        compress_best_four(&[(0, f32::INFINITY)], None, 4),
        "inf weight",
    );
    assert_e_render(
        compress_best_four(&[(0, 0.0), (1, 0.0)], None, 4),
        "all zero weights",
    );
    assert_e_render(
        compress_best_four(&[(0, 0.5), (1, 0.5)], Some(&[1.0, 0.0, 0.0]), 4),
        "wrong gram len",
    );
    assert_e_render(
        compress_best_four(&[(0, 0.5), (1, 0.5)], Some(&[1.0, 0.5, 0.0, 1.0]), 4),
        "asymmetric gram",
    );
    assert_e_render(
        compress_best_four(&[(0, 0.5), (1, 0.5)], Some(&[-1.0, 0.0, 0.0, 1.0]), 4),
        "negative diag gram",
    );
    assert_e_render(
        compress_best_four(
            &[(0, 0.5), (1, 0.5)],
            Some(&[1.0, f64::NAN, f64::NAN, 1.0]),
            4,
        ),
        "nan gram",
    );
    assert_e_render(
        compress_best_four(&[(0, 0.5), (0, 0.5)], Some(&[1.0, 0.0, 0.0, 1.0]), 4),
        "duplicate joint with gram",
    );
}

#[test]
fn frame_skin_ir_json_roundtrip_and_gated_ir_hash() {
    // Unskinned frame omits all skin fields in JSON and keeps exact pre-PR3 hash behavior.
    let mut base = Frame::default();
    base.instances.push(Instance::new(
        1,
        "box",
        Primitive::cube(0.5, 0.5, 0.5),
        Vec3::ZERO,
        Material::default(),
    ));
    let base_json = serde_json::to_string(&base).unwrap();
    assert!(!base_json.contains("skin_palettes"));
    assert!(!base_json.contains("skin_influences"));
    assert!(!base_json.contains("skin_palette"));
    let base_hash = base.ir_hash().unwrap();

    // Registering a skinned custom mesh + palette round-trips through JSON identically
    // and changes ir_hash() on every skin field mutation.
    let mesh = make_quad_mesh();
    let inf = SkinInfluenceData::new(vec![
        SkinInfluence::rigid(0),
        SkinInfluence::rigid(0),
        SkinInfluence::from_two(0, 0.5, 1, 0.5).unwrap(),
        SkinInfluence::rigid(1),
    ])
    .unwrap();
    let pal_a = SkinPaletteData::new(vec![
        identity_mat(),
        translate_mat(Vec3::new(0.0, 1.0, 0.0)),
    ])
    .unwrap();
    let pal_b = SkinPaletteData::new(vec![
        identity_mat(),
        translate_mat(Vec3::new(0.0, 2.0, 0.0)),
    ])
    .unwrap();

    let mut skinned = base.clone();
    skinned.custom_meshes.insert("quad".into(), mesh);
    skinned.skin_influences.insert("quad".into(), inf);
    skinned.skin_palettes.insert(1, pal_a);
    skinned.instances.push(
        Instance::new(
            2,
            "rig",
            Primitive::Custom("quad".into()),
            Vec3::ZERO,
            Material::default(),
        )
        .with_skin_palette(1),
    );
    let skinned_hash = skinned.ir_hash().unwrap();
    assert_ne!(skinned_hash, base_hash);

    let json = serde_json::to_string(&skinned).unwrap();
    let decoded: Frame = serde_json::from_str(&json).unwrap();
    assert_eq!(decoded.ir_hash().unwrap(), skinned_hash);
    assert_eq!(decoded.instances[1].skin_palette, Some(1));

    // Mutating palette content changes ir_hash().
    let mut skinned_b = skinned.clone();
    skinned_b.skin_palettes.insert(1, pal_b);
    assert_ne!(skinned_b.ir_hash().unwrap(), skinned_hash);

    // Serde rejects unknown fields and duplicate keys.
    assert!(
        serde_json::from_str::<SkinPaletteData>(r#"{"matrices":[],"extra":1}"#).is_err(),
        "SkinPaletteData must deny_unknown_fields"
    );
    assert!(
        serde_json::from_str::<SkinInfluenceData>(r#"{"influences":[],"extra":1}"#).is_err(),
        "SkinInfluenceData must deny_unknown_fields"
    );
    let dup_pal = r#"{"skin_palettes":{"1":{"matrices":[[1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1]]},"1":{"matrices":[[1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1]]}}}"#;
    assert!(
        serde_json::from_str::<Frame>(dup_pal).is_err(),
        "duplicate skin_palettes keys must be rejected"
    );
}

#[test]
fn frame_skin_validation_rejects_invalid_combinations() {
    fn rejects_both(f: &Frame) {
        let err = f.validate().unwrap_err();
        assert_eq!(err.code, "E-RENDER");
        let prepared = PreparedFrame::prepare(f).unwrap_err();
        assert_eq!((prepared.code, prepared.message), (err.code, err.message));
    }
    let mesh = make_quad_mesh();
    let inf_ok = SkinInfluenceData::new(vec![SkinInfluence::rigid(0); 4]).unwrap();
    let pal_1 = SkinPaletteData::new(vec![identity_mat()]).unwrap();

    // 1) skin_palette on procedural primitive.
    let mut f = Frame::default();
    f.skin_palettes.insert(1, pal_1.clone());
    f.instances.push(
        Instance::new(
            1,
            "bad_prim",
            Primitive::cube(0.5, 0.5, 0.5),
            Vec3::ZERO,
            Material::default(),
        )
        .with_skin_palette(1),
    );
    rejects_both(&f);

    // 2) Missing skin_palette key.
    let mut f = Frame::default();
    f.custom_meshes.insert("q".into(), mesh.clone());
    f.skin_influences.insert("q".into(), inf_ok.clone());
    f.instances.push(
        Instance::new(
            2,
            "missing_pal",
            Primitive::Custom("q".into()),
            Vec3::ZERO,
            Material::default(),
        )
        .with_skin_palette(99),
    );
    rejects_both(&f);

    // 3) Missing skin_influences for skinned custom mesh.
    let mut f = Frame::default();
    f.custom_meshes.insert("q".into(), mesh.clone());
    f.skin_palettes.insert(1, pal_1.clone());
    f.instances.push(
        Instance::new(
            3,
            "missing_inf",
            Primitive::Custom("q".into()),
            Vec3::ZERO,
            Material::default(),
        )
        .with_skin_palette(1),
    );
    rejects_both(&f);

    // 4) Influence vertex count mismatch.
    let mut f = Frame::default();
    f.custom_meshes.insert("q".into(), mesh.clone());
    f.skin_influences.insert(
        "q".into(),
        SkinInfluenceData::new(vec![SkinInfluence::rigid(0); 3]).unwrap(),
    );
    f.skin_palettes.insert(1, pal_1.clone());
    f.instances.push(
        Instance::new(
            4,
            "len_mismatch",
            Primitive::Custom("q".into()),
            Vec3::ZERO,
            Material::default(),
        )
        .with_skin_palette(1),
    );
    rejects_both(&f);

    // 5) Joint index out of palette bounds.
    let mut f = Frame::default();
    f.custom_meshes.insert("q".into(), mesh.clone());
    f.skin_influences.insert(
        "q".into(),
        SkinInfluenceData::new(vec![SkinInfluence::rigid(2); 4]).unwrap(),
    );
    f.skin_palettes.insert(1, pal_1);
    f.instances.push(
        Instance::new(
            5,
            "oob_joint",
            Primitive::Custom("q".into()),
            Vec3::ZERO,
            Material::default(),
        )
        .with_skin_palette(1),
    );
    rejects_both(&f);

    // 6) Two individually valid rotation matrices (0 deg and 180 deg around Z) whose 50/50
    // blend collapses the XY linear part to zero determinant -> rejected at Frame::validate().
    let rot_180_z = Mat4::from_quat(scrim_math::spatial::quat_from_rotation_z(
        std::f32::consts::PI,
    ))
    .to_cols_array();
    let pal_cancel = SkinPaletteData::new(vec![identity_mat(), rot_180_z]).unwrap();
    let inf_half =
        SkinInfluenceData::new(vec![SkinInfluence::from_two(0, 0.5, 1, 0.5).unwrap(); 4]).unwrap();
    let mut f = Frame::default();
    f.custom_meshes.insert("q".into(), mesh);
    f.skin_influences.insert("q".into(), inf_half);
    f.skin_palettes.insert(1, pal_cancel);
    f.instances.push(
        Instance::new(
            6,
            "collapsed_blend",
            Primitive::Custom("q".into()),
            Vec3::ZERO,
            Material::default(),
        )
        .with_skin_palette(1),
    );
    rejects_both(&f);
}

#[test]
fn deformed_aabb_projection_and_inspect_json_per_palette() {
    let mesh = make_quad_mesh();
    let inf = SkinInfluenceData::new(vec![SkinInfluence::rigid(0); 4]).unwrap();
    let pal_left = SkinPaletteData::new(vec![translate_mat(Vec3::new(-4.0, 0.0, 0.0))]).unwrap();
    let pal_right = SkinPaletteData::new(vec![translate_mat(Vec3::new(4.0, 0.0, 0.0))]).unwrap();

    let mut frame = Frame {
        camera: Camera {
            eye: Vec3::new(0.0, 0.5, 12.0),
            target: Vec3::new(0.0, 0.5, 0.0),
            up: Vec3::Y,
            fov_y_deg: 50.0,
            near: 0.1,
            far: 100.0,
        },
        ..Default::default()
    };
    frame.custom_meshes.insert("quad".into(), mesh.clone());
    frame.skin_influences.insert("quad".into(), inf.clone());
    frame.skin_palettes.insert(10, pal_left.clone());
    frame.skin_palettes.insert(20, pal_right.clone());
    frame.instances.push(
        Instance::new(
            1,
            "left_rig",
            Primitive::Custom("quad".into()),
            Vec3::ZERO,
            Material::default(),
        )
        .with_skin_palette(10),
    );
    frame.instances.push(
        Instance::new(
            2,
            "right_rig",
            Primitive::Custom("quad".into()),
            Vec3::ZERO,
            Material::default(),
        )
        .with_skin_palette(20),
    );
    frame.validate().unwrap();

    // Compare deformed AABBs against CPU skin_vertices_into ground truth.
    let mut cpu_left = vec![Vertex::new([0.0; 3], [0.0, 0.0, 1.0], [0.0; 2]); 4];
    skin_vertices_into(
        &mesh.vertices,
        inf.influences(),
        pal_left.matrices(),
        &mut cpu_left,
    )
    .unwrap();
    let aabb_left = frame.instance_world_aabb(&frame.instances[0]).unwrap();
    let aabb_right = frame.instance_world_aabb(&frame.instances[1]).unwrap();
    assert!((aabb_left.min.x - (-4.5)).abs() < 1e-5);
    assert!((aabb_left.max.x - (-3.5)).abs() < 1e-5);
    assert!((aabb_right.min.x - 3.5).abs() < 1e-5);
    assert!((aabb_right.max.x - 4.5).abs() < 1e-5);

    // Projected screen boxes must reflect the deformed poses (left_rig on left half, right_rig on right half).
    let projected = frame.project_instances(640, 360).unwrap();
    assert_eq!(projected.len(), 2);
    let left_box = projected[0].screen_bbox.expect("left visible");
    let right_box = projected[1].screen_bbox.expect("right visible");
    assert!(
        left_box[2] < 320.0,
        "left_rig should project left of center: {left_box:?}"
    );
    assert!(
        right_box[0] > 320.0,
        "right_rig should project right of center: {right_box:?}"
    );

    // Inspect JSON reports skin registries and per-instance skin_palette keys.
    let inspect = frame.to_inspect_json(640, 360).unwrap();
    assert_eq!(inspect["skin_palette_count"], 2);
    assert_eq!(inspect["skin_influence_count"], 1);
    assert_eq!(inspect["instances"][0]["skin_palette"], 10);
    assert_eq!(inspect["instances"][1]["skin_palette"], 20);
}

#[test]
fn compress_best_four_rejects_indefinite_symmetric_gram_matrices() {
    // 1) 2x2 pairwise indefinite [[1, 2], [2, 1]] (n <= 4 path must still reject!).
    let err2 = compress_best_four(&[(0, 0.5), (1, 0.5)], Some(&[1.0, 2.0, 2.0, 1.0]), 4)
        .expect_err("2x2 indefinite Gram must be rejected");
    assert_eq!(err2.code, "E-RENDER");

    // 2) 6x6 block-diagonal indefinite counterexample: 3 blocks of [[1, 2], [2, 1]].
    let mut g6 = vec![0.0_f64; 36];
    for blk in 0..3 {
        let i = blk * 2;
        g6[i * 6 + i] = 1.0;
        g6[(i + 1) * 6 + (i + 1)] = 1.0;
        g6[i * 6 + (i + 1)] = 2.0;
        g6[(i + 1) * 6 + i] = 2.0;
    }
    let inf6 = [
        (0u16, 1.0 / 6.0),
        (1, 1.0 / 6.0),
        (2, 1.0 / 6.0),
        (3, 1.0 / 6.0),
        (4, 1.0 / 6.0),
        (5, 1.0 / 6.0),
    ];
    let err6 = compress_best_four(&inf6, Some(&g6), 8)
        .expect_err("6x6 block-diagonal indefinite Gram must be rejected");
    assert_eq!(err6.code, "E-RENDER");

    // 3) 3x3 higher-order indefinite: all 2x2 principal minors are positive (1 - 0.64 = 0.36 > 0),
    //    but det = 1 + 2*(0.8)*(0.8)*(-0.8) - 3*0.64 = -1.944 < 0!
    let g3 = [1.0, 0.8, 0.8, 0.8, 1.0, -0.8, 0.8, -0.8, 1.0];
    let err3 = compress_best_four(&[(0, 0.4), (1, 0.3), (2, 0.3)], Some(&g3), 4)
        .expect_err("3x3 higher-order indefinite Gram must be rejected");
    assert_eq!(err3.code, "E-RENDER");

    // 4) Embedded 3x3 higher-order indefinite inside 5x5 matrix (n > 4 path).
    let mut g5 = vec![0.0_f64; 25];
    for r in 0..3 {
        for c in 0..3 {
            g5[r * 5 + c] = g3[r * 3 + c];
        }
    }
    g5[3 * 5 + 3] = 1.0;
    g5[4 * 5 + 4] = 1.0;
    let err5 = compress_best_four(
        &[(0, 0.25), (1, 0.25), (2, 0.2), (3, 0.15), (4, 0.15)],
        Some(&g5),
        8,
    )
    .expect_err("5x5 embedded indefinite Gram must be rejected");
    assert_eq!(err5.code, "E-RENDER");
}

#[test]
fn skin_ir_dos_caps_orphan_validation_and_ir_hash_completeness() {
    // 1) Duplicate skin_influences keys in JSON rejected.
    let dup_inf = r#"{"skin_influences":{"m":{"influences":[{"joints":[0,0,0,0],"weights":[1,0,0,0]}]},"m":{"influences":[{"joints":[0,0,0,0],"weights":[1,0,0,0]}]}}}"#;
    assert!(
        serde_json::from_str::<Frame>(dup_inf).is_err(),
        "duplicate skin_influences keys must be rejected"
    );

    // 2) bounded_skin_matrices rejects 257 matrices (> MAX_SKIN_BONES).
    let id_json = "[1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1]";
    let mats_257 = vec![id_json; MAX_SKIN_BONES + 1].join(",");
    let pal_257_json = format!(r#"{{"matrices":[{mats_257}]}}"#);
    assert!(
        serde_json::from_str::<SkinPaletteData>(&pal_257_json).is_err(),
        "257 skin matrices must be rejected during deserialization"
    );

    // 3) bounded_skin_palettes rejects 257 palettes (> MAX_SKIN_PALETTES) AND 16_385 matrices (> MAX_FRAME_SKIN_MATRICES).
    let entries_257: Vec<String> = (0..257)
        .map(|k| format!(r#""{k}":{{"matrices":[{id_json}]}}"#))
        .collect();
    let frame_257_pals = format!(r#"{{"skin_palettes":{{{}}}}}"#, entries_257.join(","));
    assert!(
        serde_json::from_str::<Frame>(&frame_257_pals).is_err(),
        "257 skin_palettes entries must be rejected"
    );
    let mats_256 = vec![id_json; MAX_SKIN_BONES].join(",");
    // 64 palettes * 256 = 16_384 (max); adding 65th palette with 1 matrix = 16_385 -> rejected!
    let mut entries_cap: Vec<String> = (0..64)
        .map(|k| format!(r#""{k}":{{"matrices":[{mats_256}]}}"#))
        .collect();
    entries_cap.push(format!(r#""64":{{"matrices":[{id_json}]}}"#));
    let frame_over_mats = format!(r#"{{"skin_palettes":{{{}}}}}"#, entries_cap.join(","));
    assert!(
        serde_json::from_str::<Frame>(&frame_over_mats).is_err(),
        "16_385 total matrices across skin_palettes must be rejected"
    );

    // 4) Unreferenced skin_influences without matching custom_meshes OR with length mismatch rejected.
    let mut f_orphan = Frame::default();
    f_orphan.skin_influences.insert(
        "missing_mesh".into(),
        SkinInfluenceData::new(vec![SkinInfluence::rigid(0); 4]).unwrap(),
    );
    assert_eq!(f_orphan.validate().unwrap_err().code, "E-RENDER");

    let mut f_unreferenced_mismatch = Frame::default();
    f_unreferenced_mismatch
        .custom_meshes
        .insert("q".into(), make_quad_mesh());
    f_unreferenced_mismatch.skin_influences.insert(
        "q".into(),
        SkinInfluenceData::new(vec![SkinInfluence::rigid(0); 2]).unwrap(),
    );
    assert_eq!(
        f_unreferenced_mismatch.validate().unwrap_err().code,
        "E-RENDER"
    );

    // 5) Frame::instance_world_aabb directly rejects skin_palette on a procedural primitive.
    let mut f_prim = Frame::default();
    f_prim
        .skin_palettes
        .insert(1, SkinPaletteData::new(vec![identity_mat()]).unwrap());
    let prim_inst = Instance::new(
        1,
        "bad_cube",
        Primitive::cube(0.5, 0.5, 0.5),
        Vec3::ZERO,
        Material::default(),
    )
    .with_skin_palette(1);
    assert_eq!(
        f_prim.instance_world_aabb(&prim_inst).unwrap_err().code,
        "E-RENDER"
    );

    // 6) ir_hash() sensitivity to unreferenced registries, skin_influences-only edits,
    //    instance palette swaps, and -0.0 vs +0.0 canonicalization.
    let mut f = Frame::default();
    f.custom_meshes.insert("q".into(), make_quad_mesh());
    let h_empty = f.ir_hash().unwrap();

    // Unreferenced palette changes ir_hash().
    let mut f_unreg_pal = f.clone();
    f_unreg_pal
        .skin_palettes
        .insert(1, SkinPaletteData::new(vec![identity_mat()]).unwrap());
    let h_unreg_pal = f_unreg_pal.ir_hash().unwrap();
    assert_ne!(h_unreg_pal, h_empty);

    // Unreferenced influence stream changes ir_hash(), and mutating influences alone changes ir_hash().
    let mut f_inf_a = f_unreg_pal.clone();
    f_inf_a.skin_influences.insert(
        "q".into(),
        SkinInfluenceData::new(vec![SkinInfluence::rigid(0); 4]).unwrap(),
    );
    let h_inf_a = f_inf_a.ir_hash().unwrap();
    assert_ne!(h_inf_a, h_unreg_pal);

    let mut f_inf_b = f_inf_a.clone();
    f_inf_b.skin_influences.insert(
        "q".into(),
        SkinInfluenceData::new(vec![
            SkinInfluence::rigid(0),
            SkinInfluence::rigid(0),
            SkinInfluence::rigid(0),
            SkinInfluence::from_two(0, 0.9, 1, 0.1).unwrap(),
        ])
        .unwrap(),
    );
    assert_ne!(f_inf_b.ir_hash().unwrap(), h_inf_a);

    // Instance palette key swap changes ir_hash().
    let mut f_swap = f_inf_a.clone();
    f_swap
        .skin_palettes
        .insert(2, SkinPaletteData::new(vec![identity_mat()]).unwrap());
    f_swap.instances.push(
        Instance::new(
            1,
            "r",
            Primitive::Custom("q".into()),
            Vec3::ZERO,
            Material::default(),
        )
        .with_skin_palette(1),
    );
    let h_swap_1 = f_swap.ir_hash().unwrap();
    f_swap.instances[0].skin_palette = Some(2);
    assert_ne!(f_swap.ir_hash().unwrap(), h_swap_1);

    // -0.0 vs +0.0 canonicalization inside SkinPaletteData and SkinInfluenceData.
    let mut neg_zero_mat = identity_mat();
    neg_zero_mat[12] = -0.0;
    let pal_pos = SkinPaletteData::new(vec![identity_mat()]).unwrap();
    let pal_neg = SkinPaletteData::new(vec![neg_zero_mat]).unwrap();
    assert_eq!(pal_pos.content_hash(), pal_neg.content_hash());

    let inf_pos = SkinInfluenceData::new(vec![
        SkinInfluence {
            joints: [0, 0, 0, 0],
            weights: [1.0, 0.0, 0.0, 0.0],
        };
        4
    ])
    .unwrap();
    let inf_neg = SkinInfluenceData::new(vec![
        SkinInfluence {
            joints: [0, 0, 0, 0],
            weights: [1.0, -0.0, -0.0, -0.0],
        };
        4
    ])
    .unwrap();
    assert_eq!(inf_pos.content_hash(), inf_neg.content_hash());

    let mut f_pos = Frame::default();
    f_pos.custom_meshes.insert("q".into(), make_quad_mesh());
    f_pos.skin_palettes.insert(1, pal_pos);
    f_pos.skin_influences.insert("q".into(), inf_pos);
    let mut f_neg = Frame::default();
    f_neg.custom_meshes.insert("q".into(), make_quad_mesh());
    f_neg.skin_palettes.insert(1, pal_neg);
    f_neg.skin_influences.insert("q".into(), inf_neg);
    assert_eq!(f_pos.ir_hash().unwrap(), f_neg.ir_hash().unwrap());
}

#[test]
fn prepared_mesh_skin_stats_parity_and_negative_guards() {
    let n = 12u32;
    let mut vertices = Vec::with_capacity((n * n) as usize);
    let mut indices = Vec::with_capacity(((n - 1) * (n - 1) * 6) as usize);
    let mut uniform_infs = Vec::with_capacity((n * n) as usize);
    let mut smooth_infs = Vec::with_capacity((n * n) as usize);
    for j in 0..n {
        for i in 0..n {
            let u = i as f32 / (n - 1) as f32;
            let v = j as f32 / (n - 1) as f32;
            vertices.push(Vertex::new([u, v, 0.0], [0.0, 0.0, 1.0], [u, v]));
            if i + 1 < n && j + 1 < n {
                let k = j * n + i;
                indices.extend([k, k + 1, k + n, k + n, k + 1, k + n + 1]);
            }
            uniform_infs.push(SkinInfluence::from_two(0, 0.25, 1, 0.75).unwrap());
            smooth_infs.push(
                SkinInfluence::try_normalized(
                    [0, 1, 2, 3],
                    [
                        (1.0 - u) * (1.0 - v) + 0.05,
                        u * (1.0 - v) + 0.05,
                        (1.0 - u) * v + 0.05,
                        u * v + 0.05,
                    ],
                )
                .unwrap(),
            );
        }
    }
    let mesh = MeshData { vertices, indices };
    let vcount = mesh.vertices.len() as u64;
    let prepared_mesh = PreparedMesh::new(mesh.clone()).unwrap();

    let uniform_stream = SkinInfluenceData::new(uniform_infs).unwrap();
    let smooth_stream = SkinInfluenceData::new(smooth_infs).unwrap();
    assert_eq!(uniform_stream.max_referenced_joint(), 1);
    assert_eq!(smooth_stream.max_referenced_joint(), 3);

    // Zero-weight lane still contributes to max_referenced_joint().
    let sparse_stream = SkinInfluenceData::new(vec![
        SkinInfluence {
            joints: [0, 9, 0, 0],
            weights: [1.0, 0.0, 0.0, 0.0],
        };
        mesh.vertices.len()
    ])
    .unwrap();
    assert_eq!(sparse_stream.max_referenced_joint(), 9);

    let make_palette = |p: u64| -> SkinPaletteData {
        let mut mats = Vec::new();
        for b in 0..4usize {
            let q = scrim_math::spatial::quat_from_rotation_z(0.05 * p as f32 + 0.02 * b as f32);
            let tr = Vec3::new(0.0, 0.1 * p as f32 + 0.01 * b as f32, 0.0);
            mats.push(Mat4::from_rotation_translation(q, tr).to_cols_array());
        }
        SkinPaletteData::new(mats).unwrap()
    };

    // 1) Shared-key control (8 actors, 1 palette): exactly 1 posed pair, 1 blend on uniform weights.
    let mut f_shared = Frame::default();
    f_shared
        .prepared_meshes
        .insert("g".into(), prepared_mesh.clone());
    f_shared
        .skin_influences
        .insert("g".into(), uniform_stream.clone());
    f_shared.skin_palettes.insert(1, make_palette(1));
    for i in 0..8u64 {
        f_shared.instances.push(
            Instance::new(
                1 + i,
                "actor",
                Primitive::Custom("g".into()),
                Vec3::X * i as f32,
                Material::default(),
            )
            .with_skin_palette(1),
        );
    }
    let p_shared = PreparedFrame::prepare(&f_shared).unwrap();
    assert_eq!(
        p_shared.skin_stats(),
        PreparedSkinStats {
            distinct_posed_pairs: 1,
            skinned_instances: 8,
            posed_vertices_walked: vcount,
            influence_blends_computed: 1,
            normal_cofactor_fallbacks: 0,
        }
    );

    // 2) Distinct palettes (8 actors, 4 distinct smooth palettes) vs raw custom_meshes parity.
    let mut f_prep = Frame::default();
    f_prep
        .prepared_meshes
        .insert("g".into(), prepared_mesh.clone());
    f_prep
        .skin_influences
        .insert("g".into(), smooth_stream.clone());
    let mut f_raw = Frame::default();
    f_raw.custom_meshes.insert("g".into(), mesh.clone());
    f_raw
        .skin_influences
        .insert("g".into(), smooth_stream.clone());
    for p in 1..=4u64 {
        let pal = make_palette(p);
        f_prep.skin_palettes.insert(p, pal.clone());
        f_raw.skin_palettes.insert(p, pal);
    }
    for i in 0..8u64 {
        let inst = Instance::new(
            1 + i,
            "actor",
            Primitive::Custom("g".into()),
            Vec3::X * i as f32,
            Material::default(),
        )
        .with_skin_palette(i % 4 + 1);
        f_prep.instances.push(inst.clone());
        f_raw.instances.push(inst);
    }
    let p_prep = PreparedFrame::prepare(&f_prep).unwrap();
    let p_raw = PreparedFrame::prepare(&f_raw).unwrap();
    assert_eq!(p_prep.ir_hash(), f_prep.ir_hash().unwrap());
    assert_eq!(p_raw.ir_hash(), f_raw.ir_hash().unwrap());
    assert_eq!(p_prep.scene_aabb().unwrap(), p_raw.scene_aabb().unwrap());
    assert_eq!(
        p_prep.project_instances(640, 360).unwrap(),
        p_raw.project_instances(640, 360).unwrap()
    );
    assert_eq!(
        p_prep.skin_stats(),
        PreparedSkinStats {
            distinct_posed_pairs: 4,
            skinned_instances: 8,
            posed_vertices_walked: 4 * vcount,
            influence_blends_computed: 4 * vcount,
            normal_cofactor_fallbacks: 0,
        }
    );
    assert_eq!(p_raw.skin_stats(), p_prep.skin_stats());

    // 3) Unskinned PreparedMesh reports zero skin stats.
    let mut f_rigid = Frame::default();
    f_rigid
        .prepared_meshes
        .insert("g".into(), prepared_mesh.clone());
    f_rigid.instances.push(Instance::new(
        1,
        "static",
        Primitive::Custom("g".into()),
        Vec3::ZERO,
        Material::default(),
    ));
    assert_eq!(
        PreparedFrame::prepare(&f_rigid).unwrap().skin_stats(),
        PreparedSkinStats::default()
    );

    // 4) Short replacement palette rejected with exact joint diagnostic on PreparedMesh.
    let mut f_short = f_shared.clone();
    f_short
        .skin_palettes
        .insert(1, SkinPaletteData::new(vec![identity_mat()]).unwrap());
    let err = PreparedFrame::prepare(&f_short).unwrap_err();
    assert_eq!(err.code, "E-RENDER");
    assert!(
        err.message
            .contains("skin influence[0] lane 1 joint 1 outside palette length 1"),
        "unexpected short-palette diagnostic: {}",
        err.message
    );

    // 5) Direct unvalidated Frame::instance_world_aabb on raw custom_meshes STILL rejects bad bind vertex.
    let mut bad_mesh = make_quad_mesh();
    bad_mesh.vertices[2].uv[0] = f32::NAN;
    let mut f_bad_raw = Frame::default();
    f_bad_raw.custom_meshes.insert("bad".into(), bad_mesh);
    f_bad_raw.skin_influences.insert(
        "bad".into(),
        SkinInfluenceData::new(vec![SkinInfluence::rigid(0); 4]).unwrap(),
    );
    f_bad_raw
        .skin_palettes
        .insert(1, SkinPaletteData::new(vec![identity_mat()]).unwrap());
    let inst = Instance::new(
        1,
        "bad",
        Primitive::Custom("bad".into()),
        Vec3::ZERO,
        Material::default(),
    )
    .with_skin_palette(1);
    let err = f_bad_raw.instance_world_aabb(&inst).unwrap_err();
    assert_eq!(err.code, "E-RENDER");
    assert!(
        err.message.contains("invalid skin bind vertex[2]"),
        "unexpected raw unvalidated bind error: {}",
        err.message
    );

    // 6) Extreme valid shear triggers non-zero normal_cofactor_fallbacks telemetry.
    let x_quad = MeshData {
        vertices: vec![
            Vertex::new([-0.5, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0]),
            Vertex::new([0.5, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0]),
            Vertex::new([0.5, 1.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0]),
            Vertex::new([-0.5, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0]),
        ],
        indices: vec![0, 1, 2, 0, 2, 3],
    };
    let mut f_shear = Frame::default();
    f_shear
        .prepared_meshes
        .insert("sx".into(), PreparedMesh::new(x_quad).unwrap());
    f_shear.skin_influences.insert(
        "sx".into(),
        SkinInfluenceData::new(vec![SkinInfluence::rigid(0); 4]).unwrap(),
    );
    f_shear.skin_palettes.insert(
        1,
        SkinPaletteData::new(vec![
            Mat4::from_scale(Vec3::new(1e-7, 1e-7, 1e3)).to_cols_array(),
        ])
        .unwrap(),
    );
    f_shear.instances.push(
        Instance::new(
            1,
            "sheared",
            Primitive::Custom("sx".into()),
            Vec3::ZERO,
            Material::default(),
        )
        .with_skin_palette(1),
    );
    let p_shear = PreparedFrame::prepare(&f_shear).unwrap();
    assert_eq!(p_shear.skin_stats().normal_cofactor_fallbacks, 4);

    // 7) Mixed frame combining prepared_meshes + custom_meshes + unused palette + interleaved duplicate pairs.
    let mut f_mixed = Frame::default();
    f_mixed.prepared_meshes.insert("prep".into(), prepared_mesh);
    f_mixed.custom_meshes.insert("raw".into(), make_quad_mesh());
    f_mixed
        .skin_influences
        .insert("prep".into(), uniform_stream);
    f_mixed.skin_influences.insert(
        "raw".into(),
        SkinInfluenceData::new(vec![SkinInfluence::rigid(0); 4]).unwrap(),
    );
    f_mixed.skin_palettes.insert(1, make_palette(1));
    f_mixed.skin_palettes.insert(2, make_palette(2));
    f_mixed.skin_palettes.insert(99, make_palette(3)); // unused palette must not inflate stats
    for (idx, (mesh_name, pal_key)) in [
        ("prep", Some(1)),
        ("raw", Some(1)),
        ("prep", Some(2)),
        ("prep", Some(1)), // duplicate pair
        ("raw", None),     // unskinned
        ("raw", Some(1)),  // duplicate pair
    ]
    .into_iter()
    .enumerate()
    {
        let mut inst = Instance::new(
            1 + idx as u64,
            "mix",
            Primitive::Custom(mesh_name.into()),
            Vec3::X * idx as f32,
            Material::default(),
        );
        inst.skin_palette = pal_key;
        f_mixed.instances.push(inst);
    }
    let p_mixed = PreparedFrame::prepare(&f_mixed).unwrap();
    assert_eq!(
        p_mixed.skin_stats(),
        PreparedSkinStats {
            distinct_posed_pairs: 3, // ("prep",1), ("raw",1), ("prep",2)
            skinned_instances: 5,
            posed_vertices_walked: 2 * vcount + 4,
            influence_blends_computed: 3, // 1 blend per pair (uniform/rigid)
            normal_cofactor_fallbacks: 0,
        }
    );
}
