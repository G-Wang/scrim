//! The upload format remains usable without the GPU or the animation crate.
#![forbid(unsafe_code)]
use scrim_core::{Error, glam::Vec3};
use scrim_render::{
    LoftOptions, LoftSection, LoftVMode, LoftVertexRole::*, LoftVertexSource, MAX_SKIN_BONES,
    MAX_VERTICES_PER_MESH, SkinInfluence as Weight, Vertex, build_loft, build_loft_with_provenance,
    skin_vertices_into, validate_skin_influences, validate_skin_palette,
};

const I: [f32; 16] = [
    1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1.,
];
// +90 degrees about Z, pivot (0,1,0).
const BEND: [f32; 16] = [
    0., 1., 0., 0., -1., 0., 0., 0., 0., 0., 1., 0., 1., 1., 0., 1.,
];
fn sleeve() -> [[Vec3; 4]; 3] {
    [(0., 0.3), (1., 0.3), (2.5, 0.13)]
        .map(|(y, r)| [Vec3::X, -Vec3::Z, -Vec3::X, Vec3::Z].map(|p| p * r + Vec3::Y * y))
}
fn bytes(v: &[Vertex]) -> &[u8] {
    bytemuck::cast_slice(v)
}

#[test]
fn metadata_follows_every_vertex_without_changing_geometry() {
    let rings = sleeve();
    for mask in 0..32 {
        let mut rows = rings.each_ref().map(|positions| LoftSection {
            positions,
            hard_edge: false,
        });
        rows[1].hard_edge = mask & 1 != 0;
        let options = LoftOptions {
            cap_start: mask & 2 != 0,
            cap_end: mask & 4 != 0,
            flip_winding: mask & 8 != 0,
            v_mode: if mask & 16 != 0 {
                LoftVMode::ArcLength
            } else {
                LoftVMode::Uniform
            },
            ..Default::default()
        };
        let original = build_loft(&rows, options).unwrap();
        let (mesh, src) = build_loft_with_provenance(&rows, options).unwrap();
        assert_eq!(bytes(&original.vertices), bytes(&mesh.vertices));
        assert_eq!(original.indices, mesh.indices);
        let mut expected = Vec::new();
        for (section, row) in rows.iter().enumerate() {
            let roles: &[_] = if row.hard_edge {
                &[SideCreaseIn, SideCreaseOut]
            } else {
                &[SideSmooth]
            };
            for &role in roles {
                for i in 0..=4 {
                    expected.push(LoftVertexSource {
                        section: section as u32,
                        spoke: Some(i % 4),
                        seam_copy: i == 4,
                        role,
                    });
                }
            }
        }
        for (enabled, section, center, rim) in [
            (options.cap_start, 0, CapStartCenter, CapStartRim),
            (options.cap_end, 2, CapEndCenter, CapEndRim),
        ] {
            if enabled {
                expected.push(LoftVertexSource {
                    section,
                    spoke: None,
                    seam_copy: false,
                    role: center,
                });
                for i in 0..4 {
                    expected.push(LoftVertexSource {
                        section,
                        spoke: Some(i),
                        seam_copy: false,
                        role: rim,
                    });
                }
            }
        }
        assert_eq!(src.vertices, expected);
        for (v, item) in mesh.vertices.iter().zip(&src.vertices) {
            if let Some(i) = item.spoke {
                assert_eq!(
                    v.position,
                    rings[item.section as usize][i as usize].to_array()
                );
            }
        }
    }
    let inputs = [LoftSection {
        positions: &rings[0],
        hard_edge: true,
    }; 2];
    let a = build_loft(&inputs, Default::default()).unwrap_err();
    let b = build_loft_with_provenance(&inputs, Default::default()).unwrap_err();
    assert_eq!(a.message, b.message);
    assert_eq!(b.code, "E-RENDER");
}

#[test]
fn bend_uses_the_same_stream_across_splits_seams_and_caps() {
    let rings = sleeve();
    let mut rows = rings.each_ref().map(|positions| LoftSection {
        positions,
        hard_edge: false,
    });
    rows[1].hard_edge = true;
    let (mesh, src) = build_loft_with_provenance(
        &rows,
        LoftOptions {
            cap_start: true,
            cap_end: true,
            ..Default::default()
        },
    )
    .unwrap();
    let weights: Vec<_> = src
        .vertices
        .iter()
        .map(|s| match s.section {
            0 => Weight::rigid(0),
            1 => Weight::from_two(0, 2., 1, 2.).unwrap(),
            _ => Weight::rigid(1),
        })
        .collect();
    let mut out = mesh.vertices.clone();
    let ptr = out.as_ptr();
    let indices = mesh.indices.clone();
    skin_vertices_into(&mesh.vertices, &weights, &[I, BEND], &mut out).unwrap();
    for (k, (v, source)) in out.iter().zip(&src.vertices).enumerate() {
        assert_eq!(v.uv, mesh.vertices[k].uv);
        assert!((Vec3::from_array(v.normal).length() - 1.).abs() < 2e-6);
        let p = Vec3::from_array(mesh.vertices[k].position);
        let bent = Vec3::new(1. - p.y, 1. + p.x, p.z);
        let expected = p.lerp(bent, source.section as f32 * 0.5);
        assert!(Vec3::from_array(v.position).distance(expected) < 1e-6);
        for (other, origin) in out.iter().zip(&src.vertices) {
            if (origin.section, origin.spoke) != (source.section, source.spoke) {
                continue;
            }
            assert_eq!(other.position, v.position);
            if origin.role == source.role {
                assert_eq!(other.normal, v.normal);
            }
            if origin.role == SideCreaseIn && source.role == SideCreaseOut {
                assert_ne!(other.normal, v.normal);
            }
        }
    }
    skin_vertices_into(&mesh.vertices, &weights, &[I, I], &mut out).unwrap();
    assert_eq!(out.as_ptr(), ptr);
    assert_eq!(indices, mesh.indices);
    for (v, b) in out.iter().zip(&mesh.vertices) {
        assert_eq!(v.position, b.position);
        assert_eq!(v.uv, b.uv);
        assert!(Vec3::from_array(v.normal).distance(Vec3::from_array(b.normal)) < 2e-6);
    }
}

#[test]
fn transformed_normal_is_perpendicular_to_both_deformed_edges() {
    let mut scale = I;
    scale[0] = 4.;
    scale[5] = 1.5;
    scale[10] = 0.25;
    scale[13] = 0.5;
    let ns = Vec3::ONE.normalize();
    let tri =
        [Vec3::X, Vec3::Y, Vec3::Z].map(|p| Vertex::new(p.to_array(), ns.to_array(), [0.1, 0.4]));
    let influences = [Weight::from_two(0, 0.7, 1, 0.3).unwrap(); 3];
    let mut out = tri;
    skin_vertices_into(&tri, &influences, &[scale, BEND], &mut out).unwrap();
    let [a, b, c] = out.map(|v| Vec3::from_array(v.position));
    let normal = (b - a).cross(c - a).normalize();
    for v in out {
        assert!(Vec3::from_array(v.normal).distance(normal) < 1e-6);
    }
}

#[test]
fn vertex_stream_layout_and_normalization_are_stable() {
    use std::mem::{offset_of, size_of};
    assert_eq!(size_of::<Weight>(), 24);
    assert_eq!(std::mem::align_of::<Weight>(), 4);
    assert_eq!(offset_of!(Weight, joints), 0);
    assert_eq!(offset_of!(Weight, weights), 8);
    assert_eq!(MAX_SKIN_BONES, 256);
    let uniform = Weight::try_normalized([3, 2, 0, 1], [f32::MAX; 4]).unwrap();
    assert_eq!(uniform.weights, [0.25; 4]);
    let tiny = f32::from_bits(1);
    let both = Weight::from_two(0, tiny, 1, tiny).unwrap();
    assert_eq!(both.weights, [0.5, 0.5, 0., 0.]);
    let value = Weight::try_normalized([3, 2, 0, 1], [2., 1., -0., 1.]).unwrap();
    assert_eq!(
        value.weights.map(f32::to_bits),
        [0.5, 0.25, 0., 0.25].map(f32::to_bits)
    );
    assert_eq!(
        serde_json::from_str::<Weight>(&serde_json::to_string(&value).unwrap()).unwrap(),
        value
    );
    for a in [0., -1., f32::INFINITY, f32::NEG_INFINITY, f32::NAN] {
        assert_eq!(Weight::from_two(0, 0., 1, a).unwrap_err().code, "E-RENDER");
    }
    assert!(Weight::try_normalized([256, 0, 0, 0], [1., 0., 0., 0.]).is_err());
    assert!(validate_skin_influences(&[Weight::rigid(255)], 256).is_ok());
    assert!(validate_skin_palette(&[I; 256]).is_ok());
}

fn must_fail(err: Result<(), Error>) {
    assert_eq!(err.unwrap_err().code, "E-RENDER");
}

fn atomic_error(vertices: &[Vertex], influences: &[Weight], transforms: &[[f32; 16]], len: usize) {
    let mut out = vec![
        Vertex {
            position: [-0., 1., 2.],
            normal: [0., 0., 1.],
            uv: [0.5, 0.5]
        };
        len
    ];
    let original = out.clone();
    must_fail(skin_vertices_into(
        vertices, influences, transforms, &mut out,
    ));
    assert_eq!(bytes(&out), bytes(&original));
}

#[test]
fn rejects_malformed_and_partial_streams_before_any_write() {
    let bind = [Vertex::new([2., 1., 0.], [0., 1., 0.], [0., 0.]); 2];
    let indices = [Weight::rigid(0), Weight::rigid(1)];
    let palette = [I, I];
    atomic_error(&[], &[], &palette, 0);
    atomic_error(&bind, &indices, &[], 2);
    atomic_error(&bind, &indices, &[I; 257], 2);
    atomic_error(&bind, &indices[..1], &palette, 2);
    atomic_error(&bind[..1], &indices, &palette, 2);
    atomic_error(&bind, &indices, &palette, 1);
    atomic_error(&bind, &indices, &palette, 3);
    must_fail(validate_skin_influences(&indices, 0));
    must_fail(validate_skin_influences(&indices, 257));
    must_fail(validate_skin_influences(
        &vec![Weight::rigid(0); MAX_VERTICES_PER_MESH + 1],
        1,
    ));
    for lane in 0..4 {
        let mut data = indices;
        data[1].joints[lane] = 2;
        atomic_error(&bind, &data, &palette, 2);
        for w in [-0.01, f32::INFINITY, f32::NAN, f32::NEG_INFINITY, f32::MAX] {
            let mut data = indices;
            data[1].weights[lane] = w;
            atomic_error(&bind, &data, &palette, 2);
        }
    }
    for w in [0., 0.99, 1.002] {
        let mut data = indices;
        data[1].weights[0] = w;
        atomic_error(&bind, &data, &palette, 2);
    }
    for i in 0..16 {
        let mut p = palette;
        p[1][i] = f32::NAN;
        atomic_error(&bind, &indices, &p, 2);
    }
    for (i, x) in [
        (3, 0.01),
        (7, -0.01),
        (11, 0.2),
        (15, 0.99),
        (5, 0.),
        (0, -1.),
        (10, 1e-13),
        (0, f32::MAX),
        (10, 1e25),
    ] {
        let mut p = palette;
        p[1][i] = x;
        atomic_error(&bind, &indices, &p, 2);
    }
    // Positive, invertible endpoints with a rank-one midpoint.
    let mut half_turn = I;
    half_turn[0] = -1.;
    half_turn[5] = -1.;
    let mid = [Weight::rigid(0), Weight::from_two(0, 1., 1, 1.).unwrap()];
    atomic_error(&bind, &mid, &[I, half_turn], 2);
    // Determinant is positive, but the transformed normal is too small.
    let mut tiny = I;
    tiny[0] = 1e-7;
    atomic_error(&bind, &indices, &[I, tiny], 2);
    for i in 0..8 {
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut v = bind;
            bytemuck::cast_slice_mut::<Vertex, f32>(&mut v)[8 + i] = bad;
            atomic_error(&v, &indices, &palette, 2);
        }
    }
    let mut v = bind;
    v[1].normal = [0.; 3];
    atomic_error(&v, &indices, &palette, 2);
}

#[test]
fn identity_canonicalizes_negative_zero_and_keeps_exact_axis_normals() {
    let v = Vertex {
        position: [-0., 1., -0.],
        normal: [-0., 0., 1.],
        uv: [-0., 1.],
    };
    let mut out = [v];
    skin_vertices_into(&[v], &[Weight::rigid(0)], &[I], &mut out).unwrap();
    let canonical = Vertex::new(v.position, v.normal, v.uv);
    assert_eq!(bytes(&out), bytes(&[canonical]));
}

#[test]
fn palette_checks_unused_entries_and_rejects_ambiguous_determinants() {
    let v = Vertex::new([1., 2., 3.], [0., 1., 0.], [0., 0.]);
    let weights = [Weight::rigid(0)];
    for h in [1., 2.] {
        // det = (B - h) - B + 1 = 0 or -1. Rounding B-h back to B
        // would let the unused transform pass validation as positive.
        let b = (1_u64 << 56) as f32;
        let m = [1., 1., 1., 0., 1., 1., h, 0., 0., 1., b, 0., 0., 0., 0., 1.];
        must_fail(validate_skin_palette(&[m]));
        atomic_error(&[v], &weights, &[I, m], 1);
    }
    let mut borderline = I;
    borderline[0] = 1e-6;
    atomic_error(&[v], &weights, &[borderline], 1);
}

#[test]
fn cofactors_resolve_small_differences_and_reject_a_collapsed_blend() {
    // At the midpoint z=x+y. A rounded f32 cross product can leave a
    // spurious Z component above the minimum length, even for unit normals.
    let pair = [-1., 1.].map(|t| {
        let mut m = [
            1.,
            1.,
            t,
            0.,
            4096.,
            4097.,
            0.,
            0.,
            4097.,
            4098. + t,
            t,
            0.,
            0.,
            0.,
            0.,
            1.,
        ];
        for k in &mut m[..12] {
            *k /= 512.;
        }
        m
    });
    validate_skin_palette(&pair).unwrap();
    let v = Vertex::new([0.; 3], Vec3::X.to_array(), [0.; 2]);
    let w = Vertex::new(
        [0.; 3],
        Vec3::new(1., 0., 1.).normalize().to_array(),
        [0.; 2],
    );
    atomic_error(
        &[v, w],
        &[Weight::rigid(0), Weight::from_two(0, 1., 1, 1.).unwrap()],
        &pair,
        2,
    );

    // The exact cross of the two tangents is (1,-1,1)/512².
    let mut scale = [
        512., 0., 0., 0., 1., 4097., 4096., 0., 1., 4098., 4097., 0., 0., 0., 0., 1.,
    ];
    for k in &mut scale[..12] {
        *k /= 512.;
    }
    let mut out = [v];
    skin_vertices_into(&[v], &[Weight::rigid(0)], &[scale], &mut out).unwrap();
    assert!(Vec3::from_array(out[0].normal).distance(Vec3::new(1., -1., 1.).normalize()) < 1e-6);
}

#[test]
fn pairwise_weights_and_matrix_blend_have_fixed_order() {
    let raw = |weights| Weight {
        joints: [0, 1, 2, 3],
        weights,
    };
    validate_skin_influences(&[raw([0.1, 0.1, 0.5, 0.299])], 4).unwrap();
    must_fail(validate_skin_influences(&[raw([0.1, 0.1, 0.1, 0.701])], 4));
    let v = Vertex::new([0.; 3], Vec3::X.to_array(), [0.; 2]);
    let mut out = [v];
    let translations = [134217728., 4., -134217728., 4.].map(|x| {
        let mut m = I;
        m[12] = x;
        m
    });
    skin_vertices_into(&[v], &[raw([0.25; 4])], &translations, &mut out).unwrap();
    assert_eq!(out[0].position, [0.; 3]);
}

#[test]
fn blended_orientation_is_validated_even_for_surviving_normals() {
    let diagonal = |x, y, z| {
        let mut m = I;
        m[0] = x;
        m[5] = y;
        m[10] = z;
        m
    };
    // Both the inverted and flat transforms leave the cofactor normal
    // nonzero. All original joints have positive determinant.
    let cases = [
        (
            [I, diagonal(-2., -1., 1.), I, I],
            [0.6, 0.4, 0., 0.],
            Vec3::Z,
        ),
        (
            [I, diagonal(-1., 2., -0.5), I, I],
            [0.5, 0.5, 0., 0.],
            Vec3::X,
        ),
        (
            [
                I,
                diagonal(-1., -1., 1.),
                diagonal(-1., 1., -1.),
                diagonal(1., -1., -1.),
            ],
            [0.1, 0.3, 0.3, 0.3],
            Vec3::Y,
        ),
    ];
    for (palette, weights, normal) in cases {
        validate_skin_palette(&palette).unwrap();
        let v = Vertex::new([1.; 3], normal.to_array(), [0.; 2]);
        let second = Weight::try_normalized([0, 1, 2, 3], weights).unwrap();
        atomic_error(&[v, v], &[Weight::rigid(0), second], &palette, 2);
    }
}

#[test]
fn duplicate_indices_contribute_in_each_lane() {
    let v = Vertex::new([0.; 3], Vec3::Z.to_array(), [0.; 2]);
    let mut out = [v; 2];
    let weights = [
        Weight::from_two(0, 0.5, 1, 0.5).unwrap(),
        Weight::try_normalized([0, 0, 1, 1], [1.; 4]).unwrap(),
    ];
    skin_vertices_into(&[v; 2], &weights, &[I, BEND], &mut out).unwrap();
    assert_eq!(bytes(&out[..1]), bytes(&out[1..]));
}

#[test]
fn neighboring_creases_keep_distinct_section_indices() {
    let [a, b, c] = sleeve();
    let d = c.map(|p| p + Vec3::Y);
    let mut rows = [&a, &b, &c, &d].map(|positions| LoftSection {
        positions,
        hard_edge: false,
    });
    rows[1].hard_edge = true;
    rows[2].hard_edge = true;
    let (_, src) = build_loft_with_provenance(
        &rows,
        LoftOptions {
            cap_start: false,
            cap_end: false,
            ..Default::default()
        },
    )
    .unwrap();
    let expected = [
        (0, SideSmooth),
        (1, SideCreaseIn),
        (1, SideCreaseOut),
        (2, SideCreaseIn),
        (2, SideCreaseOut),
        (3, SideSmooth),
    ];
    assert_eq!(src.vertices.len(), expected.len() * 5);
    for (ring, (section, role)) in src.vertices.chunks(5).zip(expected) {
        assert!(ring.iter().all(|s| s.section == section && s.role == role));
    }
}

#[test]
fn determinant_guard_includes_roundoff_at_the_positive_floor() {
    // The exact determinant is 256*a^2 + d. Near a=0, evaluating
    // (256 + d) - 256 in f64 rounds a sub-threshold result above 1e-12.
    let d = 9.99e-13_f32;
    let m = |a: f32| {
        [
            1. + a,
            1. + 2. * a,
            0.,
            0.,
            1.,
            1. + a,
            -d,
            0.,
            0.,
            1.,
            256.,
            0.,
            0.,
            0.,
            0.,
            1.,
        ]
    };
    let palette = [m(-0.5), m(0.5)];
    validate_skin_palette(&palette).unwrap();
    let v = Vertex::new([1.; 3], Vec3::X.to_array(), [0.; 2]);
    let rigid = Weight::rigid(0);
    atomic_error(
        &[v, v],
        &[rigid, Weight::from_two(0, 1., 1, 1.).unwrap()],
        &palette,
        2,
    );
    must_fail(validate_skin_palette(&[m(0.)]));

    let mut stable = I;
    stable[0] = 1.01e-12;
    skin_vertices_into(&[v], &[rigid], &[stable], &mut [v]).unwrap();
}
