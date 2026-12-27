use super::*;

fn smooth(positions: &[Vec3]) -> LoftSection<'_> {
    LoftSection {
        positions,
        hard_edge: false,
    }
}
fn capped() -> LoftOptions {
    LoftOptions {
        cap_start: true,
        cap_end: true,
        ..Default::default()
    }
}
fn invalid(sections: &[LoftSection<'_>], opts: LoftOptions) -> String {
    let e = build_loft(sections, opts).unwrap_err();
    assert_eq!(e.code, "E-RENDER");
    e.message
}
fn oval<const N: usize>(y: f32, offset: f32, r: f32) -> [Vec3; N] {
    std::array::from_fn(|s| {
        let (sin, cos) = dmath::sin_cos(s as f32 * std::f32::consts::TAU / N as f32);
        Vec3::new(offset + r * cos, y, -0.7 * r * sin)
    })
}

fn volume(mesh: &MeshData) -> f32 {
    mesh.indices
        .as_chunks::<3>()
        .0
        .iter()
        .map(|tri| {
            let [p, q, r] = tri.map(|i| Vec3::from_array(mesh.vertices[i as usize].position));
            p.dot(q.cross(r)) / 6.
        })
        .sum()
}

#[test]
fn smooth_rows_split_lip_seam_and_flat_caps() {
    let rings = [
        oval::<12>(0., 0., 1.),
        oval(0.3, 0.15, 0.87),
        oval(1.8, 0.04, 0.75),
        oval(1.89, 0.04, 1.),
    ];
    let mut rows = rings.each_ref().map(|ring| smooth(ring));
    rows[2].hard_edge = true;
    let mesh = build_loft(&rows, capped()).unwrap();
    mesh.validate("fixture").unwrap();
    let b = mesh.local_aabb().unwrap();
    assert_eq!((b.min.y, b.max.y), (0., 1.89));
    assert_eq!(mesh.vertices.len(), 7 * 13);
    assert_eq!(mesh.indices.len(), (3 * 6 + 2 * 3) * 12);
    assert!(volume(&mesh) > 0.);
    let flipped = build_loft(
        &rows,
        LoftOptions {
            flip_winding: true,
            ..capped()
        },
    )
    .unwrap();
    assert_eq!(volume(&flipped), -volume(&mesh));
    let arc = build_loft(
        &rows,
        LoftOptions {
            v_mode: LoftVMode::ArcLength,
            ..capped()
        },
    )
    .unwrap();
    assert_eq!(mesh.indices, arc.indices);
    let rows_v = |m: &MeshData| [0, 13, 26, 39, 52].map(|i| m.vertices[i].uv[1]);
    assert_eq!(rows_v(&mesh), [0., 1. / 3., 2. / 3., 2. / 3., 1.]);
    let [a, b, c, d, e] = rows_v(&arc);
    assert!(a == 0. && b > a && b < 0.25 && c > 0.8 && c == d && d < e && e == 1.);
    for (v, w) in mesh.vertices.iter().zip(&flipped.vertices) {
        assert_eq!((v.position, v.uv), (w.position, w.uv));
        assert_eq!(v.normal, w.normal.map(|x| -x));
        assert!((Vec3::from_array(v.normal).length() - 1.).abs() < 1.0e-5);
        assert!(v.uv.iter().all(|x| (0.0..=1.).contains(x)));
        for x in v.position.into_iter().chain(v.normal).chain(v.uv) {
            assert_ne!(x.to_bits(), (-0.0_f32).to_bits());
        }
    }
    for vertices in mesh.vertices[..65].as_chunks::<13>().0 {
        assert_eq!(vertices[0].position, vertices[12].position);
        assert_eq!(
            vertices[0].normal.map(f32::to_bits),
            vertices[12].normal.map(f32::to_bits)
        );
        assert_eq!((vertices[0].uv[0], vertices[12].uv[0]), (0., 1.));
    }
    let [left, right] = [&mesh.vertices[26], &mesh.vertices[39]];
    assert_eq!(left.position, right.position);
    assert_eq!(left.uv, right.uv);
    assert_ne!(left.normal, right.normal);
    let bands = &mesh.indices[..216];
    assert!(bands[..72].contains(&13) && bands[72..144].contains(&13));
    assert!(bands[72..144].contains(&26) && bands[144..216].contains(&39));
    assert!(mesh.indices[216..].iter().all(|&i| i >= 65));
    assert!(
        mesh.vertices[65..78]
            .iter()
            .all(|v| v.normal == [0., -1., 0.])
    );
    assert!(mesh.vertices[78..].iter().all(|v| v.normal == [0., 1., 0.]));
}

#[test]
fn explicit_orientation_and_wide_dynamic_range() {
    for scale in [1.0e-40, 1.0e-22, 1., 1.0e16] {
        let bottom = oval::<7>(-scale, 0., scale);
        let top = oval::<7>(scale, 0., scale);
        // Reverse the row order. The builder must not silently auto-flip.
        let m = build_loft(&[smooth(&top), smooth(&bottom)], capped()).unwrap();
        assert!(m.vertices[0].normal[0] < -0.9);
        assert_eq!(m.vertices[16].normal, [0., -1., 0.]);
        for v in m.vertices {
            assert!((Vec3::from_array(v.normal).length() - 1.).abs() < 1.0e-5);
        }
    }
}

#[test]
fn lengths_budget_and_boundary_creases_fail_before_mesh_allocation() {
    let r = oval::<4>(0., 0., 1.);
    let s = smooth(&r);
    let sharp = LoftSection {
        hard_edge: true,
        ..s
    };
    for input in [
        &[][..],
        &[s],
        &[smooth(&r[..2]), smooth(&r[..2])],
        &[s, smooth(&r[..3])],
        &[s, sharp],
        &[sharp, s],
    ] {
        invalid(input, LoftOptions::default());
    }
    let big = usize::MAX;
    for args in [
        (big, 3, 1, 0),
        (2, big, 0, 2),
        (big / 3, 3, 0, 0),
        (2, big / 3, 0, 0),
        (2, 500_000, 0, 0),
        (3, 250_001, 0, 0),
        (2, 250_000, 0, 2),
    ] {
        let (r, n, k, c) = args;
        assert_eq!(counts(r, n, k, c).unwrap_err().code, "E-RENDER");
    }
    assert_eq!(counts(3, 250_000, 0, 0).unwrap(), (750_003, 3_000_000));
    let p = vec![Vec3::ZERO; 1024];
    let rows = vec![smooth(&p); 512];
    assert!(invalid(&rows, LoftOptions::default()).contains("indices"));
}

#[test]
fn malformed_bands_and_cancelled_normals_return_errors() {
    let r = oval::<4>(0., 0., 1.);
    let open = LoftOptions::default();
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut p = r;
        p[2].x = bad;
        assert!(invalid(&[smooth(&r), smooth(&p)], open).contains("point 2"));
    }
    invalid(&[smooth(&r), smooth(&r)], open);
    let mut p = oval::<4>(1., 0., 1.);
    p[1] = p[0];
    invalid(&[smooth(&r), smooth(&p)], open);
    for scale in [1.0e20, f32::MAX] {
        let top = oval::<4>(scale, 0., scale);
        let bottom = oval::<4>(-scale, 0., scale);
        invalid(&[smooth(&bottom), smooth(&top)], open);
    }
    let flat = [Vec3::X, Vec3::ZERO, -Vec3::X, Vec3::Z];
    let above = flat.map(|p| p + Vec3::Y);
    assert!(invalid(&[smooth(&flat), smooth(&above), smooth(&flat)], open).contains("zero normal"));
    let strip = [Vec3::ZERO, Vec3::X, Vec3::X + Vec3::Z, Vec3::Z];
    let slid = strip.map(|p| p + Vec3::X * 2.);
    invalid(&[smooth(&strip), smooth(&slid)], open);
}

#[test]
fn caps_reject_dents_overlaps_and_multiple_turns() {
    let pent = oval::<5>(0., 0., 1.);
    let star = [0, 2, 4, 1, 3].map(|i| pent[i]);
    let dent = [
        Vec3::X,
        -Vec3::Z,
        -Vec3::X,
        Vec3::Z,
        Vec3::new(0.2, 0., 0.2),
    ];
    let bow = [Vec3::X, -Vec3::Z, Vec3::Z, -Vec3::X];
    for p in [&star[..], &dent, &bow] {
        let top = p.iter().map(|v| *v + Vec3::Y).collect::<Vec<_>>();
        let rows = [smooth(p), smooth(&top)];
        assert!(invalid(&rows, capped()).contains("section 0"));
        assert!(
            invalid(
                &rows,
                LoftOptions {
                    cap_end: true,
                    ..Default::default()
                }
            )
            .contains("section 1")
        );
    }
    let top = dent.map(|p| p + Vec3::Y);
    build_loft(&[smooth(&dent), smooth(&top)], LoftOptions::default()).unwrap();
}

#[test]
fn reject_collinear_perimeters_before_building_an_open_strip() {
    let line = [Vec3::ZERO, Vec3::X, 3. * Vec3::X];
    let next = line.map(|p| p + Vec3::Y);
    let rows = [smooth(&line), smooth(&next)];
    assert!(invalid(&rows, LoftOptions::default()).contains("collinear"));
}

#[test]
fn rotated_cap_uvs_never_cross_a_repeat_boundary() {
    let start = [(6., 1.), (-1., 6.), (-6., -1.), (1., -6.)].map(|(x, y)| Vec3::new(x, y, 0.));
    let end = start.map(|p| p + Vec3::Z);
    let mesh = build_loft(&[smooth(&start), smooth(&end)], capped()).unwrap();
    for v in mesh.vertices {
        assert!(v.uv.iter().all(|x| (0.0..=1.).contains(x)), "{:?}", v.uv);
    }
}

#[test]
fn crossing_correspondences_fold_the_side_even_if_both_triangles_have_area() {
    let base = [Vec3::ZERO, Vec3::X, Vec3::Z];
    let top = [Vec3::X + Vec3::Y, Vec3::Y, Vec3::Z + Vec3::Y];
    assert!(invalid(&[smooth(&base), smooth(&top)], LoftOptions::default()).contains("folded"));
}

#[test]
fn reject_reversed_winding_even_when_the_diagonal_fold_check_passes() {
    for radius in [0.7, 1.] {
        let lo = [Vec3::X, -Vec3::Z * radius, -Vec3::X, Vec3::Z * radius];
        let hi = [lo[0], lo[3], lo[2], lo[1]].map(|p| p + Vec3::Y);
        for opts in [LoftOptions::default(), capped()] {
            assert!(invalid(&[smooth(&lo), smooth(&hi)], opts).contains("winding"));
        }
    }
}

#[test]
fn right_angle_diagonal_is_valid_between_consistently_wound_sections() {
    let lo = [Vec3::ZERO, Vec3::X, Vec3::X + Vec3::Z, Vec3::Z];
    let mut hi = [Vec3::ZERO, -Vec3::Z, Vec3::X + Vec3::Z, Vec3::Z].map(|p| p + Vec3::Y);
    let a = face(lo[0], lo[1], hi[0]).unwrap();
    let b = face(lo[1], hi[1], hi[0]).unwrap();
    assert_eq!(dot(a, b), 0.);
    build_loft(&[smooth(&lo), smooth(&hi)], LoftOptions::default()).unwrap();
    hi[1] -= Vec3::X;
    assert!(invalid(&[smooth(&lo), smooth(&hi)], LoftOptions::default()).contains("band 0 edge 0"));
}

#[test]
fn reject_roundoff_normals_after_offset_and_report_original_sections() {
    let flat = [Vec3::X, Vec3::ZERO, -Vec3::X, Vec3::Z];
    let above = flat.map(|p| p + Vec3::new(0.1, 1., 0.3));
    let open = LoftOptions::default();
    let error = invalid(&[smooth(&flat), smooth(&above), smooth(&flat)], open);
    assert!(
        error.contains("section 1 point 1") && error.contains("zero normal"),
        "{error}"
    );
    let below = flat.map(|p| p - Vec3::Y);
    let sharp = LoftSection {
        positions: &flat,
        hard_edge: true,
    };
    let error = invalid(
        &[smooth(&below), sharp, smooth(&above), smooth(&flat)],
        open,
    );
    assert!(error.contains("section 2 point 1"), "{error}");
}

#[test]
fn minimal_triangle_with_one_cap_canonicalizes_signed_zero() {
    let bottom = [Vec3::new(-0., -0., -0.), Vec3::X, -Vec3::Z];
    let top = bottom.map(|p| p + Vec3::Y);
    for cap_start in [false, true] {
        let mesh = build_loft(
            &[smooth(&bottom), smooth(&top)],
            LoftOptions {
                cap_start,
                cap_end: !cap_start,
                v_mode: LoftVMode::ArcLength,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!((mesh.vertices.len(), mesh.indices.len()), (12, 27));
        assert_eq!(mesh.vertices[0].position.map(f32::to_bits), [0; 3]);
        assert_eq!(mesh.vertices[0].uv, [0., 0.]);
        assert_eq!(mesh.vertices[7].uv, [1., 1.]);
        let y = if cap_start { -1. } else { 1. };
        assert!(mesh.vertices[8..].iter().all(|v| v.normal == [0., y, 0.]));
    }
    let closed = [bottom[0], bottom[1], bottom[2], bottom[0]];
    let next = closed.map(|p| p + Vec3::Y);
    invalid(&[smooth(&closed), smooth(&next)], LoftOptions::default());
}

#[test]
fn consecutive_creases_and_coplanar_lip_keep_their_winding() {
    let a = [Vec3::X, -Vec3::Z, -Vec3::X, Vec3::Z];
    let b = a.map(|p| p * 2.);
    let c = b.map(|p| p + Vec3::Y);
    let d = a.map(|p| p + Vec3::Y * 2.);
    let mut rows = [&a, &b, &c, &d].map(|v| smooth(v));
    rows[1].hard_edge = true;
    rows[2].hard_edge = true;
    let mesh = build_loft(&rows, LoftOptions::default()).unwrap();
    assert_eq!(mesh.vertices.len(), 30);
    for i in [5, 15] {
        assert_eq!(mesh.vertices[i].position, mesh.vertices[i + 5].position);
        assert_ne!(mesh.vertices[i].normal, mesh.vertices[i + 5].normal);
    }
}

#[test]
fn a_turn_needs_intermediate_sections() {
    // Sweep a small profile around a semicircle in the xy plane.
    let rings = [(1., 0.), (0.6, 0.8), (0., 1.), (-0.6, 0.8), (-1., 0.)].map(|(x, y)| {
        let side = Vec3::new(x, y, 0.);
        [side, -Vec3::Z, -side, Vec3::Z].map(|p| side * 4. + p)
    });
    let rows = rings.each_ref().map(|r| smooth(r));
    build_loft(&rows, capped()).unwrap();
    assert!(invalid(&[rows[0], rows[2]], capped()).contains("winding"));
}

#[test]
fn nonzero_residuals_do_not_produce_unit_normals_at_any_scale() {
    let flat = [Vec3::X, Vec3::ZERO, -Vec3::X, Vec3::Z];
    let above = flat.map(|p| p + Vec3::new(0.01, 1., 0.1));
    let open = LoftOptions::default();
    let msg = invalid(&[smooth(&flat), smooth(&above), smooth(&flat)], open);
    assert!(msg.contains("zero normal"), "{msg}");
    // Each band contributes three incident faces at the middle sample.
    // Leave the return sweep just short to retain a small nonzero z sum.
    for scale in [1.0e-22, 1., 1.0e16] {
        let low = flat.map(|p| p * scale);
        let high = low.map(|p| p + Vec3::Y * scale);
        let near = low.map(|p| p + Vec3::Y * (scale * 1.0e-7));
        let msg = invalid(&[smooth(&low), smooth(&high), smooth(&near)], open);
        assert!(msg.contains("zero normal"), "{msg}");
        let short = low.map(|p| p + Vec3::Y * (scale * 1.0e-4));
        build_loft(&[smooth(&low), smooth(&high), smooth(&short)], open).unwrap();
    }
}
