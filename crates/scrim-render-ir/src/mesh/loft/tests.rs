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
        assert_eq!(
            counts(r, n, k, c, LoftCapMode::ConvexFan).unwrap_err().code,
            "E-RENDER"
        );
    }
    assert_eq!(
        counts(3, 250_000, 0, 0, LoftCapMode::ConvexFan).unwrap(),
        (750_003, 3_000_000)
    );
    assert_eq!(
        counts(2, 8, 0, 2, LoftCapMode::EarClip).unwrap(),
        (2 * 9 + 2 * 8, 2 * 8 * 3 + 2 * 6 * 3)
    );
    assert_eq!(
        counts(2, MAX_EAR_CLIP_RING_POINTS + 1, 0, 1, LoftCapMode::EarClip)
            .unwrap_err()
            .code,
        "E-RENDER"
    );
    // Uncapped loft with EarClip mode set does not enforce cap ring point limit.
    assert!(counts(2, MAX_EAR_CLIP_RING_POINTS + 1, 0, 0, LoftCapMode::EarClip).is_ok());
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

fn ear_capped() -> LoftOptions {
    LoftOptions {
        cap_start: true,
        cap_end: true,
        cap_mode: LoftCapMode::EarClip,
        ..Default::default()
    }
}

fn tri_area_3d(a: Vec3, b: Vec3, c: Vec3) -> f32 {
    0.5 * (b - a).cross(c - a).length()
}

fn point_in_xz_tri(p: (f32, f32), a: Vec3, b: Vec3, c: Vec3) -> bool {
    let cross = |u: (f32, f32), v: (f32, f32), q: (f32, f32)| {
        (v.0 - u.0) * (q.1 - u.1) - (v.1 - u.1) * (q.0 - u.0)
    };
    let (pa, pb, pc) = ((a.x, -a.z), (b.x, -b.z), (c.x, -c.z));
    let s1 = cross(pa, pb, p);
    let s2 = cross(pb, pc, p);
    let s3 = cross(pc, pa, p);
    let has_neg = s1 < -1e-5 || s2 < -1e-5 || s3 < -1e-5;
    let has_pos = s1 > 1e-5 || s2 > 1e-5 || s3 > 1e-5;
    !(has_neg && has_pos)
}

#[test]
fn ear_clip_issue_153_u_channel_exact_area_slot_winding_and_provenance() {
    let ring = [
        (0., 0.),
        (3., 0.),
        (3., 3.),
        (2., 3.),
        (2., 1.),
        (1., 1.),
        (1., 3.),
        (0., 3.),
    ]
    .map(|(x, z)| Vec3::new(x, 0., -z));
    let upper = ring.map(|v| v + Vec3::Y);
    let sections = [&ring, &upper].map(|positions| smooth(positions));

    // Default ConvexFan still rejects the concave U-channel cleanly at section 1.
    assert!(
        invalid(
            &sections,
            LoftOptions {
                cap_end: true,
                ..Default::default()
            }
        )
        .contains("section 1")
    );

    // Opt-in EarClip closes end cap with exactly 6 triangles (18 indices) covering 7.0 sq units
    // and leaving the middle slot [1..2] x [1..3] completely open.
    let end_only_opts = LoftOptions {
        cap_end: true,
        cap_mode: LoftCapMode::EarClip,
        ..Default::default()
    };
    let (mesh_end, src_end) = build_loft_with_provenance(&sections, end_only_opts).unwrap();
    let mesh_plain = build_loft(&sections, end_only_opts).unwrap();
    assert_eq!(mesh_end.vertices, mesh_plain.vertices);
    assert_eq!(mesh_end.indices, mesh_plain.indices);
    assert_eq!(mesh_end.vertices.len(), 2 * 9 + 8);
    assert_eq!(mesh_end.indices.len(), 48 + 18);

    let cap_tris = &mesh_end.indices[48..];
    let mut cap_area = 0.0_f32;
    for tri in cap_tris.as_chunks::<3>().0 {
        let [a, b, c] = tri.map(|i| Vec3::from_array(mesh_end.vertices[i as usize].position));
        let n = (b - a).cross(c - a);
        assert!(n.y > 0.0, "cap_end triangle must face +Y, got {n:?}");
        cap_area += 0.5 * n.length();
    }
    assert!(
        (cap_area - 7.0).abs() < 1e-5,
        "expected U-channel cap area 7.0, got {cap_area}"
    );

    // Exhaustive 29x29 off-diagonal interior grid over [0..3] x [0..3]:
    // every point in the middle slot (1..2) x (1..3) must hit 0 cap triangles,
    // and every point in the solid U body must hit exactly 1 cap triangle.
    let mut slot_samples = 0usize;
    let mut solid_samples = 0usize;
    for ix in 0..29 {
        for iz in 0..29 {
            let x = 0.037 + (ix as f32) * 0.1;
            let z = 0.061 + (iz as f32) * 0.1;
            // Skip points right on the slot border x == 1/2 or z == 1.
            if (x - 1.0).abs() < 0.01 || (x - 2.0).abs() < 0.01 || (z - 1.0).abs() < 0.01 {
                continue;
            }
            let in_slot = x > 1.0 && x < 2.0 && z > 1.0;
            let hits = cap_tris
                .as_chunks::<3>()
                .0
                .iter()
                .filter(|tri| {
                    let [a, b, c] =
                        tri.map(|i| Vec3::from_array(mesh_end.vertices[i as usize].position));
                    point_in_xz_tri((x, z), a, b, c)
                })
                .count();
            if in_slot {
                assert_eq!(hits, 0, "slot point ({x}, {z}) covered by {hits} tris");
                slot_samples += 1;
            } else {
                assert_eq!(hits, 1, "solid point ({x}, {z}) expected 1 hit, got {hits}");
                solid_samples += 1;
            }
        }
    }
    assert!(slot_samples > 150 && solid_samples > 500);

    // Provenance emits only CapEndRim (spoke 0..8, no synthetic CapEndCenter).
    assert_eq!(src_end.vertices.len(), mesh_end.vertices.len());
    for (k, item) in src_end.vertices[18..].iter().enumerate() {
        assert_eq!(
            *item,
            LoftVertexSource {
                section: 1,
                spoke: Some(k as u32),
                seam_copy: false,
                role: LoftVertexRole::CapEndRim,
            }
        );
    }

    // Closed both ends: exact volume +7.0, outward normals, valid UVs, zero -0.0.
    let (closed, src_closed) = build_loft_with_provenance(&sections, ear_capped()).unwrap();
    assert!(
        (volume(&closed) - 7.0).abs() < 1e-4,
        "vol={}",
        volume(&closed)
    );
    assert_eq!(closed.vertices.len(), 2 * 9 + 2 * 8);
    assert_eq!(closed.indices.len(), 48 + 2 * 18);
    assert!(
        closed.vertices[18..26]
            .iter()
            .all(|v| v.normal == [0., -1., 0.])
    );
    assert!(
        closed.vertices[26..34]
            .iter()
            .all(|v| v.normal == [0., 1., 0.])
    );
    for (k, item) in src_closed.vertices[18..26].iter().enumerate() {
        assert_eq!(item.role, LoftVertexRole::CapStartRim);
        assert_eq!(item.spoke, Some(k as u32));
    }
    for v in &closed.vertices {
        assert!(v.uv.iter().all(|x| (0.0..=1.0).contains(x)));
        for x in v.position.into_iter().chain(v.normal).chain(v.uv) {
            assert_ne!(x.to_bits(), (-0.0_f32).to_bits());
        }
    }

    // Flipping winding via option OR reversing ring point order flips normals and negates volume.
    let flipped = build_loft(
        &sections,
        LoftOptions {
            flip_winding: true,
            ..ear_capped()
        },
    )
    .unwrap();
    assert!((volume(&flipped) + 7.0).abs() < 1e-4);
    assert!(
        flipped.vertices[18..26]
            .iter()
            .all(|v| v.normal == [0., 1., 0.])
    );
    assert!(
        flipped.vertices[26..34]
            .iter()
            .all(|v| v.normal == [0., -1., 0.])
    );

    let mut rev_lo = ring;
    rev_lo.reverse();
    let mut rev_hi = upper;
    rev_hi.reverse();
    let rev_mesh = build_loft(&[smooth(&rev_lo), smooth(&rev_hi)], ear_capped()).unwrap();
    assert!((volume(&rev_mesh) + 7.0).abs() < 1e-4);
    assert!(
        rev_mesh.vertices[18..26]
            .iter()
            .all(|v| v.normal == [0., 1., 0.])
    );
    assert!(
        rev_mesh.vertices[26..34]
            .iter()
            .all(|v| v.normal == [0., -1., 0.])
    );
}

#[test]
fn ear_clip_handles_collinear_edges_centroid_vertex_tilted_planes_and_wide_scale() {
    // 1. U-channel with collinear midpoints along straight edges (n = 11 -> 9 triangles, area 7.0).
    let u_sub = [
        (0., 0.),
        (1.5, 0.),
        (3., 0.),
        (3., 1.5),
        (3., 3.),
        (2., 3.),
        (2., 1.),
        (1., 1.),
        (1., 3.),
        (0., 3.),
        (0., 1.5),
    ]
    .map(|(x, z)| Vec3::new(x, 0., -z));
    let u_sub_top = u_sub.map(|v| v + Vec3::Y);
    let m_sub = build_loft(&[smooth(&u_sub), smooth(&u_sub_top)], ear_capped()).unwrap();
    assert!((volume(&m_sub) - 7.0).abs() < 1e-4);
    for tri in m_sub.indices[(11 * 6)..].as_chunks::<3>().0 {
        let [a, b, c] = tri.map(|i| Vec3::from_array(m_sub.vertices[i as usize].position));
        assert!(
            tri_area_3d(a, b, c) > 1e-4,
            "emitted degenerate cap triangle"
        );
    }

    // 2. Concave chevron whose vertex 0 sits EXACTLY on the ring centroid (tests basis selection).
    //    Sum of points = (0,0) + (2,-1) + (0,2) + (-2,-1) = (0,0) -> centroid == ring[0]!
    let chevron = [(0., 0.), (2., -1.), (0., 2.), (-2., -1.)].map(|(x, z)| Vec3::new(x, 0., -z));
    let chevron_top = chevron.map(|v| v + Vec3::Y);
    let m_chev = build_loft(&[smooth(&chevron), smooth(&chevron_top)], ear_capped()).unwrap();
    // Exact area of dart: outer triangle base 4 height 3 (area 6) minus bottom cutout base 4 height 1 (area 2) = 4.0.
    assert!(
        (volume(&m_chev) - 4.0).abs() < 1e-4,
        "chevron vol={}",
        volume(&m_chev)
    );
    let chev_end_area: f32 = m_chev.indices[(4 * 6 + 2 * 3)..]
        .as_chunks::<3>()
        .0
        .iter()
        .map(|tri| {
            let [a, b, c] = tri.map(|i| Vec3::from_array(m_chev.vertices[i as usize].position));
            let n = (b - a).cross(c - a);
            assert!(n.y > 0.0);
            0.5 * n.length()
        })
        .sum();
    assert!((chev_end_area - 4.0).abs() < 1e-4);

    // 3. Deep 12-point non-convex star + comb with 3 deep slots + minimal 3-vertex triangle.
    let star: Vec<Vec3> = (0..12)
        .map(|k| {
            let r = if k % 2 == 0 { 2.0_f32 } else { 0.45_f32 };
            let (s, c) = dmath::sin_cos(k as f32 * std::f32::consts::TAU / 12.0);
            Vec3::new(r * c, 0., -r * s)
        })
        .collect();
    let star_mid: Vec<Vec3> = star.iter().map(|&p| p * 0.8 + Vec3::Y * 0.25).collect();
    let star_top: Vec<Vec3> = star.iter().map(|&p| p + Vec3::Y * 0.5).collect();
    let mut star_rows = [smooth(&star), smooth(&star_mid), smooth(&star_top)];
    star_rows[1].hard_edge = true;
    let (m_star, src_star) = build_loft_with_provenance(&star_rows, ear_capped()).unwrap();
    assert_eq!(m_star.vertices.len(), src_star.vertices.len());
    let star_side_idx = 2 * 12 * 6;
    let star_end_area: f32 = m_star.indices[(star_side_idx + 10 * 3)..]
        .as_chunks::<3>()
        .0
        .iter()
        .map(|tri| {
            let [a, b, c] = tri.map(|i| Vec3::from_array(m_star.vertices[i as usize].position));
            let n = (b - a).cross(c - a);
            assert!(n.y > 0.0);
            0.5 * n.length()
        })
        .sum();
    // Area of regular 6-pointed star with radii R=2, r=0.45: 6 * R * r * sin(pi/6) = 2.7.
    assert!(
        (star_end_area - 2.7).abs() < 1e-3,
        "star end area={star_end_area}"
    );
    assert!(
        src_star
            .vertices
            .iter()
            .filter(|s| s.role == LoftVertexRole::SideCreaseIn)
            .count()
            == 13
    );
    assert!(
        src_star
            .vertices
            .iter()
            .filter(|s| s.role == LoftVertexRole::CapEndRim)
            .count()
            == 12
    );

    // Comb with 3 deep rectangular slots (width 7, height 4, minus three 1x3 slots = 28 - 9 = 19).
    let comb = [
        (0., 0.),
        (7., 0.),
        (7., 4.),
        (6., 4.),
        (6., 1.),
        (5., 1.),
        (5., 4.),
        (4., 4.),
        (4., 1.),
        (3., 1.),
        (3., 4.),
        (2., 4.),
        (2., 1.),
        (1., 1.),
        (1., 4.),
        (0., 4.),
    ]
    .map(|(x, z)| Vec3::new(x, 0., -z));
    let comb_top = comb.map(|v| v + Vec3::Y);
    let m_comb = build_loft(&[smooth(&comb), smooth(&comb_top)], ear_capped()).unwrap();
    assert!(
        (volume(&m_comb) - 19.0).abs() < 1e-3,
        "comb vol={}",
        volume(&m_comb)
    );
    let comb_end_tris = &m_comb.indices[(16 * 6 + 14 * 3)..];
    let comb_end_area: f32 = comb_end_tris
        .as_chunks::<3>()
        .0
        .iter()
        .map(|tri| {
            let [a, b, c] = tri.map(|i| Vec3::from_array(m_comb.vertices[i as usize].position));
            let n = (b - a).cross(c - a);
            assert!(n.y > 0.0);
            0.5 * n.length()
        })
        .sum();
    assert!((comb_end_area - 19.0).abs() < 1e-3);
    // All 3 comb slot interiors must remain empty.
    for slot_x in [1.5_f32, 3.5, 5.5] {
        let hits = comb_end_tris
            .as_chunks::<3>()
            .0
            .iter()
            .filter(|tri| {
                let [a, b, c] = tri.map(|i| Vec3::from_array(m_comb.vertices[i as usize].position));
                point_in_xz_tri((slot_x, 2.5), a, b, c)
            })
            .count();
        assert_eq!(hits, 0, "comb slot x={slot_x} covered");
    }

    let tri_lo = [Vec3::ZERO, Vec3::X, -Vec3::Z];
    let tri_hi = tri_lo.map(|p| p + Vec3::Y);
    let m_tri = build_loft(&[smooth(&tri_lo), smooth(&tri_hi)], ear_capped()).unwrap();
    assert_eq!(m_tri.vertices.len(), 2 * 4 + 2 * 3);
    assert_eq!(m_tri.indices.len(), 3 * 6 + 2 * 3);
    assert!((volume(&m_tri) - 0.5).abs() < 1e-5);

    // 4. Tilted oblique 3D plane translated far from origin (`1000, -500, 250`).
    let l_shape = [(0., 0.), (4., 0.), (4., 1.), (1., 1.), (1., 3.), (0., 3.)];
    let rot = scrim_math::spatial::quat_mul(
        scrim_math::spatial::quat_from_rotation_x(0.65),
        scrim_math::spatial::quat_from_rotation_z(-0.51),
    );
    let offset = Vec3::new(1000.0, -500.0, 250.0);
    let n_up = scrim_math::spatial::quat_rotate_vec3(rot, Vec3::Y);
    let tilt_lo: Vec<Vec3> = l_shape
        .iter()
        .map(|&(x, z)| offset + scrim_math::spatial::quat_rotate_vec3(rot, Vec3::new(x, 0., -z)))
        .collect();
    let tilt_hi: Vec<Vec3> = tilt_lo.iter().map(|&p| p + n_up * 2.0).collect();
    let m_tilt = build_loft(
        &[smooth(&tilt_lo), smooth(&tilt_hi)],
        LoftOptions {
            v_mode: LoftVMode::ArcLength,
            ..ear_capped()
        },
    )
    .unwrap();
    let cap_end_verts = &m_tilt.vertices[(2 * 7 + 6)..];
    for v in cap_end_verts {
        assert!((Vec3::from_array(v.normal) - n_up).length() < 1e-4);
    }
    let end_tris = &m_tilt.indices[(6 * 6 + 4 * 3)..];
    let end_area: f32 = end_tris
        .as_chunks::<3>()
        .0
        .iter()
        .map(|tri| {
            let [a, b, c] = tri.map(|i| Vec3::from_array(m_tilt.vertices[i as usize].position));
            tri_area_3d(a, b, c)
        })
        .sum();
    // L-shape area = 4*1 + 1*2 = 6.0.
    assert!((end_area - 6.0).abs() < 1e-3, "tilted L area={end_area}");

    // 5. Wide dynamic range (`1e-40` to `1e16`) on concave L-shape with exact f64 area & winding checks.
    for scale in [1.0e-40_f32, 1.0e-22, 1.0, 1.0e16] {
        let lo: Vec<Vec3> = l_shape
            .iter()
            .map(|&(x, z)| Vec3::new(x * scale, 0., -z * scale))
            .collect();
        let hi: Vec<Vec3> = lo.iter().map(|&p| p + Vec3::Y * scale).collect();
        let m = build_loft(&[smooth(&lo), smooth(&hi)], ear_capped()).unwrap();
        assert_eq!(m.vertices[2 * 7 + 6].normal, [0., 1., 0.]);
        for v in &m.vertices {
            assert!((Vec3::from_array(v.normal).length() - 1.0).abs() < 1e-5);
        }
        let s64 = f64::from(scale);
        let mut norm_area = 0.0_f64;
        for tri in m.indices[(6 * 6 + 4 * 3)..].as_chunks::<3>().0 {
            let [a, b, c] =
                tri.map(|i| m.vertices[i as usize].position.map(|v| f64::from(v) / s64));
            let n = cross(
                [b[0] - a[0], b[1] - a[1], b[2] - a[2]],
                [c[0] - a[0], c[1] - a[1], c[2] - a[2]],
            );
            assert!(n[1] > 0.0, "scale={scale} inverted cap triangle: {n:?}");
            norm_area += 0.5 * dot(n, n).sqrt();
        }
        assert!(
            (norm_area - 6.0).abs() < 1e-4,
            "scale={scale} normalized L area={norm_area}"
        );
    }

    // 6. End-to-end MAX_EAR_CLIP_RING_POINTS + 1 boundary: rejected when capped, accepted uncapped.
    let big_n = MAX_EAR_CLIP_RING_POINTS + 1;
    let big_lo: Vec<Vec3> = (0..big_n)
        .map(|k| {
            let (s, c) = dmath::sin_cos(k as f32 * std::f32::consts::TAU / big_n as f32);
            Vec3::new(c, 0., -s)
        })
        .collect();
    let big_hi: Vec<Vec3> = big_lo.iter().map(|&p| p + Vec3::Y).collect();
    assert!(invalid(&[smooth(&big_lo), smooth(&big_hi)], ear_capped()).contains("limit"));
    build_loft(
        &[smooth(&big_lo), smooth(&big_hi)],
        LoftOptions {
            cap_mode: LoftCapMode::EarClip,
            ..Default::default()
        },
    )
    .unwrap();

    // 7. Standalone `segments_intersect_or_touch` bbox pad agrees with `point_on_segment2`.
    assert!(point_on_segment2(
        [1.0 + 1.5e-10, 0.0],
        [-1.0, 0.0],
        [1.0, 0.0]
    ));
    assert!(segments_intersect_or_touch(
        [-1.0, 0.0],
        [1.0, 0.0],
        [1.0 + 1.5e-10, 0.0],
        [1.0 + 1.5e-10, 0.5],
    ));

    // 8. Valid f32-rounded tilted 256-gon and tilted collinear-midpoint squares at origin and
    // world offset (1000, -500, 250) must not be falsely rejected by per-triangle 3D normal checks.
    let tilt_u = Vec3::new(0.8, 0.6, 0.0);
    let tilt_v = Vec3::new(-0.36, 0.48, 0.8);
    let tilt_n = tilt_u.cross(tilt_v);
    let world_off = Vec3::new(1000.0, -500.0, 250.0);
    let ngon_n = 256usize;
    let tilted_ngon: Vec<Vec3> = (0..ngon_n)
        .map(|k| {
            let (s, c) = dmath::sin_cos(k as f32 * std::f32::consts::TAU / ngon_n as f32);
            world_off + tilt_u * c + tilt_v * s
        })
        .collect();
    let tilted_ngon_top: Vec<Vec3> = tilted_ngon.iter().map(|&p| p + tilt_n).collect();
    let ngon_mesh = build_loft(
        &[smooth(&tilted_ngon), smooth(&tilted_ngon_top)],
        ear_capped(),
    )
    .unwrap();
    ngon_mesh.validate("tilted_256gon").unwrap();
    assert_eq!(ngon_mesh.indices.len(), (ngon_n * 2 + 2 * (ngon_n - 2)) * 3);

    for off in [Vec3::ZERO, world_off] {
        let sub_sq: Vec<Vec3> = [(0., 0.), (0.5, 0.), (1., 0.), (1., 1.), (0., 1.)]
            .iter()
            .map(|&(x, y)| off + tilt_u * x + tilt_v * y)
            .collect();
        let sub_sq_top: Vec<Vec3> = sub_sq.iter().map(|&p| p + tilt_n).collect();
        let m = build_loft(&[smooth(&sub_sq), smooth(&sub_sq_top)], ear_capped()).unwrap();
        m.validate("tilted_collinear_sq").unwrap();
        assert_eq!(
            m.indices.len(),
            (sub_sq.len() * 2 + 2 * (sub_sq.len() - 2)) * 3
        );
    }

    // 9. Final-quad diagonal selection avoids stranding a near-collinear sliver triangle.
    let bowed_quad = [
        Vec3::new(0., 0., 0.),
        Vec3::new(0.5, 0., 1.0e-4),
        Vec3::new(1., 0., 0.),
        Vec3::new(0., 0., -1.),
    ];
    let bowed_top = bowed_quad.map(|p| p + Vec3::Y);
    let bowed_mesh = build_loft(
        &[smooth(&bowed_quad), smooth(&bowed_top)],
        LoftOptions {
            cap_end: true,
            cap_mode: LoftCapMode::EarClip,
            ..Default::default()
        },
    )
    .unwrap();
    let cap_start_idx = bowed_quad.len() * 2 * 3;
    assert_eq!(bowed_mesh.indices.len(), cap_start_idx + 2 * 3);
    for &[i0, i1, i2] in bowed_mesh.indices[cap_start_idx..].as_chunks::<3>().0 {
        let a = Vec3::from_array(bowed_mesh.vertices[i0 as usize].position);
        let b = Vec3::from_array(bowed_mesh.vertices[i1 as usize].position);
        let c = Vec3::from_array(bowed_mesh.vertices[i2 as usize].position);
        let area = 0.5 * (b - a).cross(c - a).length();
        assert!(
            area > 0.2,
            "final-quad ear-clip emitted sliver triangle with area={area}"
        );
    }
}

#[test]
fn ear_clip_rejects_bow_ties_pentagrams_non_planar_pinches_spikes_and_t_junctions() {
    let check_bad = |ring: &[Vec3], expected_substr: &str| {
        let top: Vec<Vec3> = ring.iter().map(|&p| p + Vec3::Y).collect();
        let rows = [smooth(ring), smooth(&top)];
        let msg = invalid(&rows, ear_capped());
        assert!(
            msg.contains("section 0") && msg.contains(expected_substr),
            "expected `{expected_substr}` in `{msg}`"
        );
    };

    // 1. Symmetric bow-tie (zero signed area).
    check_bad(&[Vec3::X, -Vec3::Z, Vec3::Z, -Vec3::X], "signed area");

    // 2. Asymmetric bow-tie (nonzero signed area, crossing edges 1 and 3).
    check_bad(
        &[
            Vec3::new(0., 0., 0.),
            Vec3::new(4., 0., 0.),
            Vec3::new(4., 0., -4.),
            Vec3::new(1., 0., 1.),
            Vec3::new(0., 0., 1.),
        ],
        "self-intersecting",
    );

    // 3. Self-crossing pentagram star.
    let pent = oval::<5>(0., 0., 1.);
    let pentagram = [0, 2, 4, 1, 3].map(|i| pent[i]);
    check_bad(&pentagram, "self-intersecting");

    // 4. Non-planar rings: global saddle, high-aspect 1000:1 bent flaps (axis-aligned & tilted),
    // and localized raised tooth (at origin and horizontally translated to x = 5000).
    check_bad(
        &[
            Vec3::new(0., 0.0, 0.),
            Vec3::new(2., 0.2, 0.),
            Vec3::new(2., 0.0, -2.),
            Vec3::new(0., 0.2, -2.),
        ],
        "non-planar",
    );
    for bend_y in [100.0_f32, 2.0, 0.1] {
        check_bad(
            &[
                Vec3::new(0., 0., 0.),
                Vec3::new(1000., 0., 0.),
                Vec3::new(1000., bend_y, -1.),
                Vec3::new(0., 0., -1.),
            ],
            "non-planar",
        );
    }
    let tilt_u = Vec3::new(0.8, 0.6, 0.0);
    let tilt_v = Vec3::new(-0.36, 0.48, 0.8);
    let tilt_n = tilt_u.cross(tilt_v);
    let tilted_flap = [
        Vec3::ZERO,
        tilt_u * 1000.0,
        tilt_u * 1000.0 + tilt_v + tilt_n * 0.1,
        tilt_v,
    ];
    let tilted_flap_top = tilted_flap.map(|p| p + tilt_n);
    assert!(
        invalid(
            &[smooth(&tilted_flap), smooth(&tilted_flap_top)],
            ear_capped()
        )
        .contains("non-planar")
    );
    for dx in [0.0_f32, 5000.0] {
        check_bad(
            &[
                Vec3::new(dx, 0., 0.),
                Vec3::new(dx + 10., 0., 0.),
                Vec3::new(dx + 10., 0., -10.),
                Vec3::new(dx + 5.001, 0., -10.),
                Vec3::new(dx + 5.0, 0.008, -9.99),
                Vec3::new(dx + 4.999, 0., -10.),
                Vec3::new(dx, 0., -10.),
            ],
            "non-planar",
        );
    }

    // 5. Pinched figure-8 touching at a duplicate non-adjacent vertex.
    check_bad(
        &[
            Vec3::new(0., 0., 0.),
            Vec3::new(2., 0., 0.),
            Vec3::new(1., 0., -1.),
            Vec3::new(2., 0., -2.),
            Vec3::new(0., 0., -2.),
            Vec3::new(1., 0., -1.),
        ],
        "pinched",
    );

    // 6. T-junction (non-adjacent vertex touching an edge interior).
    check_bad(
        &[
            Vec3::new(0., 0., 0.),
            Vec3::new(4., 0., 0.),
            Vec3::new(4., 0., -3.),
            Vec3::new(2., 0., 0.),
            Vec3::new(0., 0., -3.),
        ],
        "self-intersecting",
    );

    // 7. 180-degree folded spike / hairpin slit (`(1, 0) -> (3, 0) -> (1.5, 0)` folds back).
    check_bad(
        &[
            Vec3::new(0., 0., 0.),
            Vec3::new(1., 0., 0.),
            Vec3::new(3., 0., 0.),
            Vec3::new(1.5, 0., 0.),
            Vec3::new(1.5, 0., -2.),
            Vec3::new(0., 0., -2.),
        ],
        "180-degree",
    );

    // 8. Collapsed zero-length edge on a non-first edge (`edge 2`).
    check_bad(
        &[
            Vec3::new(0., 0., 0.),
            Vec3::new(2., 0., 0.),
            Vec3::new(2., 0., -2.),
            Vec3::new(2., 0., -2.),
            Vec3::new(0., 0., -2.),
        ],
        "collapsed zero-length edge",
    );

    // 9. Valid start section paired with non-planar end section reports `section 1`.
    let good = [
        Vec3::new(0., 0., 0.),
        Vec3::new(2., 0., 0.),
        Vec3::new(2., 0., -2.),
        Vec3::new(0., 0., -2.),
    ];
    let warped = [
        Vec3::new(0., 1.0, 0.),
        Vec3::new(2., 1.2, 0.),
        Vec3::new(2., 1.0, -2.),
        Vec3::new(0., 1.2, -2.),
    ];
    let msg = invalid(
        &[smooth(&good), smooth(&warped)],
        LoftOptions {
            cap_end: true,
            cap_mode: LoftCapMode::EarClip,
            ..Default::default()
        },
    );
    assert!(
        msg.contains("section 1") && msg.contains("non-planar"),
        "{msg}"
    );
}
