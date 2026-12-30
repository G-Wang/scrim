//! Integration tests for `solve_two_bone_paired_socket_ik` and `TwoSocketIkResult` (Issue #246).
#![forbid(unsafe_code)]

use scrim_anim::{
    Bone, LocalPose, MAX_ANIM_COORD, ModelPose, Skeleton, SocketIkTarget, Trs, TwoSocketIkResult,
    WristTwistLimit, solve_two_bone_paired_socket_ik, solve_two_bone_socket_ik,
};
use scrim_math::{
    glam::{Quat, Vec3},
    spatial::{
        quat_from_rotation_x as rx, quat_from_rotation_y as ry, quat_from_rotation_z as rz,
        quat_mul,
    },
};

type Pair = (Skeleton, LocalPose, ModelPose);
const Z: [f32; 3] = [0.0; 3];
const PL: Vec3 = Vec3::new(0.56, 1.0, 0.0);
const PR: Vec3 = Vec3::new(-0.56, 1.0, 0.0);
const DE: [f32; 4] = [0.35, 0.15, 0.35, 0.15];
const DA: [f32; 4] = [0.4, 0.2, 0.4, 0.4];
const DN: [f32; 4] = [0.1, 0.1, 0.7, 0.1];
const PX: fn(f32) -> [f32; 3] = |x| [x, 0.0, 0.0];
const PZ: fn(f32) -> [f32; 3] = |z| [0.0, 0.0, z];

fn rig() -> Pair {
    let s = Skeleton::humanoid_biped("handle");
    let (l, mut m) = (s.bind_local_pose(), ModelPose::default());
    s.eval_model_pose(&l, &mut m);
    (s, l, m)
}

fn mk(r: [f32; 3], a: [f32; 3], b: [f32; 3], d: [f32; 4]) -> Pair {
    let bn = |n, p, t| Bone::new(n, p, Trs::from_translation(Vec3::from_array(t)));
    let s = Skeleton::new(
        "p",
        vec![
            bn("r", None, r),
            bn("ua", Some(0), a),
            bn("ma", Some(1), [0.0, -d[0], 0.0]),
            bn("ea", Some(2), [0.0, -d[1], 0.0]),
            bn("ub", Some(0), b),
            bn("mb", Some(4), [0.0, -d[2], 0.0]),
            bn("eb", Some(5), [0.0, -d[3], 0.0]),
        ],
    )
    .unwrap();
    let (l, mut m) = (s.bind_local_pose(), ModelPose::default());
    s.eval_model_pose(&l, &mut m);
    (s, l, m)
}

fn bits(t: &Trs) -> [u32; 10] {
    let (p, q, s) = (
        t.translation.to_array(),
        t.rotation.to_array(),
        t.scale.to_array(),
    );
    [p[0], p[1], p[2], q[0], q[1], q[2], q[3], s[0], s[1], s[2]].map(f32::to_bits)
}

fn eq_p(a: &[Trs], b: &[Trs]) {
    assert_eq!(a.len(), b.len());
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        assert_eq!(bits(x), bits(y), "bone {i}");
    }
}

fn eq3(a: Vec3, b: Vec3) {
    assert_eq!(
        a.to_array().map(f32::to_bits),
        b.to_array().map(f32::to_bits)
    );
}

fn near(a: f32, b: f32, tol: f32) {
    assert!((a - b).abs() < tol, "{a} vs {b}");
}

fn st(s: Trs, g: Trs, pole: Vec3, rw: f32) -> SocketIkTarget {
    SocketIkTarget {
        socket_local: s,
        target_model: g,
        pole_model: pole,
        pos_weight: 1.0,
        rot_weight: rw,
        max_stretch: 1.0,
        twist_limit: None,
    }
}

fn pt(p: [f32; 3], pole: Vec3) -> SocketIkTarget {
    st(Trs::IDENTITY, Trs::from_translation(p.into()), pole, 1.0)
}

fn wz(t: SocketIkTarget, pw: f32, rw: f32) -> SocketIkTarget {
    SocketIkTarget {
        pos_weight: pw,
        rot_weight: rw,
        ..t
    }
}

fn inv(
    s: &Skeleton,
    l: &LocalPose,
    m: &ModelPose,
    a: (usize, &SocketIkTarget),
    b: (usize, &SocketIkTarget),
    r: &TwoSocketIkResult,
) {
    let mut fk = ModelPose::default();
    s.eval_model_pose(l, &mut fk);
    eq_p(&fk.bones, &m.bones);
    let sa = Trs::compose(m.bones[a.0], a.1.socket_local)
        .canonicalized()
        .translation;
    let sb = Trs::compose(m.bones[b.0], b.1.socket_local)
        .canonicalized()
        .translation;
    assert_eq!(
        (
            r.first.reachable_socket.translation,
            r.second.reachable_socket.translation
        ),
        (sa, sb)
    );
    let sep = (sb.as_dvec3() - sa.as_dvec3())
        - (b.1.target_model.translation.as_dvec3() - a.1.target_model.translation.as_dvec3());
    near(r.spacing_error_m, sep.length() as f32, 1e-6);
    assert!(if r.reach_sets_intersect {
        r.reach_gap_m.to_bits() == 0
    } else {
        r.reach_gap_m > 0.0 && r.reach_gap_m.is_finite()
    });
    for x in [
        r.common_translation.x,
        r.common_translation.y,
        r.common_translation.z,
        r.reach_gap_m,
        r.spacing_error_m,
    ] {
        assert!(x.is_finite() && x.to_bits() != (-0.0_f32).to_bits());
    }
}

fn sym(
    p: &Pair,
    a: (usize, &SocketIkTarget),
    b: (usize, &SocketIkTarget),
) -> (TwoSocketIkResult, LocalPose, ModelPose) {
    let (mut la, mut ma, mut lb, mut mb) = (p.1.clone(), p.2.clone(), p.1.clone(), p.2.clone());
    let rab = solve_two_bone_paired_socket_ik(&p.0, &mut la, &mut ma, a.0, a.1, b.0, b.1).unwrap();
    let rba = solve_two_bone_paired_socket_ik(&p.0, &mut lb, &mut mb, b.0, b.1, a.0, a.1).unwrap();
    inv(&p.0, &la, &ma, a, b, &rab);
    inv(&p.0, &lb, &mb, b, a, &rba);
    eq3(rab.common_translation, rba.common_translation);
    assert_eq!(rab.reach_sets_intersect, rba.reach_sets_intersect);
    assert_eq!(rab.reach_gap_m.to_bits(), rba.reach_gap_m.to_bits());
    assert_eq!(rab.spacing_error_m.to_bits(), rba.spacing_error_m.to_bits());
    assert_eq!((rab.first, rab.second), (rba.second, rba.first));
    eq_p(&la.bones, &lb.bones);
    eq_p(&ma.bones, &mb.bones);
    (rab, la, ma)
}

fn run(d: [f32; 4], pa: [f32; 3], pb: [f32; 3], pole: Vec3) -> TwoSocketIkResult {
    let (ta, tb) = (pt(pa, pole), pt(pb, pole));
    sym(&mk(Z, Z, Z, d), (3, &ta), (6, &tb)).0
}

fn ok(r: &TwoSocketIkResult, pe: f32, se: f32) {
    assert!(
        r.reach_sets_intersect && r.reach_gap_m == 0.0 && r.spacing_error_m < se,
        "{r:?}"
    );
    assert!(
        r.first.position_error < pe && r.second.position_error < pe,
        "{r:?}"
    );
}

#[test]
fn issue_246_handle_regression_and_zero_active_parity() {
    let p = rig();
    let (palm, half) = (Vec3::Z * 0.082, Vec3::X * 0.146);
    let m = (p.2.bones[6].translation + p.2.bones[9].translation) * 0.5
        + Vec3::new(0.265, -0.1, 0.491)
        + palm;
    let p0 = Trs::from_translation(palm);
    let ta = st(p0, Trs::from_translation(m + half), PL, 1.0);
    let tb = st(p0, Trs::from_translation(m - half), PR, 1.0);
    let (mut il, mut im) = (p.1.clone(), p.2.clone());
    let ia = solve_two_bone_socket_ik(&p.0, &mut il, &mut im, 8, &ta).unwrap();
    let ib = solve_two_bone_socket_ik(&p.0, &mut il, &mut im, 11, &tb).unwrap();
    assert!(
        (ia.reachable_socket
            .translation
            .distance(ib.reachable_socket.translation)
            - 0.292)
            .abs()
            > 0.015
    );
    assert!(!ia.reach_limited && ib.reach_limited);
    // Boundary 1 m solve: f32 rounding may set `reach_limited = true`; check intersect & errors.
    let r = sym(&p, (8, &ta), (11, &tb)).0;
    ok(&r, 1e-4, 1e-4);
    assert!(r.common_translation.length() > 0.03 && r.common_translation.length() < 0.04);
    assert!(r.first.stretch_error < 1e-5 && r.second.stretch_error < 1e-5);
    near(
        r.first
            .reachable_socket
            .translation
            .distance(r.second.reachable_socket.translation),
        0.292,
        1e-4,
    );
    let za = st(
        Trs::from_tr(palm, rz(0.21)),
        Trs::from_tr(Vec3::new(0.146, 1.22, 0.313), rx(-0.17)),
        PL,
        1.0,
    );
    let zb = st(
        Trs::from_tr(palm, rz(-0.19)),
        Trs::from_tr(Vec3::new(-0.146, 1.22, 0.313), rx(-0.17)),
        PR,
        1.0,
    );
    let r0 = sym(&p, (8, &za), (11, &zb)).0;
    ok(&r0, 1e-5, 1e-5);
    eq3(r0.common_translation, Vec3::ZERO);
    let (mut zl, mut zm) = (p.1.clone(), p.2.clone());
    assert_eq!(
        r0.first,
        solve_two_bone_socket_ik(&p.0, &mut zl, &mut zm, 8, &za).unwrap()
    );
    assert_eq!(
        r0.second,
        solve_two_bone_socket_ik(&p.0, &mut zl, &mut zm, 11, &zb).unwrap()
    );
}

#[test]
fn kkt_one_and_two_active_circles_identical_shells_and_tangency() {
    let sh = |d, a, b, pole, e: [f32; 3]| {
        let r = run(d, a, b, pole);
        ok(&r, 1.5e-4, 1e-4);
        assert!(r.common_translation.distance(e.into()) < 1e-5, "{r:?}");
        if e == Z {
            eq3(r.common_translation, Vec3::ZERO);
        }
    };
    let rd = |d, a: [f32; 3], b: [f32; 3], pole, ra, rb| {
        let r = run(d, a, b, pole);
        ok(&r, 1e-4, 1e-4);
        near(
            (Vec3::from_array(a) + r.common_translation).length(),
            ra,
            1e-5,
        );
        if rb > 0.0 {
            near(
                (Vec3::from_array(b) + r.common_translation).length(),
                rb,
                1e-5,
            );
        }
        r
    };
    let (hs, ll, h0) = (0.25_f32 - 1e-4, 0.50_f32 + 1e-4, 0.50_f32 - 1e-4);
    sh(DA, PZ(0.7), PZ(0.4), Vec3::Z, PZ(0.5999 - 0.7));
    sh(DA, PZ(0.05), PZ(0.4), Vec3::Z, PZ(0.2001 - 0.05));
    sh(DE, PX(0.3), PX(0.3), Vec3::Z, Z);
    sh(DE, PX(0.7), PX(0.7), Vec3::Z, PX(0.4999 - 0.7));
    sh([0.25; 4], Z, PX(h0 + h0), Vec3::Z, PX(-h0));
    // Centers at `ll` and `hs` avoid f32 subtraction rounding (exact f64 `dist == ll - hs`).
    sh(
        [0.125, 0.125, 0.6, 0.1],
        PX(ll),
        PX(hs),
        Vec3::Z,
        PX(-ll - hs),
    );
    // Zero-thickness lo == hi == 0.5 retains solve_two_bone_ik's 1e-4 inset residual.
    sh([0.5, 1e-4, 0.5, 1e-4], PX(0.8), PX(0.8), Vec3::Z, PX(-0.3));
    rd(DE, PX(0.55), [0.0, 0.55, 0.0], Vec3::Y, 0.4999, 0.4999);
    let oi = rd(
        [0.55, 0.05, 0.25, 0.05],
        PX(-0.1),
        PX(-0.5),
        Vec3::Y,
        0.5001,
        0.2999,
    );
    assert!(oi.common_translation.y.abs() > 0.25);
    let ii = rd(
        [0.35, 0.15, 0.25, 0.05],
        PX(-0.1),
        PX(0.1),
        Vec3::Y,
        0.2001,
        0.2001,
    );
    near(
        ii.common_translation.length(),
        (0.2001_f32 * 0.2001 - 0.01).sqrt(),
        1e-5,
    );
    rd([0.55, 0.05, 0.25, 0.15], Z, PX(0.8), Vec3::Y, 0.5001, 0.0);
    rd(DE, Z, Z, Vec3::Z, 0.2001, 0.2001);
    // P0-1: 0.5*tol < dist <= tol dead zone (second case offsets X so f32 bone lengths stay exact).
    let (a1, b0) = (8_393_445.0 / 16_777_216.0, 1.0 / 4096.0);
    for (pb, tgt) in [
        ([0.0, 1.0 / 16_777_216.0, 0.0], [0.0, 100_000.0, 0.0]),
        ([3.0 / 33_554_432.0, 0.0, 0.0], [100_000.0, 0.0, 0.0]),
    ] {
        let t = pt(tgt, Vec3::Z);
        let r = sym(&mk(Z, Z, pb, [0.5, b0, a1, b0]), (3, &t), (6, &t)).0;
        assert!(r.reach_sets_intersect && r.reach_gap_m == 0.0, "{r:?}");
        near(
            (r.common_translation + Vec3::from(tgt)).length(),
            0.500_14,
            1e-2,
        );
        assert!(
            r.first.position_error < 1e-2 && r.second.position_error < 1e-2,
            "{r:?}"
        );
    }
    // Sterbenz Heron cancellation near internal tangency on a 2 m rig near the origin, plus
    // sub-ULP disjointness (`dist = 2^-22 - 2^-56 < s1.lo - s0.hi = 2^-22`).
    let two_m = |ub: [f32; 3]| {
        let d = [
            1.0,
            1.0 + 420.0 / 4_194_304.0,
            2.0 + 95.0 / 4_194_304.0,
            1.0 / 8192.0,
        ];
        let t = pt([0.01, 0.0, 0.0], Vec3::Z);
        sym(&mk(Z, Z, ub, d), (3, &t), (6, &t)).0
    };
    let rh = two_m([1.0 / 4_194_304.0, 0.0, 3.0 / 137_438_953_472.0]);
    assert!(
        rh.reach_sets_intersect
            && rh.reach_gap_m == 0.0
            && rh.common_translation.distance(Vec3::new(-2.01, 0.0, 0.0)) < 1e-3
            && (rh.common_translation.z - (-12.0 / 32_768.0)).abs() < 2e-6
            && rh.first.position_error < 1e-3
            && rh.second.position_error < 1e-3,
        "{rh:?}"
    );
    let rj = two_m([
        1.0 / 4_194_304.0 - 1.0 / 35_184_372_088_832.0,
        0.0,
        4095.0 / 35_184_372_088_832.0,
    ]);
    let exp_gap = 1.0_f32 / 72_057_594_037_927_936.0; // 2^-56
    assert!(
        !rj.reach_sets_intersect && (rj.reach_gap_m - exp_gap).abs() < 1e-18,
        "{rj:?}"
    );
}

#[test]
fn disjoint_outer_nested_cavities_and_concentric_shells_return_ok_midpoint() {
    let dj = |d, a, b, gap, conc| {
        let r = run(d, a, b, Vec3::Z);
        assert!(!r.reach_sets_intersect && r.first.reach_limited && r.second.reach_limited);
        near(r.reach_gap_m, gap, 1e-5);
        near(r.first.position_error, 0.5 * gap, 1e-4);
        near(r.second.position_error, 0.5 * gap, 1e-4);
        if conc {
            near(r.spacing_error_m, gap, 1e-4);
        }
        r
    };
    dj([0.1, 0.1, 0.2, 0.2], Z, PX(1.0), 1.0 - 0.5998, false);
    let r1 = dj(DN, PX(0.1), Z, 0.6001 - 0.2999, false);
    let r2 = dj(DN, PX(-0.1), Z, 0.6001 - 0.2999, false);
    eq3(
        r2.common_translation,
        Vec3::new(-r1.common_translation.x, 0.0, 0.0),
    );
    let rc = dj(DN, PX(-0.3), PX(-0.3), 0.6001 - 0.1999, true);
    let rz = dj(DN, Z, Z, 0.6001 - 0.1999, true);
    assert!(rc.common_translation.distance(Vec3::new(-0.1, 0.0, 0.0)) < 1e-5);
    assert!(rz.common_translation.distance(Vec3::new(0.4, 0.0, 0.0)) < 1e-5);
}

#[test]
fn non_unit_scale_partial_rot_and_large_origin_stretch_and_inner_reach() {
    let mut p = rig();
    p.1.bones[8].scale = Vec3::new(1.5, 1.0, 2.0);
    p.1.bones[11].scale = Vec3::new(0.8, 1.2, 1.4);
    p.0.eval_model_pose(&p.1, &mut p.2);
    let pr = quat_mul(ry(0.73), rx(-0.41));
    let tf = |x, y, z, q| Trs::from_tr(Vec3::new(x, y, z), q);
    let ta = st(
        tf(0.03, -0.02, 0.09, quat_mul(rz(0.35), rx(0.22))),
        tf(0.3, 1.38, 0.62, pr),
        Vec3::new(0.6, 1.0, 0.0),
        0.65,
    );
    let tb = st(
        tf(-0.02, 0.04, 0.07, quat_mul(ry(-0.28), rz(0.18))),
        tf(-0.05, 1.28, 0.58, quat_mul(pr, rz(0.4))),
        Vec3::new(-0.6, 1.0, 0.0),
        0.3,
    );
    let (rp, pl, pm) = sym(&p, (8, &ta), (11, &tb));
    ok(&rp, 1e-4, 1e-4);
    let (mut sa, mut sb, mut sl, mut sm) = (ta, tb, p.1.clone(), p.2.clone());
    sa.target_model.translation += rp.common_translation;
    sb.target_model.translation += rp.common_translation;
    assert_eq!(
        rp.first,
        solve_two_bone_socket_ik(&p.0, &mut sl, &mut sm, 8, &sa).unwrap()
    );
    assert_eq!(
        rp.second,
        solve_two_bone_socket_ik(&p.0, &mut sl, &mut sm, 11, &sb).unwrap()
    );
    eq_p(&pl.bones, &sl.bones);
    eq_p(&pm.bones, &sm.bones);
    // 10 m and 100 m origins: outer, inner, and stretch (do not assume reach_limited == false).
    for x in [10.0, 100.0] {
        let lp = mk(
            PX(x),
            [0.2, 1.5, 0.0],
            [-0.2, 1.5, 0.0],
            [0.3, 0.26, 0.3, 0.26],
        );
        let t1 = pt([x + 0.32, 1.45, 0.53], Vec3::new(x + 0.6, 1.0, 0.0));
        let t2 = pt([x - 0.08, 1.45, 0.53], Vec3::new(x - 0.6, 1.0, 0.0));
        let ro = sym(&lp, (3, &t1), (6, &t2)).0;
        ok(&ro, 1e-4, 1e-4);
        assert!(ro.first.stretch_error < 2e-5 && ro.second.stretch_error < 2e-5);
        let ms = |t| SocketIkTarget {
            max_stretch: 1.0 + 5e-7,
            ..t
        };
        assert_eq!(sym(&lp, (3, &ms(t1)), (6, &ms(t2))).0, ro);
        let ri = sym(
            &lp,
            (3, &pt([x + 0.2, 1.5, 0.01], Vec3::new(x + 0.6, 1.5, 1.0))),
            (6, &pt([x - 0.2, 1.5, 0.3], Vec3::new(x - 0.6, 1.5, 1.0))),
        )
        .0;
        ok(&ri, 1e-4, 1e-4);
        assert!(ri.common_translation.distance(Vec3::new(0.0, 0.0, 0.0301)) < 2e-4);
        let (mut s1, mut s2) = (
            SocketIkTarget {
                max_stretch: 1.2,
                ..t1
            },
            SocketIkTarget {
                max_stretch: 1.2,
                ..t2
            },
        );
        s1.target_model.translation.z += 0.1;
        s2.target_model.translation.z += 0.1;
        let rs = sym(&lp, (3, &s1), (6, &s2)).0;
        ok(&rs, 1.5e-4, 1e-4);
        assert!(rs.second.stretch_error > 0.01);
        s1.target_model.translation.z += 0.12;
        let rs2 = sym(&lp, (3, &s1), (6, &s2)).0;
        ok(&rs2, 1.5e-4, 1.5e-4);
        assert!(rs2.common_translation.length() > 0.05 && rs2.first.stretch_error > 0.05);
    }
}

#[test]
fn pos_weight_zero_twist_residual_and_partial_weight() {
    let p = rig();
    let far = wz(pt([10.0, 1.2, 0.0], PL), 0.0, 0.0);
    let tb = pt([-0.2, 1.25, 0.35], PR);
    let (mut zl, mut zm) = (p.1.clone(), p.2.clone());
    zl.bones[0].translation.x = -0.0;
    p.0.eval_model_pose(&zl, &mut zm);
    let (ol, om, tb0) = (zl.clone(), zm.clone(), wz(tb, 0.0, 0.0));
    let r0 = solve_two_bone_paired_socket_ik(&p.0, &mut zl, &mut zm, 8, &far, 11, &tb0).unwrap();
    inv(&p.0, &zl, &zm, (8, &far), (11, &tb0), &r0);
    assert!(r0.reach_sets_intersect && r0.reach_gap_m == 0.0);
    eq3(r0.common_translation, Vec3::ZERO);
    eq_p(&zl.bones, &ol.bones);
    eq_p(&zm.bones, &om.bones);
    let fp = mk(PX(MAX_ANIM_COORD - 1.0), Z, Z, [0.5; 4]);
    let hi = wz(
        pt(PX(MAX_ANIM_COORD), Vec3::new(MAX_ANIM_COORD, 0.0, 1.0)),
        0.0,
        1.0,
    );
    let lo = wz(pt(PX(-MAX_ANIM_COORD), Vec3::Z), 0.0, 1.0);
    eq3(
        sym(&fp, (3, &hi), (6, &lo)).0.common_translation,
        Vec3::ZERO,
    );
    let (rr, pl, pm) = sym(&p, (8, &far), (11, &tb));
    eq3(rr.common_translation, Vec3::ZERO);
    assert!(rr.reach_sets_intersect && rr.second.position_error < 1e-5);
    let (mut il, mut im) = (p.1.clone(), p.2.clone());
    assert_eq!(
        rr.second,
        solve_two_bone_socket_ik(&p.0, &mut il, &mut im, 11, &tb).unwrap()
    );
    eq_p(&pl.bones, &il.bones);
    eq_p(&pm.bones, &im.bones);
    let cp = mk(Z, Z, Z, DE);
    let ro = sym(&cp, (3, &far), (6, &pt(PZ(0.8), Vec3::Y))).0;
    assert!(ro.reach_sets_intersect && ro.reach_gap_m == 0.0 && ro.second.position_error < 1e-4);
    assert!(
        ro.common_translation
            .distance(Vec3::new(0.0, 0.0, 0.4999 - 0.8))
            < 1e-5
    );
    let rt = sym(&cp, (3, &far), (6, &pt(Z, Vec3::Y))).0;
    assert!(rt.common_translation.distance(Vec3::new(0.2001, 0.0, 0.0)) < 1e-5);
    let ra0 = SocketIkTarget {
        target_model: Trs::from_tr([0.0, 10.0, 0.0].into(), rx(0.7)),
        ..wz(pt([0.0, 10.0, 0.0], Vec3::Z), 0.0, 1.0)
    };
    let (rr1, rl1, rm1) = sym(&cp, (3, &ra0), (6, &pt(PZ(0.8), Vec3::Y)));
    assert!(rr1.common_translation.length() > 0.2 && rr1.first.angle_error_rad < 1e-4);
    eq_p(&rl1.bones[1..3], &cp.1.bones[1..3]);
    let mut sa0 = ra0;
    sa0.target_model.translation += rr1.common_translation;
    let (mut sl, mut sm) = (cp.1.clone(), cp.2.clone());
    assert_eq!(
        rr1.first,
        solve_two_bone_socket_ik(&cp.0, &mut sl, &mut sm, 3, &sa0).unwrap()
    );
    eq_p(&rl1.bones[1..4], &sl.bones[1..4]);
    eq_p(&rm1.bones[1..4], &sm.bones[1..4]);
    let lim = Some(WristTwistLimit {
        axis_local: Vec3::X,
        max_angle_rad: 0.1,
        preferred_angle_rad: -1.5,
    });
    let ga = Trs::from_tr(
        p.2.bones[6].translation + Vec3::new(0.0, -0.66, 0.0),
        rx(core::f32::consts::FRAC_PI_2),
    );
    let gb = Trs::from_tr(
        p.2.bones[9].translation + Vec3::new(0.0, -0.2, 0.35),
        Quat::IDENTITY,
    );
    let tw_a = SocketIkTarget {
        twist_limit: lim,
        ..st(Trs::from_translation(Vec3::Z * 0.12), ga, PL, 1.0)
    };
    let tw_b = st(Trs::from_translation(Vec3::Z * 0.082), gb, PR, 1.0);
    let rtw = sym(&p, (8, &tw_a), (11, &tw_b)).0;
    assert!(
        rtw.first.twist_limited && (rtw.first.position_error > 1e-3 || rtw.spacing_error_m > 1e-3)
    );
    let (pa, pb) = (
        SocketIkTarget {
            twist_limit: None,
            ..wz(tw_a, 0.5, 1.0)
        },
        wz(tw_b, 0.5, 1.0),
    );
    let rp = sym(&p, (8, &pa), (11, &pb)).0;
    assert!(
        rp.first.position_error > 0.01
            && rp.second.position_error > 0.01
            && rp.spacing_error_m > 0.001
    );
}

#[test]
fn atomic_validation_rejects_aliasing_dependencies_invalid_inputs_and_overflow() {
    let p = rig();
    let (oa, ob) = (pt([0.2, 1.3, 0.3], PL), pt([-0.2, 1.3, 0.3], PR));
    let rej = |sk: &Skeleton,
               mut a: LocalPose,
               mut b: ModelPose,
               ea,
               ta: &SocketIkTarget,
               eb,
               tb: &SocketIkTarget| {
        let (ol, om) = (a.clone(), b.clone());
        let e = solve_two_bone_paired_socket_ik(sk, &mut a, &mut b, ea, ta, eb, tb).unwrap_err();
        assert_eq!(e.code, "E-ANIM");
        eq_p(&a.bones, &ol.bones);
        eq_p(&b.bones, &om.bones);
        e.message
    };
    let rj = |ea, ta, eb, tb| rej(&p.0, p.1.clone(), p.2.clone(), ea, ta, eb, tb);
    for (ea, eb) in [
        (8, 8),
        (2, 8),
        (8, 2),
        (0, 11),
        (8, 0),
        (1, 11),
        (8, 1),
        (18, 11),
        (8, 18),
        (usize::MAX, 11),
        (8, usize::MAX),
    ] {
        rj(ea, &oa, eb, &ob);
    }
    rej(
        &p.0,
        LocalPose {
            bones: vec![Trs::IDENTITY; 17],
        },
        p.2.clone(),
        8,
        &oa,
        11,
        &ob,
    );
    rej(
        &p.0,
        p.1.clone(),
        ModelPose {
            bones: vec![Trs::IDENTITY; 19],
        },
        8,
        &oa,
        11,
        &ob,
    );
    let bs = Trs {
        scale: Vec3::new(1.0, 1.01, 1.0),
        ..Trs::IDENTITY
    };
    for bad in [
        SocketIkTarget {
            target_model: Trs::from_translation(Vec3::splat(f32::NAN)),
            ..oa
        },
        SocketIkTarget {
            target_model: Trs::from_translation(Vec3::splat(f32::INFINITY)),
            ..oa
        },
        SocketIkTarget {
            pole_model: Vec3::new(0.0, f32::NAN, 0.0),
            ..oa
        },
        SocketIkTarget {
            socket_local: bs,
            ..oa
        },
        SocketIkTarget {
            target_model: Trs::from_tr(Vec3::ZERO, Quat::from_xyzw(0.0, 0.0, 0.0, 0.0)),
            ..oa
        },
    ] {
        rej(&p.0, p.1.clone(), p.2.clone(), 8, &bad, 11, &ob);
        rej(&p.0, p.1.clone(), p.2.clone(), 8, &oa, 11, &bad);
    }
    let lb: Vec<_> = (0..6)
        .map(|i| {
            Bone::new(
                format!("b{i}"),
                (i > 0).then_some((i - 1) as u16),
                Trs::from_translation(Vec3::new(0.0, if i == 0 { 0.0 } else { -0.3 }, 0.0)),
            )
        })
        .collect();
    let lin = Skeleton::new("lin", lb).unwrap();
    let (ll, mut lm) = (lin.bind_local_pose(), ModelPose::default());
    lin.eval_model_pose(&ll, &mut lm);
    for (ea, eb, sub) in [
        (2, 3, "overlap"),
        (3, 2, "overlap"),
        (2, 5, "ancestor-descendant"),
        (5, 2, "ancestor-descendant"),
    ] {
        assert!(rej(&lin, ll.clone(), lm.clone(), ea, &oa, eb, &ob).contains(sub));
    }
    let mut sm = p.2.clone();
    sm.bones[11].translation = sm.bones[10].translation;
    rej(&p.0, p.1.clone(), sm, 8, &oa, 11, &ob);
    for (s, pw) in [(1.0_f32, 1.0), (1.0, 0.0), (-1.0, 1.0), (-1.0, 0.0)] {
        let fp = mk(PX(s * (MAX_ANIM_COORD - 0.1)), Z, Z, [0.5; 4]);
        let mp = Vec3::new(s * MAX_ANIM_COORD, 0.0, 1.0);
        let fa = wz(pt(PX(s * (MAX_ANIM_COORD - 0.05)), mp), pw, 1.0);
        let fb = pt(PX(s * (MAX_ANIM_COORD - 1.5)), mp);
        for (ea, ta, eb, tb) in [(3, &fa, 6, &fb), (6, &fb, 3, &fa)] {
            let msg = rej(&fp.0, fp.1.clone(), fp.2.clone(), ea, ta, eb, tb);
            for n in [
                "end bone 3",
                "target_model",
                "common_translation",
                "MAX_ANIM_COORD",
            ] {
                assert!(msg.contains(n), "{n}: {msg}");
            }
        }
    }
}
