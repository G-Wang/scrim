//! Integrated crossings of local-only obstacles (#364).
use scrim_core::{
    App, Entity, Error, Sim, Transform,
    glam::{Quat, Vec3},
};
use scrim_nav::{NavAgent, NavConfig, NavMesh, NavObstacle, NavTelemetry, PolyInput};

fn p(x: f32, z: f32) -> Vec3 {
    Vec3::new(x, 0., z)
}

fn world(hz: u32) -> Result<Sim, Error> {
    let mut app = App::new();
    app.tick_hz = hz;
    app.plugin(&scrim_nav::PLUGIN);
    let s = app.build(&Default::default())?;
    s.world
        .try_opaque_mut::<NavMesh>()?
        .replace(NavMesh::from_polys(
            vec![p(-80., -40.), p(-80., 40.), p(80., 40.), p(80., -40.)],
            &[PolyInput::new(vec![0, 1, 2, 3])],
        )?);
    Ok(s)
}

fn walker(s: &mut Sim, pos: Vec3, radius: f32, speed: f32) -> Entity {
    let e = s.world.spawn();
    s.world.insert(e, Transform::from_translation(pos));
    let mut a = NavAgent::new(radius, speed).with_target(Vec3::new(65., pos.y, pos.z));
    a.velocity = p(speed, 0.);
    s.world.insert(e, a);
    e
}

fn post(s: &mut Sim, pos: Vec3, mut obs: NavObstacle) -> Entity {
    let e = s.world.spawn();
    s.world.insert(e, Transform::from_translation(pos));
    obs.blocks_path = false;
    s.world.insert(e, obs);
    e
}

fn position(s: &Sim, e: Entity) -> Vec3 {
    s.world.column::<Transform>().get(e).unwrap().translation
}

#[test]
fn a_clear_endpoint_cannot_skip_a_local_post() -> Result<(), Error> {
    for snap in [true, false] {
        for speed in [3., 15.] {
            let mut s = world(30)?;
            s.world.try_resource_mut::<NavConfig>()?.snap_to_surface = snap;
            let obstacle = post(&mut s, Vec3::ZERO, NavObstacle::cylinder(0.05, 1.));
            let e = walker(&mut s, p(-0.25, 0.), 0.1, speed);
            s.step()?;
            let q = position(&s, e);
            assert!(
                (q.x + 0.15).abs() <= 1e-6 && q.z == 0.,
                "{speed} m/s, snap={snap}: {q:?}"
            );
            let saved = s.snapshot();
            s.steps(4)?;
            let held = position(&s, e);
            assert!(held.x <= -0.15 + 1e-6);
            s.restore(&saved)?;
            s.steps(4)?;
            assert_eq!(position(&s, e), held);
            s.world
                .column_mut::<NavObstacle>()
                .get_mut(obstacle)
                .unwrap()
                .enabled = false;
            s.steps(12)?;
            assert!(position(&s, e).x > 0.);
        }
    }
    Ok(())
}

#[test]
fn nearest_entry_wins_in_either_insertion_order() -> Result<(), Error> {
    for reverse in [false, true] {
        let mut s = world(30)?;
        let mut posts = [
            (-0.3, NavObstacle::cuboid(0.05, 0.5, 0.2)),
            (0.4, NavObstacle::cylinder(0.15, 0.5)),
        ];
        if reverse {
            posts.reverse();
        }
        for (x, obs) in posts {
            post(&mut s, p(x, 0.), obs);
        }
        let e = walker(&mut s, p(-1., 0.), 0.1, 60.);
        s.step()?;
        assert!(
            (position(&s, e).x + 0.45).abs() < 1e-5,
            "{:?}",
            position(&s, e)
        );
    }
    Ok(())
}

#[test]
fn tangent_other_deck_disabled_and_caller_motion_remain_clear() -> Result<(), Error> {
    for (z, y, enabled, integrate) in [
        (0.25, 0., true, true),
        (0.1875, 0., true, true),
        (0., 3., true, true),
        (0., 0., false, true),
        (0., 0., true, false),
    ] {
        let mut s = world(30)?;
        let mut obs = NavObstacle::cylinder(0.125, 0.5);
        obs.enabled = enabled;
        post(&mut s, Vec3::new(0., y, z), obs);
        s.world
            .try_resource_mut::<NavConfig>()?
            .integrate_transforms = integrate;
        let e = walker(&mut s, p(-0.5, 0.), 0.125, 30.);
        s.step()?;
        assert_eq!(position(&s, e), p(if integrate { 0.5 } else { -0.5 }, 0.));
        assert_eq!(
            s.world.column::<NavAgent>().get(e).unwrap().velocity,
            p(30., 0.)
        );
    }
    Ok(())
}

#[test]
fn rotation_and_an_initial_overlap_allow_escape() -> Result<(), Error> {
    let mut s = world(30)?;
    let obstacle = post(&mut s, Vec3::ZERO, NavObstacle::cuboid(0.10, 1., 0.4));
    s.world
        .column_mut::<Transform>()
        .get_mut(obstacle)
        .unwrap()
        .rotation = Quat::from_xyzw(0., 0.6, 0., 0.8);
    let e = walker(&mut s, p(-1., 0.), 0.10, 60.);
    s.step()?;
    let q = position(&s, e);
    assert!(q.x >= -0.55 && q.x < -0.3 && q.z.abs() < 1e-5, "{q:?}");
    let mut s = world(30)?;
    post(&mut s, Vec3::ZERO, NavObstacle::cylinder(0.05, 1.));
    let e = walker(&mut s, p(0.025, 0.), 0.1, 15.);
    s.step()?;
    assert!(position(&s, e).x > 0.15);
    Ok(())
}

#[test]
fn a_long_stride_still_checks_interior_cells_on_sparse_rows() -> Result<(), Error> {
    // 4 walkers, 65 posts. Both indexed endpoint masks miss the center post.
    let mut s = world(2)?;
    for j in 0..64 {
        post(
            &mut s,
            p(((j % 16) * 8) as f32 - 60., 20.),
            NavObstacle::cylinder(0.05, 1.),
        );
    }
    post(&mut s, Vec3::ZERO, NavObstacle::cylinder(0.05, 1.));
    let e = walker(&mut s, p(-24., 0.), 0.1, 96.);
    for i in 1..=3 {
        walker(&mut s, p(-24., -7. * i as f32), 0.1, 96.);
    }
    s.step()?;
    assert_eq!(s.world.resource::<NavTelemetry>().active_obstacles, 65);
    let q = position(&s, e);
    assert!(q.x <= -0.15 + 1e-5 && q.x > -0.151, "{q:?}");
    Ok(())
}
