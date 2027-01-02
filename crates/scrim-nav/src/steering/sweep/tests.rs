use super::*;
use crate::{NavBuildConfig, NavMeshBuilder, ObstacleShape, PolyInput, nearest_point};
use scrim_math::glam::Quat;

fn p(x: f32, z: f32) -> Vec3 {
    Vec3::new(x, 0., z)
}

#[test]
fn local_sweeps_leave_path_blockers_to_the_planner() -> Result<(), Error> {
    let mut path_post = ObstacleFootprint::from_pose(
        Vec3::ZERO,
        Quat::IDENTITY,
        ObstacleShape::Cylinder,
        Vec3::splat(0.125),
        true,
    );
    let start = p(-1., 0.);
    let end = p(1., 0.);
    let radius = 0.125;
    assert_eq!(
        flat(start, end, radius, &Obstacles::new(&[path_post], [radius]))?,
        end
    );
    let other = ObstacleFootprint::from_pose(
        p(2., 3.),
        Quat::IDENTITY,
        ObstacleShape::Cylinder,
        Vec3::splat(0.125),
        false,
    );
    assert_eq!(
        flat(
            start,
            end,
            radius,
            &Obstacles::new(&[path_post, other], [radius])
        )?,
        end
    );
    path_post.blocks_path = false;
    assert_eq!(
        flat(
            start,
            end,
            radius,
            &Obstacles::new(&[path_post, other], [radius])
        )?,
        p(-0.25, 0.)
    );
    // Leave an overlapping endpoint to the existing push-out solver.
    let inside = p(0.0625, 0.);
    assert_eq!(
        flat(
            start,
            inside,
            radius,
            &Obstacles::new(&[path_post], [radius])
        )?,
        inside
    );
    Ok(())
}

#[test]
fn a_post_on_a_wall_slide_stops_the_second_leg() -> Result<(), Error> {
    let mesh = NavMesh::from_polys(
        vec![p(-5., -5.), p(-5., 5.), p(5., 5.), p(5., -5.)],
        &[PolyInput::new(vec![0, 1, 2, 3])],
    )?;
    let a = NavAgent::new(0.25, 10.);
    let start = nearest_point(&mesh, p(4., -2.), 0.01, a.mask)?.unwrap();
    let obs = [ObstacleFootprint::from_pose(
        p(5., 0.5),
        Quat::IDENTITY,
        ObstacleShape::Cylinder,
        Vec3::splat(0.25),
        false,
    )];
    let q = on_surface(
        &mesh,
        start,
        p(8., 2.),
        &a,
        &Obstacles::new(&obs, [a.radius]),
    )?
    .pos;
    assert!(q.x > 4.99 && q.x <= 5. && q.z.abs() < 1e-4, "{q:?}");
    assert!(obs[0].push_out_xz(q, a.radius).is_none());
    Ok(())
}

#[test]
fn the_approach_to_a_wall_can_enter_the_margin_before_a_slide_crosses_the_post() -> Result<(), Error>
{
    let mesh = NavMesh::from_polys(
        vec![p(-5., -5.), p(-5., 5.), p(5., 5.), p(5., -5.)],
        &[PolyInput::new(vec![0, 1, 2, 3])],
    )?;
    let a = NavAgent::new(0.25, 10.);
    let start = nearest_point(&mesh, p(4., -2.), 0.01, a.mask)?.unwrap();
    let obs = [ObstacleFootprint::from_pose(
        p(4.9999, -0.75),
        Quat::IDENTITY,
        ObstacleShape::Cylinder,
        Vec3::splat(0.125),
        false,
    )];
    let q = on_surface(
        &mesh,
        start,
        p(8., 2.),
        &a,
        &Obstacles::new(&obs, [a.radius]),
    )?
    .pos;
    assert!(q.x > 4.8 && q.x < 5. && q.z < -1., "{q:?}");
    assert!(obs[0].push_out_xz(q, a.radius).is_none());
    Ok(())
}

#[test]
fn a_rounded_ramp_entry_must_still_be_clear_at_the_reprojected_height() -> Result<(), Error> {
    let ramp = |x: f32, z| Vec3::new(1000. + x, 0.5 * x, z);
    let mesh = NavMesh::from_polys(
        vec![ramp(-4., -1.), ramp(-4., 1.), ramp(4., 1.), ramp(4., -1.)],
        &[PolyInput::new(vec![0, 1, 2, 3])],
    )?;
    let a = NavAgent::new(0.125, 10.);
    let start = nearest_point(&mesh, ramp(-2., 0.), 0.1, a.mask)?.unwrap();
    let obs = [ObstacleFootprint::from_pose(
        Vec3::new(1000., 0.625, 0.),
        Quat::IDENTITY,
        ObstacleShape::Cylinder,
        Vec3::splat(0.125),
        false,
    )];
    let q = on_surface(
        &mesh,
        start,
        ramp(2., 0.),
        &a,
        &Obstacles::new(&obs, [a.radius]),
    )?
    .pos;
    assert!(q.x < 1000. && q.x > 999.99, "{q:?}");
    assert!(obs[0].push_out_xz(q, a.radius).is_none());
    Ok(())
}

#[test]
fn no_transfer_to_the_far_deck_through_a_mid_riser_beam() -> Result<(), Error> {
    let mut builder = NavMeshBuilder::new(NavBuildConfig {
        cell_size: 0.5,
        cell_height: 0.1,
        agent_radius: 0.4,
        agent_height: 1.8,
        max_climb: 1.5,
        max_slope_deg: 45.,
        max_cells: 16_384,
    });
    builder.add_ground_plane(0., 10., 0., 10., 0.)?;
    builder.add_box(
        Vec3::new(7.5, 0.7, 5.),
        Vec3::new(2.5, 0.7, 5.),
        Quat::IDENTITY,
    )?;
    let mesh = builder.build()?;
    let a = NavAgent::new(0.4, 5.);
    let obs = [ObstacleFootprint::from_pose(
        Vec3::new(5., 0.7, 5.),
        Quat::IDENTITY,
        ObstacleShape::Box,
        Vec3::new(0.25, 0.05, 1.),
        false,
    )];
    let candidates = Obstacles::new(&obs, [a.radius]);
    for step in [1., 0.06] {
        for up in [true, false] {
            let (x, sign, y) = if up {
                (5. - step, 1., 0.)
            } else {
                (5. + step, -1., 1.4)
            };
            let start = nearest_point(&mesh, Vec3::new(x, y, 5.), 0.01, a.mask)?.unwrap();
            let end = p(5. + step * sign, 5.);
            let clear = on_surface(&mesh, start, end, &a, &Obstacles::new(&[], [a.radius]))?;
            assert!((clear.pos.y - y).abs() > 1.3);
            let q = on_surface(&mesh, start, end, &a, &candidates)?;
            // The approach can cross other polygons on the same deck.
            assert_eq!(mesh.poly_surface_y(q.poly, q.pos.x, q.pos.z), q.pos.y);
            assert!((q.pos.y - y).abs() < 1e-5, "{up}, step {step}, {q:?}");
            assert_eq!(q.pos.x, 5.);
            assert_eq!(on_surface(&mesh, q, end, &a, &candidates)?.pos, q.pos);
        }
    }
    Ok(())
}

#[test]
fn the_surface_height_at_the_post_controls_a_ramp_crossing() -> Result<(), Error> {
    let ramp = |x: f32, z| Vec3::new(x, 0.5 * x, z);
    let mesh = NavMesh::from_polys(
        vec![ramp(-4., -1.), ramp(-4., 1.), ramp(4., 1.), ramp(4., -1.)],
        &[PolyInput::new(vec![0, 1, 2, 3])],
    )?;
    let a = NavAgent::new(0.125, 10.);
    let start = nearest_point(&mesh, ramp(-2., 0.), 0.1, a.mask)?.unwrap();
    for (height, expected) in [(-1., 2.), (0., -0.25), (0.71875, 2.), (1., 2.)] {
        let obs = [ObstacleFootprint::from_pose(
            Vec3::new(0., height, 0.),
            Quat::IDENTITY,
            ObstacleShape::Cylinder,
            Vec3::splat(0.125),
            false,
        )];
        let q = on_surface(
            &mesh,
            start,
            p(2., 0.),
            &a,
            &Obstacles::new(&obs, [a.radius]),
        )?
        .pos;
        assert!(q.distance(ramp(expected, 0.)) < 1e-5, "{height} {q:?}");
    }
    Ok(())
}

#[test]
fn ordered_index_finds_short_and_long_crossings() -> Result<(), Error> {
    let post = |x, z| {
        ObstacleFootprint::from_pose(
            p(x, z),
            Quat::IDENTITY,
            ObstacleShape::Cylinder,
            Vec3::splat(0.125),
            false,
        )
    };
    let mut posts = (0..64)
        .map(|i| post(((i % 16) * 8) as f32 - 60., 20.))
        .collect::<Vec<_>>();
    posts.push(post(0., 0.));
    let r = 0.125;
    let indexed = Obstacles::new(&posts, [r; 4]);
    let linear = Obstacles::new(&posts, [r]);
    assert!(indexed.is_indexed() && !linear.is_indexed());
    for d in [0.5, 1.5, 1.51, 24.] {
        let a = p(-d, 0.);
        let b = p(d, 0.);
        let q = flat(a, b, r, &indexed)?;
        assert_eq!(q, flat(a, b, r, &linear)?);
        assert!((q.x + 0.25).abs() < 1e-5, "{d} {q:?}");
    }
    Ok(())
}
