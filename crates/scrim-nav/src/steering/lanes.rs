//! Suffix Sweep. Each bit identifies one obstacle in its original order.
//! See proofs/SuffixSweep.lean for the ordered scan and rounding contract.
use super::{Error, ObstacleFootprint, Vec3};
use crate::types::ObstacleShape;

const WIDTH: usize = 64;
const STRIPES: usize = 16;
const MAX_RADIUS: f32 = 2.;

#[derive(Default)]
struct Block {
    x: [u64; STRIPES],
    z: [u64; STRIPES],
    always: u64,
    all: u64,
}

#[inline]
fn cell(x: f32) -> usize {
    ((x as i32 >> 3) as usize) & (STRIPES - 1)
}

#[inline]
fn neighbors(axis: &[u64; STRIPES], p: f32) -> u64 {
    let j = cell(p);
    axis[(j + STRIPES - 1) & (STRIPES - 1)] | axis[j] | axis[(j + 1) & (STRIPES - 1)]
}

// Validated cylinders have the same radius for both point tests.
fn indexed_post(obs: &ObstacleFootprint) -> bool {
    obs.kind == ObstacleShape::Cylinder && obs.half_extents.x <= 4.0
}

impl Block {
    fn new(items: &[ObstacleFootprint]) -> Self {
        let mut b = Self::default();
        for (i, obs) in items.iter().enumerate() {
            let bit = 1u64 << i;
            b.all |= bit;
            if indexed_post(obs) {
                b.x[cell(obs.center.x)] |= bit;
                b.z[cell(obs.center.z)] |= bit;
            } else {
                b.always |= bit;
            }
        }
        b
    }

    #[inline]
    fn near(&self, p: Vec3) -> u64 {
        if !p.is_finite() {
            return self.all;
        }
        self.always | (neighbors(&self.x, p.x) & neighbors(&self.z, p.z))
    }
}

pub(super) struct Obstacles<'a> {
    items: &'a [ObstacleFootprint],
    index: Vec<Block>,
    pub(super) has_local: bool,
}

impl<'a> Obstacles<'a> {
    // A fixed query and an adjacent prediction reach at most four
    // consecutive stripes on each ring. If either axis alone limits
    // every such window to half the list, pay for the index. Charge
    // unconditional obstacles to every window, once per obstacle.
    fn sparse(items: &[ObstacleFootprint]) -> bool {
        let mut axes = [[0; STRIPES]; 2];
        let mut budget = items.len() / 2;
        for obs in items {
            if indexed_post(obs) {
                axes[0][cell(obs.center.x)] += 1;
                axes[1][cell(obs.center.z)] += 1;
            } else if budget == 0 {
                return false;
            } else {
                budget -= 1;
            }
        }
        axes.iter().any(|a| {
            (0..STRIPES).all(|j| {
                a[j] + a[(j + 1) % STRIPES] + a[(j + 2) % STRIPES] + a[(j + 3) % STRIPES] <= budget
            })
        })
    }

    pub(super) fn new(
        items: &'a [ObstacleFootprint],
        radii: impl IntoIterator<Item = f32>,
    ) -> Self {
        let index = if items.len() >= WIDTH
            && radii
                .into_iter()
                .filter(|&r| r <= MAX_RADIUS)
                .nth(3)
                .is_some()
            && Self::sparse(items)
        {
            items.chunks(WIDTH).map(Block::new).collect()
        } else {
            Vec::new()
        };
        Self {
            items,
            index,
            has_local: items.iter().any(|o| !o.blocks_path),
        }
    }

    #[cfg(test)]
    pub(super) fn is_indexed(&self) -> bool {
        !self.index.is_empty()
    }

    /// For a short leg any contact lies within 1.5 m on each axis of
    /// one endpoint. With indexed radii bounded by 4 + 2, the existing
    /// 7.5 m proof applies. Longer legs must include interior cells.
    pub(super) fn visit_leg(
        &self,
        a: Vec3,
        b: Vec3,
        radius: f32,
        mut check: impl FnMut(&ObstacleFootprint) -> Result<(), Error>,
    ) -> Result<(), Error> {
        if (f64::from(a.x) - f64::from(b.x)).abs() > 3.
            || (f64::from(a.z) - f64::from(b.z)).abs() > 3.
        {
            for obs in self.items {
                check(obs)?;
            }
            return Ok(());
        }
        self.visit(a, Some(b), radius, |obs| {
            check(obs)?;
            Ok(None)
        })
    }

    // Within seven and a half metres, truncation can move the signed
    // integer coordinates at most eight apart, so the cells are adjacent.
    // The broad test uses at most (4 + 2) + 1.5. A cylinder push uses at
    // most 4 + 2 before the original tiny f64 guard pad. Keep all boxes.
    // Only the point queries use this index. A* still gets the entire list.
    #[inline]
    pub(super) fn visit(
        &self,
        point: Vec3,
        prediction: Option<Vec3>,
        radius: f32,
        mut apply: impl FnMut(&ObstacleFootprint) -> Result<Option<Vec3>, Error>,
    ) -> Result<(), Error> {
        if self.index.is_empty() || radius > MAX_RADIUS {
            for obs in self.items {
                apply(obs)?;
            }
            return Ok(());
        }
        self.visit_indexed(point, prediction, apply)
    }

    #[inline(never)]
    fn visit_indexed(
        &self,
        mut point: Vec3,
        prediction: Option<Vec3>,
        mut apply: impl FnMut(&ObstacleFootprint) -> Result<Option<Vec3>, Error>,
    ) -> Result<(), Error> {
        for (block, items) in self.index.iter().zip(self.items.chunks(WIDTH)) {
            let other = prediction.map_or(0, |p| block.near(p));
            let mut pending = block.near(point) | other;
            while pending != 0 {
                let i = pending.trailing_zeros();
                if let Some(next) = apply(&items[i as usize])? {
                    // The surface constraint may land us in another cell.
                    // Reconsider everything after this contact, never its prefix.
                    point = next;
                    pending = block.near(next) | other;
                }
                // Two shifts also work at bit 63.
                pending &= (u64::MAX << i) << 1;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::query::dist_sq_xz;
    use scrim_math::glam::Quat;

    fn cylinder(x: f32, z: f32, r: f32) -> ObstacleFootprint {
        ObstacleFootprint::from_pose(
            Vec3::new(x, 0.0, z),
            Quat::IDENTITY,
            ObstacleShape::Cylinder,
            Vec3::new(r, 1.0, r),
            true,
        )
    }

    fn fillers<const N: usize>() -> [ObstacleFootprint; N] {
        std::array::from_fn(|i| cylinder((i % 16) as f32 * 8., 40., 0.4))
    }

    #[test]
    fn quarter_metre_masks_match_the_lean_table() {
        // proofs/SuffixSweep.lean computes these from signed integer positions.
        let expected: [u64; 5] = [
            17870283338317561871,
            16140901132141592639,
            9223372307437715708,
            17870283338317561871,
            9223372090541867052,
        ];
        let items: [_; 64] = std::array::from_fn(|i| {
            cylinder(
                ((i as i32 - 32) * 17 + 1) as f32 / 4.0,
                (i * 5 % 16) as f32 - 8.0,
                4.0,
            )
        });
        let b = Block::new(&items);
        let actual = [(-32., 0.), (31., 0.), (54., 0.), (506., 0.), (-500., 32.)]
            .map(|(x, z)| b.near(Vec3::new(x / 4., 0., z / 4.)));
        assert_eq!(actual, expected);
    }

    #[test]
    fn push_reopens_only_the_suffix_even_across_word_boundaries() {
        let from = Vec3::new(7.75, 0., 0.);
        for i in [0, 1, 31, 62, 63, 64] {
            let mut items = fillers::<66>();
            items[i] = cylinder(7.5, 0., 4.);
            items[i + 1] = cylinder(16.25, 0., 4.);
            let b = Obstacles::new(&items, [2.; 4]);
            assert!(!b.index.is_empty());
            let mut p = from;
            let mut trace = Vec::new();
            b.visit(from, None, 2., |obs| {
                // A prefix restart must fail immediately rather than looping.
                assert!(trace.len() < 2);
                let (n, pen) = obs.push_out_xz(p, 2.).unwrap();
                p += n * pen;
                trace.push(p.x);
                Ok(Some(p))
            })
            .unwrap();
            assert_eq!(trace, [13.5, 10.25]);
            let mut seen = Vec::new();
            b.visit(from, Some(Vec3::new(13.5, 0., 0.)), 2., |o| {
                seen.push(o.center.x);
                Ok(None)
            })
            .unwrap();
            assert_eq!(seen, [7.5, 16.25]);
            // Production integration repeats the same two pushes on later passes.
            let (end, np) = super::super::push_out_obstacles_on_surface(
                &crate::NavMesh::empty(),
                None,
                from,
                2.,
                1,
                &b,
                false,
            )
            .unwrap();
            assert_eq!(end, Vec3::new(10.25, 0., 0.));
            assert!(np.is_none());
        }
    }

    #[test]
    fn wall_clamped_contact_requeries_where_the_agent_lands() {
        use crate::{NavMesh, NavPoint, PolyInput};
        let vertices =
            [(13.5, -20.), (13.5, 20.), (40., 20.), (40., -20.)].map(|(x, z)| Vec3::new(x, 0., z));
        let mesh =
            NavMesh::from_polys(vertices.into(), &[PolyInput::new(vec![0, 1, 2, 3])]).unwrap();
        let from = Vec3::new(13.5, 0., 0.);
        let start = NavPoint {
            pos: from,
            poly: 0,
            dist_sq: 0.,
        };
        let mut items = fillers::<64>();
        items[0] = cylinder(13.625, 0., 4.);
        items[1] = cylinder(16.25, -1., 4.);
        // Post zero requests x=7.625. The wall keeps x near 13.5, so post
        // one can still push in z. The requested cell would miss it.
        let direct = Obstacles::new(&items, [2.; 1]);
        let indexed = Obstacles::new(&items, [2.; 4]);
        assert_eq!(indexed.index[0].near(Vec3::new(7.625, 0., 0.)), 1);
        assert_eq!(indexed.index[0].near(from), 3);
        let run = |q: &Obstacles<'_>| {
            super::super::push_out_obstacles_on_surface(&mesh, Some(start), from, 2., 1, q, true)
                .unwrap()
        };
        let expected = run(&direct);
        assert!(expected.0.z > 0.);
        assert_eq!(run(&indexed), expected);
    }

    #[test]
    fn small_or_clustered_sets_take_the_direct_path() {
        let mut items = [cylinder(0., 1., 0.5); 64];
        items[63] = cylinder(56., 1., 0.5);
        assert!(Obstacles::new(&items, [2.; 4]).index.is_empty());
        for x in [24., 104., 128., -128.] {
            items[32..].fill(cylinder(x, 1., 0.5));
            assert!(Obstacles::new(&items, [2.; 4]).index.is_empty());
        }
        items[32..].fill(cylinder(-32., 1., 0.5));
        assert!(Obstacles::new(&items, [2.; 3]).index.is_empty());
        assert!(Obstacles::new(&items[..63], [2.; 4]).index.is_empty());
        assert_eq!(Obstacles::new(&items, [2.; 4]).index.len(), 1);
        items[32] = cylinder(-32., 1., 4.01);
        assert!(Obstacles::new(&items, [2.; 4]).index.is_empty());
        assert!(!Obstacles::sparse(&[items[32]; 64]));
    }

    #[test]
    fn charge_only_agents_that_can_use_the_index() {
        let items = fillers::<64>();
        assert!(Obstacles::new(&items, [2.01; 32]).index.is_empty());
        assert!(Obstacles::new(&items, [2., 2., 2.01, 2.]).index.is_empty());
        assert_eq!(
            Obstacles::new(&items, [2., 2.01, 2., 2., 2.]).index.len(),
            1
        );
    }

    #[test]
    fn row_major_grid_uses_all_columns() {
        // Every 32nd post lies in the same column. Count all 256.
        let grid: [_; 256] = std::array::from_fn(|i| {
            cylinder(-60. + 4. * (i % 32) as f32, 1. + (i / 32) as f32, 0.18)
        });
        let scan = Obstacles::new(&grid, [1.; 4]);
        assert_eq!(scan.index.len(), 4);
        let mut calls = 0;
        scan.visit(Vec3::ZERO, Some(Vec3::X * 8.), 1., |_| {
            calls += 1;
            Ok(None)
        })
        .unwrap();
        assert_eq!(calls, 64);
    }

    #[test]
    fn charged_slots_obey_the_window_budget_across_wrapped_rows() {
        let mut items = [cylinder(0., 0., 0.25); 65];
        items[..32].fill(cylinder(0., -8., 0.25));
        items[32..64].fill(cylinder(0., 24., 0.25));
        items[64] = cylinder(0., 64., 0.25);
        let scan = Obstacles::new(&items, [2.; 4]);
        assert_eq!(scan.index.len(), 2);
        let mut tight = false;
        for j in -16..16 {
            let point = Vec3::new(0., 0., 8. * j as f32);
            let ahead = point + Vec3::Z * 8.;
            let mut charged = 0;
            scan.visit(point, Some(ahead), 2., |_| {
                charged += 1;
                Ok(None)
            })
            .unwrap();
            assert!(charged <= 32);
            tight |= charged == 32;
        }
        assert!(tight);
        items[64] = cylinder(0., 0., 0.25);
        assert!(Obstacles::new(&items, [2.; 4]).index.is_empty());
    }

    #[test]
    fn a_distant_prediction_can_consume_both_halves() {
        let mut items = [cylinder(7.5, 0., 4.); 64];
        items[32..].fill(cylinder(39.5, 0., 4.));
        let scan = Obstacles::new(&items, [2.; 4]);
        let p = Vec3::new(15.5, 0., 0.);
        let q = Vec3::new(24.5, 0., 0.);
        assert_eq!(scan.index[0].near(p).count_ones(), 32);
        let mut calls = 0;
        scan.visit(p, Some(q), 2., |_| {
            calls += 1;
            Ok(None)
        })
        .unwrap();
        assert_eq!(calls, 64);
    }

    #[test]
    fn a_moving_probe_can_use_every_slot_despite_the_window_budget() {
        let mut items = [cylinder(7.5, 0., 4.); 64];
        items[44..].fill(cylinder(99.5, 0., 4.));
        for (j, item) in items[28..44].iter_mut().enumerate() {
            *item = cylinder(13.25 + j as f32 * 5.75, 0., 4.);
        }
        let scan = Obstacles::new(&items, [2.; 4]);
        let mut point = Vec3::new(7.75, 0., 0.);
        assert_eq!(scan.index[0].near(point).count_ones(), 29);
        let mut visits = 0;
        scan.visit(point, None, 2., |obs| {
            visits += 1;
            Ok(obs.push_out_xz(point, 2.).map(|(n, depth)| {
                point += n * depth;
                point
            }))
        })
        .unwrap();
        assert_eq!(visits, 64);
        assert_eq!(point.x, 105.5);
    }

    #[test]
    fn fallback_shapes_large_agents_and_errors_are_not_skipped() {
        let p = Vec3::new(7.75, 0., 0.);
        let big_box = ObstacleFootprint::from_pose(
            Vec3::new(16.25, 0., 0.),
            Quat::IDENTITY,
            ObstacleShape::Box,
            Vec3::new(7., 1., 0.2),
            true,
        );
        for (shape, r) in [
            (cylinder(16.25, 0., 7.), 2.),
            (cylinder(16.25, 0., 4.), 5.),
            (big_box, 2.),
        ] {
            let mut items = fillers::<65>();
            items[0] = shape;
            items[64] = shape;
            let b = Obstacles::new(&items, [2.; 4]);
            assert!(!b.index.is_empty());
            let mut visits = 0;
            let result = b.visit(p, None, r, |obs| {
                visits += 1;
                assert_eq!(obs.push_out_xz(p, r).unwrap().1, 0.5);
                Err(crate::nav_err("first contact"))
            });
            assert!(result.is_err());
            assert_eq!(visits, 1);
        }
        let b = Block::new(&[cylinder(48., 0., 1.); 5]);
        for x in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert_eq!(b.near(Vec3::new(x, 0., 0.)), 0b11111);
        }
    }

    #[test]
    fn original_predicates_reject_every_omitted_point() {
        let mut omitted = 0;
        let mut guarded = 0;
        for base in [
            -99984., -128., -16., -8., -1., -0., 0., 1., 7., 8., 120., 99984.,
        ] {
            for x in [f32::next_down(base), base, f32::next_up(base)] {
                for dx in [
                    -128., -32., -16., -8., -7.5, -6., 0., 6., 7.5, 8., 16., 32., 128.,
                ] {
                    let sum = x + dx;
                    for q in [sum.next_down(), sum, sum.next_up()] {
                        for (p, o) in [
                            (Vec3::new(x, 0., 0.), cylinder(q, 0., 4.)),
                            (Vec3::new(0., 0., x), cylinder(0., q, 4.)),
                        ] {
                            let skip = Block::new(&[o]).near(p) == 0;
                            let broad = o.bound_radius_xz + 2. + 1.5;
                            if skip {
                                omitted += 1;
                                assert!(dist_sq_xz(p, o.center) > broad * broad);
                                assert!(o.push_out_xz(p, 2.).is_none());
                            } else if o.push_out_xz(p, 2.).is_some() {
                                guarded += 1;
                            }
                        }
                    }
                }
            }
        }
        assert!(omitted > 400 && guarded > 100);
    }
}
