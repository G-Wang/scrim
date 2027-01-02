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
        Self { items, index }
    }

    #[inline]
    pub(super) fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    #[cfg(test)]
    pub(super) fn is_indexed(&self) -> bool {
        !self.index.is_empty()
    }

    /// Visits every obstacle whose inflated footprint (up to `radius`) could intersect
    /// the horizontal segment `[start, end]`, in original obstacle order.
    ///
    /// Unlike [`Self::visit`] (which only covers neighborhoods around `point` and `prediction`
    /// within the Suffix Sweep reach), this method unions every 8 m stripe overlapping the
    /// `[min - 8.0, max + 8.0]` padded segment AABB on both X and Z axes so long or diagonal
    /// steps on indexed obstacle sets never skip intermediate posts.
    #[inline]
    pub(super) fn visit_segment(
        &self,
        start: Vec3,
        end: Vec3,
        radius: f32,
        mut apply: impl FnMut(&ObstacleFootprint),
    ) {
        const SAFE_INDEX_COORD: f32 = 1_000_000.0;
        if self.index.is_empty()
            || !radius.is_finite()
            || radius > MAX_RADIUS
            || !start.is_finite()
            || !end.is_finite()
            || start.x.abs() > SAFE_INDEX_COORD
            || start.z.abs() > SAFE_INDEX_COORD
            || end.x.abs() > SAFE_INDEX_COORD
            || end.z.abs() > SAFE_INDEX_COORD
        {
            for obs in self.items {
                apply(obs);
            }
            return;
        }
        self.visit_segment_indexed(start, end, apply);
    }

    #[inline(never)]
    fn visit_segment_indexed(
        &self,
        start: Vec3,
        end: Vec3,
        mut apply: impl FnMut(&ObstacleFootprint),
    ) {
        // Every indexed obstacle is a cylinder with `half_extents.x <= 4.0`, and `radius <= 2.0`,
        // so any intersecting cylinder center lies within `<= 6.0 m` of the segment AABB on both
        // axes. Padding by `8.0 m` in `f64` with floor/ceil and monotonic `c -> (c as i32) >> 3`
        // (matching `cell(x)`) provably covers every intersecting stripe for all `|coord| <= 1e6`.
        let (min_x, max_x) = if start.x <= end.x {
            (start.x as f64, end.x as f64)
        } else {
            (end.x as f64, start.x as f64)
        };
        let (min_z, max_z) = if start.z <= end.z {
            (start.z as f64, end.z as f64)
        } else {
            (end.z as f64, start.z as f64)
        };
        let lo_x = ((min_x - 8.0).floor() as i32) >> 3;
        let hi_x = ((max_x + 8.0).ceil() as i32) >> 3;
        let lo_z = ((min_z - 8.0).floor() as i32) >> 3;
        let hi_z = ((max_z + 8.0).ceil() as i32) >> 3;

        #[inline]
        fn axis_range_mask(axis: &[u64; STRIPES], lo: i32, hi: i32, all: u64) -> u64 {
            if (hi as i64 - lo as i64) >= (STRIPES - 1) as i64 {
                return all;
            }
            let mut mask = 0u64;
            let mut s = lo;
            while s <= hi {
                mask |= axis[(s as usize) & (STRIPES - 1)];
                s += 1;
            }
            mask
        }

        for (block, items) in self.index.iter().zip(self.items.chunks(WIDTH)) {
            let mut pending = block.always
                | (axis_range_mask(&block.x, lo_x, hi_x, block.all)
                    & axis_range_mask(&block.z, lo_z, hi_z, block.all));
            while pending != 0 {
                let i = pending.trailing_zeros();
                apply(&items[i as usize]);
                pending &= (u64::MAX << i) << 1;
            }
        }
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

    #[test]
    fn visit_segment_matches_linear_scan_and_handles_partial_chunks() {
        // 65 obstacles = 1 full 64-item block + 1 partial 1-item block (`block.all == 1`),
        // exercising both stripe range masking and full-ring saturation without OOB panics.
        let mut items = Vec::with_capacity(65);
        for i in 0..63 {
            let x = -120.0 + (i as f32) * 4.0;
            let z = ((i % 16) as f32 - 8.0) * 8.0 + 0.5;
            items.push(cylinder(x, z, 0.5));
        }
        // Include an `always` rotated box and an `always` oversized cylinder (`r > 4.0`), plus
        // a 65th indexed post in the partial second block at `(12.0, 12.0)`.
        items[10] = ObstacleFootprint::from_pose(
            Vec3::new(0.0, 0.0, 0.0),
            Quat::IDENTITY,
            ObstacleShape::Box,
            Vec3::new(0.2, 1.0, 0.2),
            false,
        );
        items[20] = cylinder(-24.0, 16.0, 5.0);
        items.push(cylinder(60.0, -40.0, 0.5));
        items.push(cylinder(12.0, 12.0, 0.05));
        assert_eq!(items.len(), 65);

        let indexed = Obstacles::new(&items, [0.1; 4]);
        assert!(indexed.is_indexed(), "65 sparse posts must build index");
        assert!(!indexed.is_empty());

        let queries = [
            // Short zero-crossing step (like Issue #364).
            (
                Vec3::new(-0.25, 0.0, 0.0),
                Vec3::new(0.25, 0.0, 0.0),
                0.1,
                false,
            ),
            // Negative-coordinate stripe crossing (hits indexed negative posts and oversized `items[20]`).
            (
                Vec3::new(-28.0, 0.0, -17.0),
                Vec3::new(-20.0, 0.0, 18.0),
                0.5,
                false,
            ),
            // Diagonal multi-stripe crossing hitting the 65th item in the partial block.
            (
                Vec3::new(2.0, 0.0, 2.0),
                Vec3::new(26.0, 0.0, 26.0),
                0.1,
                false,
            ),
            // Single-axis full-ring wrap-around (> 128 m on X, narrow on Z).
            (
                Vec3::new(-75.0, 0.0, 12.0),
                Vec3::new(75.0, 0.0, 12.0),
                0.25,
                false,
            ),
            // Dual-axis full-ring wrap-around (> 128 m on both X and Z -> `all` mask on partial chunk).
            (
                Vec3::new(-80.0, 0.0, -80.0),
                Vec3::new(80.0, 0.0, 80.0),
                1.0,
                false,
            ),
            // Radius above `MAX_RADIUS` -> linear fallback.
            (
                Vec3::new(-1.0, 0.0, 0.0),
                Vec3::new(1.0, 0.0, 0.0),
                3.0,
                true,
            ),
            // `MAX_RADIUS.next_up()` -> linear fallback.
            (
                Vec3::new(-1.0, 0.0, 0.0),
                Vec3::new(1.0, 0.0, 0.0),
                2.0_f32.next_up(),
                true,
            ),
            // Non-finite radius -> linear fallback.
            (
                Vec3::new(-1.0, 0.0, 0.0),
                Vec3::new(1.0, 0.0, 0.0),
                f32::NAN,
                true,
            ),
            // Coordinates above `±SAFE_INDEX_COORD` (`next_up`/`next_down` on X and Z) -> linear fallback.
            (
                Vec3::new(1_000_000.0_f32.next_up(), 0.0, 0.0),
                Vec3::new(1_000_010.0, 0.0, 0.0),
                0.1,
                true,
            ),
            (
                Vec3::new((-1_000_000.0_f32).next_down(), 0.0, 0.0),
                Vec3::new(-1_000_010.0, 0.0, 0.0),
                0.1,
                true,
            ),
            (
                Vec3::new(0.0, 0.0, 1_000_000.0_f32.next_up()),
                Vec3::new(0.0, 0.0, 0.0),
                0.1,
                true,
            ),
            (
                Vec3::new(0.0, 0.0, 0.0),
                Vec3::new(0.0, 0.0, (-1_000_000.0_f32).next_down()),
                0.1,
                true,
            ),
            // Non-finite endpoints (`INFINITY` and `NAN` on both `start` and `end`) -> linear fallback.
            (
                Vec3::new(f32::INFINITY, 0.0, 0.0),
                Vec3::new(0.0, 0.0, 0.0),
                0.1,
                true,
            ),
            (
                Vec3::new(f32::NAN, 0.0, 0.0),
                Vec3::new(0.0, 0.0, 0.0),
                0.1,
                true,
            ),
            (
                Vec3::new(0.0, 0.0, 0.0),
                Vec3::new(0.0, 0.0, f32::NEG_INFINITY),
                0.1,
                true,
            ),
            (
                Vec3::new(0.0, 0.0, 0.0),
                Vec3::new(0.0, 0.0, f32::NAN),
                0.1,
                true,
            ),
        ];

        for (start, end, radius, expect_all) in queries {
            let mut visited_centers = Vec::new();
            indexed.visit_segment(start, end, radius, |obs| {
                let idx = items
                    .iter()
                    .position(|it| it.center == obs.center && it.kind == obs.kind)
                    .unwrap();
                visited_centers.push(idx);
            });
            if expect_all {
                assert_eq!(
                    visited_centers.len(),
                    items.len(),
                    "fallback query ({start:?}, {end:?}, {radius}) must visit all obstacles"
                );
            }
            // Strictly increasing original obstacle order.
            assert!(
                visited_centers.windows(2).all(|w| w[0] < w[1]),
                "visit_segment must preserve original order for ({start:?}, {end:?}, {radius}): {visited_centers:?}"
            );
            // Every intersecting obstacle must be visited.
            let mut hits = 0usize;
            for (idx, obs) in items.iter().enumerate() {
                if obs
                    .blocked_interval_on_segment(start, end, radius)
                    .is_some()
                {
                    hits += 1;
                    assert!(
                        visited_centers.contains(&idx),
                        "visit_segment missed intersecting obstacle {idx} ({:?}) for ({start:?}, {end:?}, {radius})",
                        obs.center
                    );
                }
            }
            if !expect_all {
                assert!(
                    hits > 0,
                    "indexed query ({start:?}, {end:?}, {radius}) must hit at least one obstacle non-vacuously"
                );
            }
        }

        // Verify the short query actually prunes distant posts on the indexed path while
        // visiting the 65th item (`(12.0, 12.0)`) in the partial second block.
        let mut short_visits = 0usize;
        let mut saw_partial_item = false;
        indexed.visit_segment(
            Vec3::new(11.5, 0.0, 12.0),
            Vec3::new(12.5, 0.0, 12.0),
            0.1,
            |obs| {
                short_visits += 1;
                if obs.center == items[64].center {
                    saw_partial_item = true;
                }
            },
        );
        assert!(
            saw_partial_item && short_visits < items.len(),
            "short indexed visit_segment should visit items[64] while pruning distant posts, visited {short_visits}/{}",
            items.len()
        );

        // Negative-integer stripe boundaries (both X and Z), exact MAX_RADIUS / zero / negative
        // radii, ±SAFE_INDEX_COORD boundaries, and exact integration sub-test 5 layout check.
        let mut edge_items = Vec::with_capacity(65);
        edge_items.push(cylinder(0.0, 0.0, 0.05));
        for i in 0..64 {
            let x = -120.0 + (i as f32) * 4.0;
            let z = if i % 2 == 0 { -100.0 } else { 100.0 };
            edge_items.push(cylinder(x, z, 0.05));
        }
        let edge_idx = Obstacles::new(&edge_items, [0.1; 4]);
        assert!(
            edge_idx.is_indexed(),
            "integration sub-test 5 layout must build the spatial index"
        );

        let mut neg_items = edge_items.clone();
        neg_items[1] = cylinder(-6.0, 0.0, 4.0);
        neg_items[2] = cylinder(-13.9, 0.0, 4.0);
        neg_items[3] = cylinder(999_996.0, 0.0, 4.0);
        neg_items[4] = cylinder(-999_996.0, 0.0, 4.0);
        neg_items[5] = cylinder(0.0, -6.0, 4.0);
        neg_items[6] = cylinder(0.0, -13.9, 4.0);
        neg_items[7] = cylinder(0.0, 999_996.0, 4.0);
        neg_items[8] = cylinder(0.0, -999_996.0, 4.0);
        let neg_idx = Obstacles::new(&neg_items, [2.0; 4]);
        assert!(neg_idx.is_indexed());
        // Verify ordered broadphase superset coverage across ±X/±Z stripe and coordinate limits.
        for (start, end, r) in [
            (Vec3::new(-0.001, 0.0, 0.0), Vec3::new(0.5, 0.0, 0.0), 2.0),
            (Vec3::new(-7.99, 0.0, 0.0), Vec3::new(-7.5, 0.0, 0.0), 2.0),
            (Vec3::new(0.0, 0.0, -0.001), Vec3::new(0.0, 0.0, 0.5), 2.0),
            (Vec3::new(0.0, 0.0, -7.99), Vec3::new(0.0, 0.0, -7.5), 2.0),
            (Vec3::new(-0.25, 0.0, 0.0), Vec3::new(0.25, 0.0, 0.0), 0.0),
            (Vec3::new(-0.25, 0.0, 0.0), Vec3::new(0.25, 0.0, 0.0), -1.0),
            (
                Vec3::new(1_000_000.0, 0.0, 0.0),
                Vec3::new(999_999.0, 0.0, 0.0),
                2.0,
            ),
            (
                Vec3::new(-1_000_000.0, 0.0, 0.0),
                Vec3::new(-999_999.0, 0.0, 0.0),
                2.0,
            ),
            (
                Vec3::new(0.0, 0.0, 1_000_000.0),
                Vec3::new(0.0, 0.0, 999_999.0),
                2.0,
            ),
            (
                Vec3::new(0.0, 0.0, -1_000_000.0),
                Vec3::new(0.0, 0.0, -999_999.0),
                2.0,
            ),
        ] {
            let mut visited = Vec::new();
            neg_idx.visit_segment(start, end, r, |obs| {
                let i = neg_items
                    .iter()
                    .position(|it| it.center == obs.center)
                    .unwrap();
                visited.push(i);
            });
            assert!(
                visited.windows(2).all(|w| w[0] < w[1]),
                "boundary visit_segment must preserve order: {visited:?}"
            );
            let mut hits = 0usize;
            for (i, obs) in neg_items.iter().enumerate() {
                if obs.blocked_interval_on_segment(start, end, r).is_some() {
                    hits += 1;
                    assert!(
                        visited.contains(&i),
                        "visit_segment missed boundary obstacle {i} ({:?}) for ({start:?}, {end:?}, {r})",
                        obs.center
                    );
                }
            }
            assert!(
                visited.len() < neg_items.len(),
                "indexed visit_segment must actually prune non-overlapping stripes: visited={} total={}",
                visited.len(),
                neg_items.len()
            );
            assert!(
                hits > 0,
                "boundary query ({start:?}, {end:?}, {r}) must hit at least one obstacle non-vacuously"
            );
        }

        // Exact stripe ring saturation boundary: `hi - lo == 14` (15 stripes: omits stripe 15)
        // vs `hi - lo == 15` (16 stripes: saturates to `block.all`, visiting stripe 15 including
        // item 64 in the partial final chunk without out-of-bounds access).
        let mut ring_items = Vec::with_capacity(65);
        for i in 0..64 {
            ring_items.push(cylinder(12.0, -50.0 + (i as f32) * 2.0, 0.05));
        }
        ring_items.push(cylinder(124.0, 0.0, 0.05));
        let ring_idx = Obstacles::new(&ring_items, [0.1; 4]);
        assert!(ring_idx.is_indexed());

        // `start.x = 8.0, end.x = 103.5` -> `lo = 0, hi = 14` (`hi - lo == 14`): stripe 15 omitted.
        let mut visited_14 = Vec::new();
        ring_idx.visit_segment(
            Vec3::new(8.0, 0.0, 0.0),
            Vec3::new(103.5, 0.0, 0.0),
            0.1,
            |obs| {
                visited_14.push(obs.center.x);
            },
        );
        assert!(
            !visited_14.is_empty() && !visited_14.contains(&124.0),
            "hi - lo == 14 must visit stripe 1 items while omitting stripe 15 item 64: visited_14={visited_14:?}"
        );

        // `start.x = 8.0, end.x = 112.5` -> `lo = 0, hi = 15` (`hi - lo == 15`): saturates to `block.all`.
        let mut visited_15 = Vec::new();
        ring_idx.visit_segment(
            Vec3::new(8.0, 0.0, 0.0),
            Vec3::new(112.5, 0.0, 0.0),
            0.1,
            |obs| {
                visited_15.push(obs.center.x);
            },
        );
        assert_eq!(
            visited_15.len(),
            visited_14.len() + 1,
            "hi - lo == 15 must saturate X to block.all (adding stripe 15 item 64 while Z still prunes): visited_15={visited_15:?}"
        );
        assert!(
            visited_15.contains(&124.0),
            "hi - lo == 15 must include stripe 15 item 64: visited_15={visited_15:?}"
        );

        // Dual-axis `hi - lo == 15` on both X and Z saturates both axes to `block.all` (all 65 items).
        let mut visited_dual_15 = Vec::new();
        ring_idx.visit_segment(
            Vec3::new(8.0, 0.0, 8.0),
            Vec3::new(112.5, 0.0, 112.5),
            0.1,
            |obs| visited_dual_15.push(obs.center.x),
        );
        assert_eq!(visited_dual_15.len(), 65);
        assert!(visited_dual_15.contains(&124.0));

        // `start.x = 8.0, end.x = 120.5` -> `lo = 0, hi = 16` (`hi - lo == 16`): still saturates cleanly.
        let mut visited_16 = Vec::new();
        ring_idx.visit_segment(
            Vec3::new(8.0, 0.0, 0.0),
            Vec3::new(120.5, 0.0, 0.0),
            0.1,
            |obs| {
                visited_16.push(obs.center.x);
            },
        );
        assert_eq!(visited_16.len(), visited_15.len());
        assert!(visited_16.contains(&124.0));

        // Negative wrap-around boundary: `start.x = 0.0` (`lo = -1`, stripe 15):
        // `end.x = 95.5` -> `hi = 13` (`hi - lo == 14`, omits stripe 14) vs
        // `end.x = 104.5` -> `hi = 14` (`hi - lo == 15`, saturates to `block.all`, includes stripe 14).
        let mut neg_ring_items = Vec::with_capacity(65);
        for i in 0..64 {
            neg_ring_items.push(cylinder(12.0, -50.0 + (i as f32) * 2.0, 0.05));
        }
        // Item 64 in stripe 14 (`x = 116.0`, `116 >> 3 == 14`).
        neg_ring_items.push(cylinder(116.0, 0.0, 0.05));
        let neg_ring_idx = Obstacles::new(&neg_ring_items, [0.1; 4]);
        assert!(neg_ring_idx.is_indexed());

        let mut neg_v14 = Vec::new();
        neg_ring_idx.visit_segment(
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(95.5, 0.0, 0.0),
            0.1,
            |obs| neg_v14.push(obs.center.x),
        );
        assert!(
            !neg_v14.is_empty() && !neg_v14.contains(&116.0),
            "negative-wrap lo=-1, hi=13 (diff 14) must omit stripe 14 item 64: neg_v14={neg_v14:?}"
        );

        let mut neg_v15 = Vec::new();
        neg_ring_idx.visit_segment(
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(104.5, 0.0, 0.0),
            0.1,
            |obs| neg_v15.push(obs.center.x),
        );
        assert_eq!(neg_v15.len(), neg_v14.len() + 1);
        assert!(
            neg_v15.contains(&116.0),
            "negative-wrap lo=-1, hi=14 (diff 15) must saturate to block.all: neg_v15={neg_v15:?}"
        );
    }
}
