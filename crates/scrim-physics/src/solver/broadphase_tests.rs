//! Differential tests and an opt-in CPU microbenchmark for the two sweep orders.

use super::{Aabb3, Entity, Vec3, axis_order, broadphase_sap, prefer_z, sweep, z_order};

fn oracle(entries: &[(Entity, Aabb3)]) -> Vec<(usize, usize)> {
    let mut pairs = Vec::new();
    for (a, (ea, box_a)) in entries.iter().enumerate() {
        for (b, (eb, box_b)) in entries.iter().enumerate() {
            if ea < eb && box_a.overlaps(box_b) {
                pairs.push((a, b));
            }
        }
    }
    pairs.sort_by_key(|&(a, b)| (entries[a].0, entries[b].0));
    pairs
}

fn row(n: usize) -> Vec<(Entity, Aabb3)> {
    (0..n)
        .map(|i| {
            let z = ((i * 89) % n) as f32;
            let min = Vec3::new(if i % 2 == 0 { -0.0 } else { 0.0 }, -1.0, z);
            (
                Entity::new(i as u32, 0),
                Aabb3 {
                    min,
                    max: min + Vec3::ONE,
                },
            )
        })
        .collect()
}

fn check(entries: &[(Entity, Aabb3)]) {
    let expected = oracle(entries);
    assert_eq!(sweep::<0, 2>(entries, &axis_order::<0>(entries)), expected);
    assert_eq!(sweep::<2, 0>(entries, &axis_order::<2>(entries)), expected);
    assert_eq!(broadphase_sap(entries), expected);
}

#[test]
fn touching_pairs_survive_axis_change_in_entity_order() {
    for n in [0, 1, 2, 127, 128, 129, 257, 511, 512, 513] {
        let mut boxes = row(n);
        assert_eq!(z_order(&boxes).is_some(), n >= 512);
        assert_eq!(broadphase_sap(&boxes).len(), n.saturating_sub(1));
        check(&boxes);
        boxes.reverse();
        assert!(!prefer_z(&boxes));
        check(&boxes);
    }
}

#[test]
fn use_x_when_separable_or_uncertain() {
    let mut boxes = row(512);
    assert!(prefer_z(&boxes));
    for (_, b) in &mut boxes {
        b.min.z = 0.0;
    }
    assert!(!prefer_z(&boxes)); // All Z intervals also share a point.
    check(&boxes);
    boxes[0].1.min.z = 700.0;
    boxes[0].1.max.z = 701.0;
    assert!(!prefer_z(&boxes)); // One outlier is insufficient.
    check(&boxes);
    let mut apart = row(512);
    apart[511].1.min.x = 2.0;
    apart[511].1.max.x = 3.0;
    assert!(!prefer_z(&apart));
    check(&apart);
    let mut repeated = row(512);
    repeated[511].0 = repeated[510].0;
    assert!(!prefer_z(&repeated));
    for invalid in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -5.0] {
        let mut bad = row(512);
        bad[511].1.max.y = invalid;
        assert!(!prefer_z(&bad));
        assert_eq!(
            broadphase_sap(&bad),
            sweep::<0, 2>(&bad, &axis_order::<0>(&bad))
        );
    }
}

#[test]
fn sweep_orders_match_exhaustive_oracle_for_overlaps_ties_and_gaps() {
    let mut both = [0; 2];
    for seed in 1..=128u32 {
        let mut rng = scrim_math::rng::Rng::from_seed(u64::from(seed));
        let mut next = || (rng.next_u32() % 13) as f32;
        let mut boxes = row(512);
        for (i, (entity, b)) in boxes.iter_mut().enumerate() {
            // Shared index with distinct generations exercises the complete sort key.
            *entity = Entity::new(i as u32 / 3, i as u32 % 3);
            let common_x = seed % 2 == 0;
            b.min = Vec3::new(-next(), next() - 6.0, next() - 6.0);
            if seed % 4 == 0 {
                b.min.z += (i / 3) as f32 * 20.0;
            }
            b.max = b.min + Vec3::new(next(), next() * 0.25, next() * 0.5);
            if common_x {
                b.max.x = next();
            }
        }
        both[usize::from(z_order(&boxes).is_some())] += 1;
        check(&boxes);
    }
    assert!(both[0] >= 64 && both[1] > 0, "path counts {both:?}");
}

#[test]
fn density_guard_bounds_the_z_pair_list() {
    let mut boxes = row(1024);
    for (i, (_, b)) in boxes.iter_mut().enumerate() {
        let z = (4 * (i / 512)) as f32 + ((89 * i) % 512) as f32 / 1024.0;
        b.min.z = z;
        b.max.z = z + 1.0;
    }
    assert!(prefer_z(&boxes));
    assert!(z_order(&boxes).is_none());
    let result = broadphase_sap(&boxes);
    assert_eq!(result.len(), 261_632);
    assert_eq!(result, oracle(&boxes));

    // All X minima equal +0.0 makes the X output already sorted. A fixed
    // width of 16 on scrambled Z used to lose badly to this cheap output.
    for n in [128, 256, 512, 1024] {
        let mut lane = row(n);
        for (_, b) in &mut lane {
            b.min.x = 0.0;
            b.max.z = b.min.z + 16.0;
        }
        assert!(z_order(&lane).is_none());
        let result = broadphase_sap(&lane);
        assert_eq!(result.len(), n * 16 - 136);
        assert_eq!(result, oracle(&lane));
    }

    // A touching box at the limit is allowed. The next one forces X.
    for (n, limit) in [(512, 2), (1024, 4), (4352, 16)] {
        let mut lane = row(n);
        for (_, b) in &mut lane {
            b.max.z = b.min.z + limit as f32;
        }
        assert!(z_order(&lane).is_some());
        check(&lane);
        for (_, b) in &mut lane {
            b.max.z += 1.0;
        }
        assert!(prefer_z(&lane));
        assert!(z_order(&lane).is_none());
        check(&lane);
    }
}

// No clocks in simulation. This explicit test measures complete calls including
// allocation, sorting, candidate checks, output sorting and deallocation.
#[test]
#[ignore = "manual release-mode timing, never a pass/fail speed gate"]
fn broadphase_cost() {
    use std::hint::black_box;
    use std::time::Instant;
    for (name, n, repetitions) in [
        ("small", 32, 5000),
        ("below-threshold", 64, 2000),
        ("lane-128", 128, 500),
        ("lane-256", 256, 120),
        ("lane-511", 511, 40),
        ("threshold", 512, 40),
        ("wide-128", 128, 100),
        ("wide-256", 256, 50),
        ("wide-512", 512, 20),
        ("wide-1024", 1024, 6),
        ("limit-512", 512, 30),
        ("over-512", 512, 30),
        ("limit-1024", 1024, 12),
        ("over-1024", 1024, 12),
        ("lane", 1024, 12),
        ("separated-x", 1024, 120),
        ("grid", 1024, 40),
        ("dense", 512, 2),
        ("outlier", 512, 2),
        ("twin-clusters", 1024, 1),
    ] {
        let mut boxes = row(n);
        for (i, (_, b)) in boxes.iter_mut().enumerate() {
            let (x, z) = match name {
                "separated-x" => (b.min.z, 0.0),
                "grid" => ((i % 32) as f32, (i / 32) as f32),
                "dense" => (0.0, 0.0),
                "twin-clusters" => (
                    0.0,
                    (4 * (i / 512)) as f32 + ((89 * i) % 512) as f32 / 1024.0,
                ),
                "outlier" => (0.0, if i == n - 1 { 2.0 } else { 0.0 }),
                _ => (0.0, b.min.z),
            };
            b.min = Vec3::new(x, 0.0, z);
            b.max = b.min + Vec3::ONE;
            let width = match name {
                "wide-128" | "wide-256" | "wide-512" | "wide-1024" => 16.0,
                "limit-512" => 2.0,
                "over-512" => 3.0,
                "limit-1024" => 4.0,
                "over-1024" => 5.0,
                _ => 1.0,
            };
            b.max.z = b.min.z + width;
        }
        check(&boxes);
        let time = |adaptive: bool| {
            let start = Instant::now();
            for _ in 0..repetitions {
                let data = black_box(&boxes);
                black_box(if adaptive {
                    broadphase_sap(data)
                } else {
                    sweep::<0, 2>(data, &axis_order::<0>(data))
                });
            }
            start.elapsed().as_nanos() as f64 / repetitions as f64
        };
        for step in 0..=16 {
            let (x, adaptive) = if step % 2 == 0 {
                (time(false), time(true))
            } else {
                let a = time(true);
                (time(false), a)
            };
            if step > 0 {
                println!("sap,{name},{n},{step},{x:.2},{adaptive:.2}");
            }
        }
    }
}
