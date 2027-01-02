//! CPU-only `PreparedFrame::prepare` scaling benchmark for shared `PreparedMesh`
//! skins across uniform 2-bone, smooth varying 4-bone, and rigid 1-bone rigs (#186).
//!
//! Run with:
//! ```bash
//! cargo run --release -p scrim-render-ir --example skin_prepare_bench
//! ```

#![forbid(unsafe_code)]

use scrim_core::Error;
use scrim_core::glam::Vec3;
use scrim_core::time::StopWatch;
use scrim_math::dmath;
use scrim_render_ir::{
    Frame, Instance, Material, MeshData, PreparedFrame, PreparedMesh, Primitive, SkinInfluence,
    SkinInfluenceData, SkinPaletteData, Vertex,
};

#[derive(Clone, Copy)]
enum WeightPattern {
    UniformTwoBone,
    SmoothFourBone,
    RigidBands,
}

impl WeightPattern {
    fn name(self) -> &'static str {
        match self {
            Self::UniformTwoBone => "uniform_2bone",
            Self::SmoothFourBone => "smooth_4bone_distinct",
            Self::RigidBands => "rigid_1bone_bands",
        }
    }
}

fn rot_z_translate(angle: f32, ty: f32) -> [f32; 16] {
    let s = dmath::sin(angle);
    let c = dmath::cos(angle);
    [
        c, s, 0.0, 0.0, -s, c, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, ty, 0.0, 1.0,
    ]
}

fn build_grid_frame(
    n: u32,
    actors: u64,
    palettes: u64,
    pattern: WeightPattern,
) -> Result<Frame, Error> {
    let mut vertices = Vec::with_capacity((n * n) as usize);
    let mut indices = Vec::with_capacity(((n - 1) * (n - 1) * 6) as usize);
    let mut influences = Vec::with_capacity((n * n) as usize);
    for j in 0..n {
        for i in 0..n {
            let u = i as f32 / (n - 1) as f32;
            let v = j as f32 / (n - 1) as f32;
            vertices.push(Vertex::new([u, v, 0.0], [0.0, 0.0, 1.0], [u, v]));
            if i + 1 < n && j + 1 < n {
                let k = j * n + i;
                indices.extend([k, k + 1, k + n, k + n, k + 1, k + n + 1]);
            }
            let inf = match pattern {
                WeightPattern::UniformTwoBone => SkinInfluence::from_two(0, 0.25, 1, 0.75)?,
                WeightPattern::SmoothFourBone => {
                    let w0 = (1.0 - u) * (1.0 - v) + 0.05;
                    let w1 = u * (1.0 - v) + 0.05;
                    let w2 = (1.0 - u) * v + 0.05;
                    let w3 = u * v + 0.05;
                    let b0 = ((j * 4) / n).min(14) as u16;
                    SkinInfluence::try_normalized([b0, b0 + 1, b0 + 2, b0 + 3], [w0, w1, w2, w3])?
                }
                WeightPattern::RigidBands => {
                    let band = ((j * 18) / n).min(17) as u16;
                    SkinInfluence::rigid(band)
                }
            };
            influences.push(inf);
        }
    }
    let mut f = Frame::default();
    if palettes > 0 {
        f.skin_influences
            .insert("grid".into(), SkinInfluenceData::new(influences)?);
        let bone_count = match pattern {
            WeightPattern::UniformTwoBone => 2,
            WeightPattern::SmoothFourBone | WeightPattern::RigidBands => 18,
        };
        for p in 1..=palettes {
            let mut mats = Vec::with_capacity(bone_count);
            for b in 0..bone_count {
                let angle = 0.03 * (p as f32) + 0.01 * (b as f32);
                let ty = 0.01 * (p as f32) + 0.005 * (b as f32);
                mats.push(rot_z_translate(angle, ty));
            }
            f.skin_palettes.insert(p, SkinPaletteData::new(mats)?);
        }
    }
    f.prepared_meshes.insert(
        "grid".into(),
        PreparedMesh::new(MeshData { vertices, indices })?,
    );
    for i in 0..actors {
        let mut a = Instance::new(
            1 + i,
            "sheet",
            Primitive::Custom("grid".into()),
            Vec3::X * i as f32,
            Material::matte_srgb(0.7, 0.6, 0.4, 0.35),
        );
        if palettes > 0 {
            a.skin_palette = Some(i % palettes + 1);
        }
        f.instances.push(a);
    }
    Ok(f)
}

fn collect_world_aabb_bits(prepared: &PreparedFrame<'_>) -> Result<Vec<[[u32; 3]; 2]>, Error> {
    prepared
        .frame()
        .instances
        .iter()
        .enumerate()
        .map(|(i, inst)| {
            let a = prepared.instance_world_aabb(i, inst)?;
            Ok([a.min, a.max].map(|v| v.to_array().map(f32::to_bits)))
        })
        .collect()
}

fn main() -> Result<(), Error> {
    for pattern in [
        WeightPattern::UniformTwoBone,
        WeightPattern::SmoothFourBone,
        WeightPattern::RigidBands,
    ] {
        for p in [0, 1, 4, 8] {
            let f = build_grid_frame(160, 8, p, pattern)?;
            let mut ms = Vec::with_capacity(41);
            let mut last_stats = scrim_render_ir::PreparedSkinStats::default();
            for i in 0..48 {
                let sw = StopWatch::start();
                let prepared = PreparedFrame::prepare(std::hint::black_box(&f))?;
                last_stats = prepared.skin_stats();
                std::hint::black_box(&prepared);
                if i >= 7 {
                    ms.push(sw.elapsed_ms());
                }
            }
            ms.sort_by(|a, b| a.total_cmp(b));
            println!(
                "{}",
                serde_json::json!({
                    "mode": "serial_small",
                    "workers": 1,
                    "pattern": pattern.name(),
                    "vertices": 160 * 160,
                    "actors": 8,
                    "distinct_palettes": p,
                    "ir": f.ir_hash()?,
                    "median_ms": (ms[20] * 1000.0).round() / 1000.0,
                    "p95_ms": (ms[38] * 1000.0).round() / 1000.0,
                    "distinct_posed_pairs": last_stats.distinct_posed_pairs,
                    "posed_vertices_walked": last_stats.posed_vertices_walked,
                    "influence_blends_computed": last_stats.influence_blends_computed,
                    "normal_cofactor_fallbacks": last_stats.normal_cofactor_fallbacks,
                })
            );
        }
    }

    // Crowd scaling sweep (#354): compare serial (workers=1) vs bounded parallel (workers=4)
    // across both shared (distinct_palettes=1) and independent (distinct_palettes=160) poses,
    // verifying bit-exact AABB bits, PreparedSkinStats, and ir_hash with no timing assertions.
    for pattern in [
        WeightPattern::RigidBands,
        WeightPattern::UniformTwoBone,
        WeightPattern::SmoothFourBone,
    ] {
        for distinct_palettes in [1u64, 160] {
            let f = build_grid_frame(160, 160, distinct_palettes, pattern)?;
            let baseline = PreparedFrame::prepare(&f)?;
            let expected_bits = collect_world_aabb_bits(&baseline)?;
            let expected_stats = baseline.skin_stats();
            let expected_ir = baseline.ir_hash();

            let mut samples = [Vec::with_capacity(17), Vec::with_capacity(17)];
            for iter in 0..20usize {
                for lane in [iter % 2, 1 - iter % 2] {
                    let workers = if lane == 0 { 1 } else { 4 };
                    let sw = StopWatch::start();
                    let prepared =
                        PreparedFrame::prepare_with_workers(std::hint::black_box(&f), workers)?;
                    let bits = collect_world_aabb_bits(&prepared)?;
                    let elapsed = sw.elapsed_ms();
                    assert_eq!(bits, expected_bits);
                    assert_eq!(prepared.skin_stats(), expected_stats);
                    assert_eq!(prepared.ir_hash(), expected_ir);
                    if iter >= 3 {
                        samples[lane].push(elapsed);
                    }
                }
            }
            for s in &mut samples {
                s.sort_by(|a, b| a.total_cmp(b));
            }
            for (lane, workers) in [(0usize, 1usize), (1, 4)] {
                println!(
                    "{}",
                    serde_json::json!({
                        "mode": "crowd_workers",
                        "workers": workers,
                        "pattern": pattern.name(),
                        "vertices": 160 * 160,
                        "actors": 160,
                        "distinct_palettes": distinct_palettes,
                        "ir": expected_ir,
                        "median_ms": (samples[lane][8] * 1000.0).round() / 1000.0,
                        "p95_ms": (samples[lane][15] * 1000.0).round() / 1000.0,
                        "distinct_posed_pairs": expected_stats.distinct_posed_pairs,
                        "posed_vertices_walked": expected_stats.posed_vertices_walked,
                        "influence_blends_computed": expected_stats.influence_blends_computed,
                        "normal_cofactor_fallbacks": expected_stats.normal_cofactor_fallbacks,
                    })
                );
            }
        }
    }
    Ok(())
}
