use super::{MeshData, Vertex};
use scrim_math::hash::Fnv1a64;

// Independent reference. Keep the domains, count order, byte order, and
// returned lane order from the serial cache key, including raw float bits.
fn serial(m: &MeshData) -> [u64; 2] {
    let mut a = Fnv1a64::new();
    a.write_str("scrim-custom-mesh-a-v1");
    a.write_u64(m.vertices.len() as u64);
    a.write_u64(m.indices.len() as u64);
    a.write_bytes(bytemuck::cast_slice(&m.vertices));
    a.write_bytes(bytemuck::cast_slice(&m.indices));

    let mut b = Fnv1a64::new();
    b.write_str("scrim-custom-mesh-b-v1");
    b.write_u64(m.indices.len() as u64);
    b.write_u64(m.vertices.len() as u64);
    b.write_bytes(bytemuck::cast_slice(&m.indices));
    b.write_bytes(bytemuck::cast_slice(&m.vertices));
    [a.finish(), b.finish()]
}

#[test]
fn raw_mesh_key_matches_serial_for_either_longer_slice_and_empty_tails() {
    // The raw content key is also callable before validation. Include
    // non-triangular counts immediately around every equal-size boundary.
    let mut checked = 0;
    for n in 0..=25 {
        let vertices = (0..n)
            .map(|i| Vertex {
                position: [i as f32, -0.0, 1.25],
                normal: [0., 1., 0.],
                uv: [0.25, f32::from_bits(0x7fc0_0000 + i)],
            })
            .collect();
        let mut m = MeshData {
            vertices,
            indices: vec![],
        };
        for j in 0..=256 {
            assert_eq!(m.content_hash(), serial(&m), "v={n} i={j}");
            m.indices.push(0xfedc_ba98_u32.wrapping_mul(j + 1));
            checked += 1;
        }
    }
    assert_eq!(checked, 26 * 257);
}

#[test]
fn changed_suffix_invalidates_both_lanes() {
    let mut mesh = super::build_billboard_quad();
    mesh.validate("quad").unwrap();
    let start = mesh.content_hash();
    // Raw mesh cache keys use the host byte layout. These are the two serial
    // digests of the four-vertex, six-index quad on little-endian targets.
    #[cfg(target_endian = "little")]
    assert_eq!(start, [0x5018_80e9_6795_0427, 0xe761_6136_1762_a8b4]);
    let last = mesh.vertices.last_mut().unwrap();
    last.uv[1] += 0.5;
    let v = mesh.content_hash();
    assert_eq!(v, serial(&mesh));
    assert!(v[0] != start[0] && v[1] != start[1]);
    *mesh.indices.last_mut().unwrap() ^= 1;
    let i = mesh.content_hash();
    assert_eq!(i, serial(&mesh));
    assert!(i[0] != v[0] && i[1] != v[1]);
}

// Informational CPU measurement only. No machine-dependent timing assertions.
// cargo test --release -p scrim-render-ir --lib raw_mesh_key_bench -- --ignored --nocapture
#[test]
#[ignore = "manual CPU timing"]
fn raw_mesh_key_bench() {
    use scrim_core::time::StopWatch;
    use std::hint::black_box;

    fn time(f: fn(&MeshData) -> [u64; 2], m: &MeshData, repeats: usize) -> f64 {
        let clock = StopWatch::start();
        for _ in 0..repeats {
            black_box(f(black_box(m)));
        }
        clock.elapsed_ms() / repeats as f64
    }

    for n in [1u32, 50, 208] {
        let mut m = MeshData {
            vertices: vec![],
            indices: vec![],
        };
        let stride = n + 1;
        for y in 0..=n {
            for x in 0..=n {
                let u = x as f32 / n as f32;
                let v = y as f32 / n as f32;
                m.vertices
                    .push(Vertex::new([u, v, 0.], [0., 0., 1.], [u, v]));
                if x < n && y < n {
                    let k = y * stride + x;
                    m.indices.extend_from_slice(&[
                        k,
                        k + 1,
                        k + stride,
                        k + stride,
                        k + 1,
                        k + stride + 1,
                    ]);
                }
            }
        }
        m.validate("timing grid").unwrap();
        assert_eq!(m.content_hash(), serial(&m));
        let bytes = m.raw_byte_size();
        let iters = (8_000_000 / bytes) as usize;
        assert!(iters > 0);
        for pair in 0..12 {
            let before = || time(serial, &m, iters);
            let after = || time(MeshData::content_hash, &m, iters);
            let (a, b) = if pair % 2 == 0 {
                (before(), after())
            } else {
                let b = after();
                (before(), b)
            };
            println!(
                "mesh bytes={bytes} pair={pair} repeats={iters} serial_ms={a:.9} interleaved_ms={b:.9}"
            );
        }
    }
}
