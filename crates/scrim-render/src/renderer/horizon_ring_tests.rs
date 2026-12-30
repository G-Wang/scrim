//! Run the production WGSL dispatch with tagged inputs. Distinguish cut(a,b)
//! from cut(b,a) even when a particular interpolation would hide the error.
//! The regular area-light tests exercise the floating-point helpers and shading.
use super::*;

const ROW: usize = 18;
const CASES: usize = 64;

fn expected(case: u32) -> [u32; ROW] {
    let inside = |i: u32| case & (1u32 << i) != 0;
    let vertex = |i: u32| i + 1;
    let cut = |i, j| 8 * vertex(i) + vertex(j);
    let mut out = [0; ROW];
    out[0] = case + 1; // completion marker, including all-outside masks

    // Physical quad. Walk in the original order starting at the first
    // inside vertex after an outside one. Keep the diagonal exclusions.
    let mask = case & 15;
    if !matches!(mask, 0 | 5 | 10) {
        out[1] = 1;
        if mask == 15 {
            out[2..7].copy_from_slice(&[1, 2, 3, 4, 4]);
        } else {
            let start = (0..4u32)
                .find(|&i| inside(i) && !inside((i + 3) % 4))
                .unwrap();
            let mut i = start;
            let mut next = 2;
            while inside(i) {
                out[next] = vertex(i);
                next += 1;
                i = (i + 1) % 4;
            }
            out[next] = cut((i + 3) % 4, i);
            out[next + 1..7].fill(cut((start + 3) % 4, start));
        }
    }

    // Warped polygon. Replay the old four-way edge case split without
    // assuming the rounded signs describe a convex polygon.
    let mut push = |tag| {
        out[8 + out[7] as usize] = tag;
        out[7] += 1;
    };
    for i in 0..5 {
        let j = (i + 1) % 5;
        match (inside(i), inside(j)) {
            (false, false) => {}
            (true, true) => push(vertex(j)),
            (true, false) => push(cut(i, j)),
            (false, true) => {
                push(cut(i, j));
                push(vertex(j));
            }
        }
    }
    out
}

const TAGS: &str = r#"
struct LtcClipAccum {
    count: u32,
    entries: array<u32, 10>,
}

fn ltc_clip_horizon_edge(a: vec3<f32>, b: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(8.0 * a.x + b.x, 0.0, 0.0);
}

fn ltc_accum_push(acc: LtcClipAccum, p: vec3<f32>) -> LtcClipAccum {
    var result = acc;
    result.entries[result.count] = u32(p.x);
    result.count += 1u;
    return result;
}
"#;

const PROBE: &str = r#"
@group(0) @binding(0) var<storage, read_write> result: array<u32>;

fn corner(i: u32, mask: u32) -> vec3<f32> {
    let outside = select(-1.0, 0.0, (mask & 32u) != 0u);
    return vec3<f32>(f32(i + 1u), 0.0, select(outside, 1.0, (mask & (1u << i)) != 0u));
}

@compute @workgroup_size(1)
fn probe(@builtin(global_invocation_id) id: vec3<u32>) {
    let m = id.x;
    let base = 18u * m;
    let clipped = clip_quad_horizon_unrolled(corner(0u,m), corner(1u,m), corner(2u,m), corner(3u,m));
    result[base + 1u] = clipped.valid;
    result[base + 2u] = u32(clipped.v0.x);
    result[base + 3u] = u32(clipped.v1.x);
    result[base + 4u] = u32(clipped.v2.x);
    result[base + 5u] = u32(clipped.v3.x);
    result[base + 6u] = u32(clipped.v4.x);

    var acc: LtcClipAccum;
    for (var i = 0u; i < 5u; i++) {
        acc = ltc_accum_clip_edge(acc, corner(i,m), corner((i + 1u) % 5u,m));
    }
    result[base + 7u] = acc.count;
    for (var i = 0u; i < 10u; i++) {
        result[base + 8u + i] = acc.entries[i];
    }
    result[base] = m + 1u;
}
"#;

#[test]
fn horizon_ring_dispatch_matches_directed_order_for_every_mask() {
    // The fifth sign bit covers all warped masks. Repeat with z == 0
    // instead of z < 0 to catch a change to a non-strict horizon test.
    assert_eq!(expected(0b10101)[7], 7);
    assert_eq!(&expected(1)[1..7], &[1, 1, 10, 33, 33, 33]);
    let shader = include_str!("../shader.wgsl");
    let quad = &shader[shader.find("struct LtcClippedPentagon").unwrap()
        ..shader.find("fn eval_ltc_pentagon_unclipped(").unwrap()];
    let edge = &shader[shader.find("fn ltc_accum_clip_edge(").unwrap()
        ..shader.find("fn eval_ltc_pentagon_clipped(").unwrap()];
    let r = Renderer::new(RenderConfig {
        width: 16,
        height: 16,
        shadow_size: 256,
        backend: BackendPref::Auto,
    })
    .unwrap();
    let device = &r.device;
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("LTC directed tags"),
        source: wgpu::ShaderSource::Wgsl(format!("{TAGS}\n{quad}\n{edge}\n{PROBE}").into()),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None,
        layout: None,
        module: &module,
        entry_point: Some("probe"),
        compilation_options: Default::default(),
        cache: None,
    });
    let size = (CASES * ROW * size_of::<u32>()) as u64;
    let make_buffer = |usage| {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size,
            usage,
            mapped_at_creation: false,
        })
    };
    let output = make_buffer(wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC);
    let staging = make_buffer(wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ);
    let bindings = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: output.as_entire_binding(),
        }],
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bindings, &[]);
        pass.dispatch_workgroups(CASES as u32, 1, 1);
    }
    encoder.copy_buffer_to_buffer(&output, 0, &staging, 0, size);
    r.queue.submit([encoder.finish()]);
    let (tx, rx) = mpsc::channel();
    let view = staging.slice(..);
    view.map_async(wgpu::MapMode::Read, move |status| {
        tx.send(status).unwrap();
    });
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    rx.recv().unwrap().unwrap();
    let bytes = view.get_mapped_range().unwrap();
    let words: &[u32] = bytemuck::cast_slice(&bytes);
    assert_eq!(words.len(), CASES * ROW);
    for (m, row) in words.as_chunks::<ROW>().0.iter().enumerate() {
        assert_eq!(*row, expected(m as u32), "case {m:06b}");
    }
    drop(bytes);
    staging.unmap();
}

#[test]
#[ignore = "manual release timing with synchronous readback, compare both shader versions"]
fn horizon_cost() {
    use crate::ir::{AreaLight, Camera, Frame, Instance, Material, Primitive};
    use scrim_core::glam::Vec3;
    let mut r = Renderer::new(RenderConfig {
        width: 960,
        height: 540,
        shadow_size: 256,
        backend: BackendPref::Auto,
    })
    .unwrap();
    // A larger version of the 0/1/6-panel receiver in area_light_tests.
    let mut f = Frame {
        camera: Camera {
            eye: Vec3::new(0.0, 2.0, 4.0),
            target: Vec3::ZERO,
            fov_y_deg: 28.0,
            ..Camera::default()
        },
        instances: vec![Instance::new(
            1,
            "receiver",
            Primitive::plane(24.0, 24.0),
            Vec3::ZERO,
            Material::matte(0.65, 0.65, 0.65, 0.29),
        )],
        ..Frame::default()
    };
    f.sun.intensity = 0.0;
    f.sun.casts_shadow = false;
    f.environment.ambient_intensity = 0.0;
    f.environment.fog_density = 0.0;
    f.post_fx.hdr_pipeline = true;
    f.post_fx.tonemap = crate::ir::TonemapMode::AgX;
    eprintln!("adapter {:?}", r.adapter_summary());
    let mut unlit = 0.0;
    // The lower height puts two corners on each side of the floor.
    for (count, y) in [(0, 0.625), (1, 0.625), (6, 0.625), (6, 0.25)] {
        f.area_lights = (0..count)
            .map(|i| {
                let x = (i as f32 - 0.5 * (count as f32 - 1.0)) * 0.35;
                AreaLight::new(Vec3::new(x, y, -1.75), [0.84, 0.5625], [1.0; 3], 1.0)
            })
            .collect();
        let image = r.render(&f).unwrap();
        for _ in 0..3 {
            r.render(&f).unwrap();
        }
        let start = std::time::Instant::now();
        for _ in 0..24 {
            r.render(&f).unwrap();
        }
        let ms = start.elapsed().as_secs_f64() * 1000.0 / 24.0;
        let last = r.render(&f).unwrap();
        assert!(image.rgba() == last.rgba());
        let metrics = image.metrics();
        let luma = metrics.mean_luma;
        if count == 0 {
            unlit = luma;
        } else {
            assert!(luma > unlit, "receiver must be lit");
        }
        println!("panels,{count},{y},{ms:.6},{}", metrics.pixel_hash);
    }
}
