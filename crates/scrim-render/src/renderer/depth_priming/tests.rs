use super::super::*;
use super::{Mirror, eligible, opaque_end};
use crate::ir::{Material, PlanarReflectionConfig, TransmissionConfig};

fn renderer(width: u32, height: u32) -> Renderer {
    Renderer::new(RenderConfig {
        width,
        height,
        shadow_size: MIN_SHADOW_SIZE,
        backend: if cfg!(target_os = "macos") {
            BackendPref::Auto
        } else {
            BackendPref::Software
        },
    })
    .unwrap()
}

fn cards() -> Frame {
    let mut f = Frame::default();
    f.post_fx.hdr_pipeline = true;
    f.sun.casts_shadow = false;
    f.sun.intensity = 0.0;
    f.environment.ambient_intensity = 0.0;
    f.environment.fog_density = 0.0;
    f.camera.eye = Vec3::new(0.0, 0.0, 5.0);
    f.camera.target = Vec3::ZERO;
    f.camera.near = 0.1;
    f.camera.far = 60.0;
    let card = Primitive::cube(1.75, 1.5, 0.01);
    for (i, (z, c)) in [(-1.0, Vec3::Z), (0.0, Vec3::X), (0.0, Vec3::Y)]
        .into_iter()
        .enumerate()
    {
        f.instances.push(Instance::new(
            i as u64 + 1,
            format!("card-{i}"),
            card.clone(),
            Vec3::new(0.0, 0.0, z),
            Material::emissive(c.x, c.y, c.z, 3.0),
        ));
    }
    f
}

// The existing readback helper returns all four bytes in order for a
// single-channel Depth32Float texture. Compare the stored bits directly.
fn depth(r: &Renderer, f: &Frame) -> Option<RenderedImage> {
    if !f.post_fx.hdr_pipeline {
        return None;
    }
    let tex = r.hdr.as_ref().unwrap().scene_depth_view.texture();
    tex.usage()
        .contains(wgpu::TextureUsages::COPY_SRC)
        .then(|| {
            post_fx_tests::readback_texture(
                &r.device,
                &r.queue,
                tex,
                tex.width(),
                tex.height(),
                tex.format(),
            )
        })
}

// Known foreground in these fixtures lies strictly between the clip planes.
// An unused, zero-initialized readback must not count as a drawn object.
fn interior(px: &[u8; 4]) -> bool {
    let z = f32::from_ne_bytes(*px);
    0.0 < z && z < 1.0
}

fn compare(r: &mut Renderer, f: &Frame, draws: usize) -> RenderedImage {
    let hash = f.ir_hash().unwrap();
    r.set_depth_priming_enabled(false);
    let original = r.render(f).unwrap();
    let z = depth(r, f);
    let base = r.last_render_stats().unwrap().clone();
    assert_eq!(base.depth_prime_draws + base.reflection_prime_draws, 0);
    r.set_depth_priming_enabled(true);
    let primed = r.render(f).unwrap();
    if let Some(original_z) = z {
        let primed_z = depth(r, f).unwrap();
        assert!(original_z.rgba().as_chunks::<4>().0.iter().any(interior));
        assert!(
            original_z.rgba() == primed_z.rgba(),
            "stored scene depth changed"
        );
    }
    let stats = r.last_render_stats().unwrap();
    assert_eq!(stats.depth_prime_draws, draws);
    assert_eq!(stats.per_view[0].depth_prime_draws, draws);
    assert_eq!(stats.opaque_draws, base.opaque_draws + draws);
    assert_eq!(stats.translucent_draws, base.translucent_draws);
    assert_eq!(stats.main_draws, base.main_draws + draws);
    assert_eq!(
        stats.reflection_draws,
        base.reflection_draws + stats.reflection_prime_draws
    );
    assert_eq!(
        stats.per_view[0].reflection_prime_draws,
        stats.reflection_prime_draws
    );
    assert_eq!(stats.shadow_draws, base.shadow_draws);
    assert_eq!(hash, f.ir_hash().unwrap());
    let changed = original
        .rgba()
        .as_chunks::<4>()
        .0
        .iter()
        .zip(primed.rgba().as_chunks::<4>().0)
        .filter(|(a, b)| a != b)
        .count();
    assert_eq!(changed, 0, "solid-color fixture changed");
    primed
}

#[test]
fn warm_and_draw_share_camera_and_mirror_pipelines() {
    let mut r = renderer(128, 96);
    let mut f = cards();
    r.set_depth_priming_enabled(true);
    f.post_fx.hdr_pipeline = false;
    f.planar_reflection = Some(PlanarReflectionConfig::new(-0.65));
    for card in &mut f.instances {
        card.scale.y = 0.2;
    }
    f.instances[0].material.reflection_strength = 0.5;
    assert_eq!(
        r.warm_passes(&f)
            .unwrap()
            .counts
            .depth_prime_pipelines_built,
        0
    );
    r.render(&f).unwrap();
    let s = r.last_render_stats().unwrap();
    assert_eq!(s.reflection_passes, 1);
    assert_eq!(s.depth_prime_draws + s.reflection_prime_draws, 0);
    assert!(r.priming.main.is_none() && r.priming.mirror.is_none());

    f.post_fx.hdr_pipeline = true;
    r.set_depth_priming_enabled(false);
    let hdr = r.warm_passes(&f).unwrap();
    assert_eq!(hdr.counts.hdr_pipelines_built, 1);
    assert_eq!(hdr.counts.depth_prime_pipelines_built, 0);
    r.set_depth_priming_enabled(true);
    let warm = r.warm_passes(&f).unwrap();
    assert_eq!(warm.counts.depth_prime_pipelines_built, 2);
    assert_eq!(warm.total_pipelines_built(), 2);
    assert!(r.priming.main.is_some() && r.priming.mirror.is_some());
    assert!(r.warm_passes(&f).unwrap().is_noop());
    r.render(&f).unwrap();
    let s = r.last_render_stats().unwrap();
    assert!(s.pass_setup.is_empty());
    assert!(s.depth_prime_draws > 0 && s.reflection_prime_draws > 0);
    assert_eq!(
        r.warm_passes_for_size(&f, 160, 120)
            .unwrap()
            .total_pipelines_built(),
        0
    );

    let mut r = renderer(128, 96);
    r.set_depth_priming_enabled(true);
    r.render(&f).unwrap();
    assert_eq!(
        r.last_render_stats()
            .unwrap()
            .pass_setup
            .depth_prime_pipelines_built,
        2
    );
    assert!(r.warm_passes(&f).unwrap().is_noop());
}

#[test]
fn hidden_card_highlight_survives_primed_hdr_post_processing() {
    let mut r = renderer(127, 119);
    assert!(!r.depth_priming_enabled());
    let mut f = cards();
    f.post_fx.contact_ao.enabled = true;
    f.post_fx.outline.enabled = true;
    f.post_fx.depth_fog = true;
    f.environment.fog_density = 0.05;
    let plain = r.render(&f).unwrap();
    assert_eq!(r.last_render_stats().unwrap().depth_prime_draws, 0);
    let passes = r.passes.highlight_passes;
    f.occluded_highlight = Some(crate::OccludedHighlightConfig {
        ids: vec![1],
        color: [0.0, 1.0, 0.0],
        opacity: 1.0,
        depth_threshold: 0.0,
    });
    let highlighted = compare(&mut r, &f, 1);
    assert_eq!(r.passes.highlight_passes, passes + 4);
    assert_ne!(plain.pixel(63, 59), highlighted.pixel(63, 59));
    assert_eq!(highlighted.pixel(63, 59), Some([0, 255, 0, 255]));
    assert_eq!(plain.pixel(0, 0), highlighted.pixel(0, 0));
}

#[test]
fn same_color_order_and_ties_then_sdr_transparent_background() {
    let mut r = renderer(128, 96);
    let mut f = cards();
    r.render(&f).unwrap();
    assert_eq!(r.last_render_stats().unwrap().opaque_draws, 1);
    assert!(r.priming.main.is_none());
    let center = (48 * 128 + 64) * 4;
    for winner in [0, 1] {
        let img = compare(&mut r, &f, 1);
        assert!(img.rgba()[center + winner] > 180);
        assert!(img.rgba()[center + 1 - winner] < 50);
        assert_eq!(img.rgba()[center + 3], 255);
        f.instances.swap(1, 2);
    }
    assert!(r.priming.main.is_some());
    assert!(r.priming.mirror.is_none());
    f.environment.transparent_background = true;
    f.post_fx.hdr_pipeline = false;
    let img = compare(&mut r, &f, 0);
    assert_eq!(img.rgba()[3], 0);
}

#[test]
fn mixed_cutout_keeps_one_batch_and_refraction_keeps_the_opaque_snapshot() {
    let mut r = renderer(128, 96);
    let mut f = cards();
    f.instances[1].material.alpha_cutoff = Some(0.5);
    f.instances[1].material.albedo[3] = 0.25;
    f.instances[1].position.z = 1.0;
    let img = compare(&mut r, &f, 0);
    assert!(img.rgba()[(48 * 128 + 64) * 4 + 1] > 180);
    assert_eq!(r.last_render_stats().unwrap().opaque_draws, 1);
    // Preparing an HDR pipeline does not depend on what survives culling.
    assert_eq!(
        r.last_render_stats()
            .unwrap()
            .pass_setup
            .depth_prime_pipelines_built,
        1
    );
    f.instances[1].material.alpha_cutoff = None;
    f.instances[1].material.transmission = TransmissionConfig::new(0.8, 1.5, 0.2);
    compare(&mut r, &f, 2);
    let stats = r.last_render_stats().unwrap();
    assert_eq!(
        stats.refraction_passes,
        usize::from(r.hdr_caps.refraction_supported())
    );
    assert_eq!(stats.translucent_draws, 1);
}

fn item(idx: u32) -> DrawItem {
    DrawItem {
        idx,
        key: String::new(),
        is_custom: false,
        skin_palette: None,
        surface_shader: None,
        mat_key: texture::MaterialTextureKey::default(),
        cast_shadow: false,
        alpha_masked: false,
        translucent: false,
        reflective_receiver: false,
        refractive: false,
    }
}

#[test]
fn gaps_unknown_bounds_and_skinned_or_masked_batches() {
    let mut items = [item(0), item(1), item(2), item(3)];
    let known = Some(Aabb {
        min: Vec3::ZERO,
        max: Vec3::ONE,
    });
    let mask = [true, false, true, true];
    assert_eq!(opaque_end(&items, &mask, 0), 1);
    assert_eq!(opaque_end(&items, &mask, 2), 4);
    assert!(eligible(&items[2..], &[None, None, known, known], None));
    assert!(!eligible(&items[2..], &[known, known, known, None], None));
    items[3].alpha_masked = true;
    assert_eq!(opaque_end(&items, &mask, 2), 4);
    assert!(!eligible(&items[2..], &[known; 4], None));
    items[3].alpha_masked = false;
    items[3].skin_palette = Some(7);
    assert_eq!(opaque_end(&items, &mask, 2), 3);
    assert!(!eligible(&items[3..], &[known; 4], None));
}

#[test]
fn mirror_requires_clearance_on_the_correct_side() {
    let bbox = |low, high| Aabb {
        min: Vec3::splat(low),
        max: Vec3::splat(high),
    };
    for side in [-1.0, 1.0] {
        let m = Mirror {
            plane_y: 2048.0,
            side,
            bias: 0.02,
        };
        assert!(!m.retained(bbox(2047.99, 2048.01)));
        assert!(!m.retained(bbox(-1_048_576.0, 1_048_576.0 + 0.125)));
        assert_eq!(m.retained(bbox(2049.0, 2050.0)), side > 0.0);
        assert_eq!(m.retained(bbox(2046.0, 2047.0)), side < 0.0);
    }
}

#[test]
fn mirror_skips_cancellation_and_straddler_without_hiding_the_beacon() {
    let mut r = renderer(128, 96);
    let mut f = cards();
    f.camera.eye = Vec3::new(0.0, 2.2, 5.5);
    f.camera.target = Vec3::new(0.0, -0.2, 0.0);
    f.camera.fov_y_deg = 36.0;
    let plane = 0.11;
    f.planar_reflection = Some(
        PlanarReflectionConfig::new(plane)
            .with_resolution_scale(1.0)
            .with_clip_bias(0.0),
    );
    f.instances = vec![
        Instance::new(
            1,
            "mirror",
            Primitive::plane(10.0, 10.0),
            Vec3::Y * plane,
            Material::matte(0.01, 0.01, 0.01, 0.05).with_reflection_strength(1.0),
        ),
        Instance::new(
            2,
            "beacon",
            Primitive::cube(1.8, 0.5, 1.8),
            Vec3::new(0.0, 3.2, -5.0),
            Material::emissive(1.0, 0.0, 0.0, 4.0),
        ),
        Instance::new(
            3,
            "crossing",
            Primitive::cube(0.2, 0.2, 0.2),
            Vec3::new(1.0, plane, 0.0),
            Material::default(),
        ),
    ];
    // The overhead beacon is outside the main view but visible in the mirror.
    let control = compare(&mut r, &f, 2);
    assert_eq!(r.last_render_stats().unwrap().reflection_prime_draws, 1);
    let red = |img: &RenderedImage| {
        img.rgba()
            .as_chunks::<4>()
            .0
            .iter()
            .filter(|p| p[0] > 150 && p[1] < 60 && p[2] < 60)
            .count()
    };
    assert!(red(&control) > 50);

    // World y is 0.125 with separate rounding, 0.09375 with contraction.
    // A downward-facing card can occlude the reflection from below. Its
    // transformed CPU box alone says the card is safely above the mirror.
    let mut card = crate::mesh::build_plane(scrim_core::glam::Vec2::new(0.25, 2.5), 1);
    for v in &mut card.vertices {
        v.position[1] = 8193.0;
        v.normal[1] = -1.0;
    }
    for tri in card.indices.as_chunks_mut::<3>().0 {
        tri.swap(0, 1);
    }
    f.custom_meshes.insert("card".into(), card);
    f.instances.push(
        Instance::new(
            4,
            "cancelling card",
            Primitive::Custom("card".into()),
            Vec3::new(0.0, -1_049_472.0, 0.0),
            Material::default(),
        )
        .with_scale(Vec3::new(1.0, 128.09375, 1.0))
        .with_cast_shadow(false),
    );
    let image = compare(&mut r, &f, 3);
    assert_eq!(r.last_render_stats().unwrap().reflection_prime_draws, 2);
    assert!(red(&image) > 50);

    // Inspect the prime alone, even on devices where the color pass would
    // accept the cancelling card and hide an unsafe bound. A regular card
    // with exactly the same rounded CPU height must prime many pixels.
    if depth(&r, &f).is_some() {
        // Compare the actual mirror pass too. Give each arm a fresh depth
        // attachment of the same size and format, adding only copy access.
        let mut mirror_depth = |enabled| {
            r.set_depth_priming_enabled(enabled);
            let mirror = r.planar_reflection.as_mut().unwrap();
            let t = mirror.depth_view.texture();
            let (w, h, format) = (t.width(), t.height(), t.format());
            let (target, view) = post_fx_tests::make_target(&r.device, format, w, h);
            mirror.depth_view = view;
            r.render(&f).unwrap();
            let stats = r.last_render_stats().unwrap();
            assert_eq!(stats.reflection_passes, 1);
            assert_eq!(stats.reflection_prime_draws, if enabled { 2 } else { 0 });
            assert_eq!(
                r.planar_reflection.as_ref().unwrap().depth_view.texture(),
                &target
            );
            post_fx_tests::readback_texture(&r.device, &r.queue, &target, w, h, format)
        };
        let original = mirror_depth(false);
        let primed = mirror_depth(true);
        // An untouched texture reads back as zeros. Require both geometry and sky.
        let samples = original.rgba().as_chunks::<4>().0;
        let written = samples.iter().filter(|px| interior(px)).count();
        assert!(
            written > 50 && samples.contains(&1.0f32.to_ne_bytes()),
            "mirror readback must contain both geometry and sky"
        );
        assert!(
            original.rgba() == primed.rgba(),
            "stored mirror depth changed"
        );

        assert_eq!(primed_card_pixels(&r, &f), 0);
        for v in &mut f.custom_meshes.get_mut("card").unwrap().vertices {
            v.position[1] = 0.125;
        }
        f.instances[3].position = Vec3::ZERO;
        f.instances[3].scale = Vec3::ONE;
        r.render(&f).unwrap();
        assert!(primed_card_pixels(&r, &f) > 50);
    } else {
        eprintln!("Skipped mirror depth inspection, scene depth texture lacks COPY_SRC");
    }
}

fn primed_card_pixels(r: &Renderer, f: &Frame) -> usize {
    let image = prime_only(r, f, 3, true);
    let samples = image.rgba().as_chunks::<4>().0;
    assert!(
        samples
            .iter()
            .all(|px| *px == 1.0f32.to_ne_bytes() || interior(px))
    );
    samples.iter().filter(|px| interior(px)).count()
}

fn prime_only(r: &Renderer, f: &Frame, idx: u32, reflected: bool) -> RenderedImage {
    let hdr = r.hdr.as_ref().unwrap();
    let mut encoder = r.device.create_command_encoder(&Default::default());
    let mirror = reflected.then(|| {
        let mirror = r.planar_reflection.as_ref().unwrap();
        encoder.copy_buffer_to_buffer(
            &mirror.uniform_staging_buf,
            0,
            &r.uniform_buf,
            0,
            size_of::<FrameUniformsGpu>() as u64,
        );
        let cfg = f.planar_reflection.as_ref().unwrap();
        assert!(f.camera.eye.y > cfg.plane_y);
        Mirror {
            plane_y: cfg.plane_y,
            side: 1.0,
            bias: cfg.clip_bias,
        }
    });
    // Isolate the actual production emitter, keeping the instance indices
    // from the preceding render and hiding the prefix via its visibility mask.
    let mut items = Vec::new();
    let mut visible = Vec::new();
    let mut bounds = Vec::new();
    for (i, inst) in f.instances.iter().enumerate() {
        let mut draw = item(i as u32);
        draw.key = match &inst.mesh {
            Primitive::Custom(name) => {
                draw.is_custom = true;
                name.clone()
            }
            _ => primitive_cache_key(&inst.mesh),
        };
        visible.push(draw.idx >= idx);
        items.push(draw);
        bounds.push(f.instance_world_aabb(inst).ok());
    }
    {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &hdr.scene_hdr_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations::default(),
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &hdr.scene_depth_view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(1.0),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            ..Default::default()
        });
        assert_eq!(
            r.prime_depth(
                &mut pass,
                &items,
                &visible,
                &BTreeMap::new(),
                &bounds,
                mirror
            ),
            1
        );
    }
    r.queue.submit([encoder.finish()]);
    depth(r, f).unwrap()
}

#[test]
fn camera_prime_draws_both_visible_instances_and_skips_the_prefix() {
    let mut r = renderer(128, 96);
    let mut f = cards();
    f.instances[1].position.x = -2.25;
    f.instances[2].position.x = 2.25;
    r.set_depth_priming_enabled(true);
    r.render(&f).unwrap();
    let Some(z) = depth(&r, &f) else {
        eprintln!("Skipped instance range inspection, scene depth texture lacks COPY_SRC");
        return;
    };
    let center = 48 * 128 + 64;
    let clear = 1.0f32.to_ne_bytes();
    assert!(interior(&z.rgba().as_chunks::<4>().0[center]));
    let bound = prime_only(&r, &f, 1, false);
    let pixels = bound.rgba().as_chunks::<4>().0;
    assert_eq!(pixels[center], clear);
    for half in [&pixels[center - 64..center], &pixels[center..center + 64]] {
        assert!(half.iter().filter(|p| interior(p)).count() > 4);
    }
}

// Host boundary model of the guard, independent of rasterization. The GPU
// test below checks actual Depth32Float storage, clipping and saturation.
#[test]
fn rounded_bounds_preserve_strict_less_and_first_writer_ties() {
    let guard = |z: f32, trial: f32| {
        if z >= 0.0 && trial > z { trial } else { 1.0 }
    };
    for z in [
        -0.0_f32,
        0.0,
        f32::from_bits(1),
        f32::MIN_POSITIVE,
        0.5,
        1.0_f32.next_down(),
        1.0,
    ] {
        let trial = scrim_math::dmath::min(1.0, z + 0.00001);
        for b in [guard(z, trial), guard(z, z), guard(z, z.next_down())] {
            let winner = |start| {
                [(z.next_up(), 1), (z, 2), (z, 3)]
                    .into_iter()
                    .fold((start, 0), |p, f| if f.0 < p.0 { f } else { p })
            };
            let (depth, id) = winner(b);
            let (expected, original) = winner(1.0);
            assert_eq!((depth.to_bits(), id), (expected.to_bits(), original));
        }
    }
    let halfway = 0.5_f32 + 0.25 * f32::EPSILON;
    assert_eq!(halfway, 0.5);
    assert_eq!(guard(0.5, halfway), 1.0);
    assert_eq!(guard(f32::NAN, 0.5), 1.0);
    assert_eq!(guard(0.5, f32::NAN), 1.0);
    assert_eq!(guard(-f32::from_bits(1), 0.5), 1.0);
}

#[test]
fn camera_prime_strictly_separates_real_surfaces_and_clamps_at_clear() {
    let mut r = renderer(128, 96);
    let mut f = cards();
    r.set_depth_priming_enabled(true);
    r.render(&f).unwrap();
    let Some(z) = depth(&r, &f) else {
        eprintln!("Skipped camera depth inspection, scene depth texture lacks COPY_SRC");
        return;
    };
    let center =
        |img: &RenderedImage| f32::from_ne_bytes(img.rgba().as_chunks::<4>().0[48 * 128 + 64]);
    let near = center(&z);
    let prime = prime_only(&r, &f, 1, false);
    assert_eq!(prime.rgba().as_chunks::<4>().0[0], 1.0f32.to_ne_bytes());
    let bound = center(&prime);
    f.instances.truncate(1);
    r.render(&f).unwrap();
    let far = center(&depth(&r, &f).unwrap());
    assert!(
        0.0 < near && near < bound && bound < far && far < 1.0,
        "{near} {bound} {far}"
    );
    f.instances[0].position.z = -54.95;
    r.render(&f).unwrap();
    let real = center(&depth(&r, &f).unwrap());
    assert!(real < 1.0 && real > 0.99999, "{real}");
    assert_eq!(center(&prime_only(&r, &f, 0, false)), 1.0);

    // The tilted front face crosses the near plane. Every primed
    // sample must either stay at clear or have a strictly closer witness.
    f.instances[0].position.z = 4.85;
    f.instances[0].rotation = scrim_math::spatial::quat_from_rotation_y(0.9);
    compare(&mut r, &f, 1);
    let real = depth(&r, &f).unwrap();
    let bound = prime_only(&r, &f, 0, false);
    let mut touched = 0;
    for (z, b) in real
        .rgba()
        .as_chunks::<4>()
        .0
        .iter()
        .zip(bound.rgba().as_chunks::<4>().0)
    {
        let (z, b) = (f32::from_ne_bytes(*z), f32::from_ne_bytes(*b));
        if b != 1.0 {
            assert!(0.0 <= z && z < b && b < 1.0);
            touched += 1;
        }
    }
    assert!(touched > 100 && touched < 128 * 96);
}

#[test]
fn custom_surface_cutoff_multiview_and_probe_bake() {
    use crate::ir::ReflectionProbeBakeSpec;
    use crate::multiview::{
        InstanceSelection, MultiviewCapture, MultiviewConfig, ViewCamera, ViewSpec,
    };
    use crate::surface_shader::SurfaceShaderData;
    let mut r = renderer(128, 96);
    let mut f = cards();
    f.surface_shaders.insert(1, SurfaceShaderData::new(
        "fn eval_surface(in: SurfaceInput) -> SurfaceOutput { var o = surface_output_from_input(in); o.alpha = 0.0; return o; }"
    ).unwrap());
    f.instances[1].material.surface_shader = Some(1);
    let center = (48 * 128 + 64) * 4;
    // User alpha alone cannot punch a hole in an opaque draw. A cutoff can.
    let solid = compare(&mut r, &f, 3);
    assert!(solid.rgba()[center] > 180);
    f.instances[1].material.alpha_cutoff = Some(0.5);
    let cut = compare(&mut r, &f, 2);
    assert!(cut.rgba()[center + 1] > 180);

    let mut away = f.camera.clone();
    away.target = away.eye + Vec3::Z;
    let mut capture = MultiviewCapture::new(MultiviewConfig {
        selection: InstanceSelection::Ids(vec![1, 2, 3]),
        isolate: false,
        views: vec![
            ViewSpec {
                name: "front".into(),
                camera: ViewCamera::Absolute(f.camera.clone()),
            },
            ViewSpec {
                name: "back".into(),
                camera: ViewCamera::Absolute(away),
            },
        ],
        width: 128,
        height: 96,
        max_ticks: 1,
        cols: 2,
        pad: 0,
    })
    .unwrap();
    capture.capture_frame(&mut r, &f).unwrap();
    let stats = r.last_render_stats().unwrap().clone();
    let images = capture.finish().unwrap().images;
    assert!(images[0].rgba() == cut.rgba());
    assert!(images[1].rgba() != cut.rgba());
    assert_eq!(stats.depth_prime_draws, 2);
    assert_eq!(stats.per_view[0].depth_prime_draws, 2);
    assert_eq!(stats.per_view[1].depth_prime_draws, 0);

    let spec = ReflectionProbeBakeSpec::new(Vec3::new(0.0, 0.0, 2.0))
        .with_face_size(32)
        .with_probe_size(16)
        .with_mip_levels(3);
    // Equal probe colors would also pass if we primed a bake successfully.
    // Evict the lazy camera pipeline and verify the bake uses neither path.
    assert!(r.depth_priming_enabled());
    assert!(r.priming.main.take().is_some());
    assert!(r.priming.mirror.is_none());
    let on = r.bake_reflection_probe(&f, &spec).unwrap();
    assert!(r.depth_priming_enabled());
    assert!(r.priming.main.is_none());
    assert!(r.priming.mirror.is_none());
    r.set_depth_priming_enabled(false);
    let off = r.bake_reflection_probe(&f, &spec).unwrap();
    assert!(!r.depth_priming_enabled());
    assert_eq!(on.content_hash(), off.content_hash());
    assert_eq!(r.last_render_stats(), Some(&stats));
}

// Reproducible controls for the cost of extra geometry. The ordinary
// renderer includes readback. Never gate CI on timing or print a best run.
#[test]
#[ignore = "manual hardware timing with synchronized readback"]
fn headroom_cost() {
    use scrim_core::time::StopWatch;
    let mut r = Renderer::new(RenderConfig {
        width: 640,
        height: 360,
        shadow_size: MIN_SHADOW_SIZE,
        backend: BackendPref::Hardware,
    })
    .expect("hardware adapter for manual timing");
    eprintln!("Timing adapter {:?}", r.adapter_summary());
    for (order, layers) in [
        ("single", 1),
        ("front", 12),
        ("equal", 12),
        ("back", 12),
        ("tiles", 192),
    ] {
        let mut f = cards();
        let card = f.instances[1].clone();
        f.instances.clear();
        for i in 0..layers {
            let mut c = card.clone();
            c.id = i + 1;
            c.position.z = match order {
                "front" => 1.0 - 0.1 * i as f32,
                "back" => 0.1 * i as f32 - 0.1,
                _ => 0.0,
            };
            if order == "tiles" {
                // Two alternating mesh keys force one draw per small,
                // disjoint tile to expose CPU and vertex overhead.
                let h = if i % 2 == 0 { 0.09 } else { 0.10 };
                c.mesh = Primitive::cube(0.10, h, 0.01);
                c.position.x = (i % 16) as f32 * 0.26 - 1.95;
                c.position.y = (i / 16) as f32 * 0.26 - 1.43;
            }
            f.instances.push(c);
        }
        compare(
            &mut r,
            &f,
            if order == "tiles" { layers as usize } else { 1 },
        );
        let mut sample = |on| {
            r.set_depth_priming_enabled(on);
            let t = StopWatch::start();
            for _ in 0..6 {
                r.render(&f).unwrap();
            }
            t.elapsed_ms() / 6.0
        };
        sample(false);
        sample(true);
        for i in 0..12 {
            let ba = matches!(i % 4, 1 | 2);
            let x = sample(ba);
            let y = sample(!ba);
            let (a, b) = if ba { (y, x) } else { (x, y) };
            let first = if ba { "on" } else { "off" };
            println!("headroom,{order},{layers},{i},{first},{a:.6},{b:.6}");
        }
    }
}

#[test]
fn custom_billboard_rejects_builtin_shadowing_and_skips_depth_priming() {
    use crate::surface_shader::SurfaceShaderData;
    let mut f = cards();
    let mut r = renderer(128, 96);
    f.instances.truncate(2);

    // Preflight must reject module-scope shadowing of WGSL built-ins such as `inverseSqrt`,
    // preventing user snippets from hijacking `vs_main`'s billboard basis calculation.
    let err = SurfaceShaderData::new(
        "fn inverseSqrt(x: f32) -> f32 { return 0.0; }
         fn eval_surface(in: SurfaceInput) -> SurfaceOutput { return surface_output_from_input(in); }",
    )
    .expect_err("module-scope shadowing of WGSL built-in inverseSqrt must be rejected");
    assert_eq!(err.code, "E-RENDER");
    assert!(
        err.message.contains("inverseSqrt"),
        "expected error mentioning inverseSqrt, got {:?}",
        err.message
    );

    // A valid custom-shaded billboard skips depth priming (`draws == 1`) and still renders red.
    f.surface_shaders.insert(
        1,
        SurfaceShaderData::new(
            "fn eval_surface(in: SurfaceInput) -> SurfaceOutput { return surface_output_from_input(in); }",
        )
        .unwrap(),
    );
    f.instances[1].mesh = Primitive::billboard(1.0, 1.0);
    f.instances[1].material.surface_shader = Some(1);
    let img = compare(&mut r, &f, 1);
    assert!(img.rgba()[(48 * 128 + 64) * 4] > 180);

    // Reuse the instance slot and cached mesh without the custom shader (`draws == 2`).
    f.instances[1].material.surface_shader = None;
    let regular = compare(&mut r, &f, 2);
    assert!(regular.rgba()[(48 * 128 + 64) * 4] > 180);
}
