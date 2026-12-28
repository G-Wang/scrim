use super::*;
use crate::multiview::tests::{config, fixture};
use crate::{BackendPref, Material, Primitive, TextureData};
use scrim_core::{App, Config};

#[test]
fn failed_second_sample_preserves_first_and_can_retry() {
    let mut f = fixture();
    f.textures
        .insert(1, TextureData::from_rgba_srgb(1, 1, vec![255; 4]).unwrap());
    f.instances[1].material.base_color_texture = Some(1);
    f.tick = 1;
    f.elapsed_s = 0.1;
    let original = f.clone();
    let buffers = |f: &Frame| {
        (
            f.instances.as_ptr(),
            f.custom_meshes["piece"].vertices.as_ptr(),
            f.textures[&1].rgba().as_ptr(),
        )
    };
    let base = buffers(&f);
    let mut capture = MultiviewCapture::new(config()).unwrap();
    let fake = || RenderedImage::filled(131, 89, [9; 4]).unwrap();
    let ok =
        |_: &PreparedFrame<'_>, _: &[Instance], cameras: &[Camera]| Ok(vec![fake(); cameras.len()]);
    capture.capture(&f, ok).unwrap();
    assert_eq!(f, original);
    let first = capture.metadata.clone();
    let first_images = capture.images.clone();
    f.tick = 2;
    f.elapsed_s = 0.2;
    let failure = capture
        .capture(&f, |_, instances, cameras| {
            assert_eq!(instances.len(), 3);
            assert_eq!(cameras.len(), 3);
            assert_eq!(instances[0].material.base_color_texture, Some(1));
            let mut images = Vec::new();
            for (i, _) in cameras.iter().enumerate() {
                if i == 1 {
                    return Err(render_err("second camera failed"));
                }
                images.push(fake());
            }
            Ok(images)
        })
        .unwrap_err();
    assert!(failure.message.contains("tick 2") && failure.message.contains("second camera failed"));
    assert!(capture.capture(&f, |_, _, _| Ok(vec![fake()])).is_err());
    assert_eq!(buffers(&f), base);
    assert_eq!(capture.metadata, first);
    assert_eq!(capture.images, first_images);
    assert_eq!(capture.metadata.last().unwrap().tick, 1);
    capture.capture(&f, ok).unwrap();
    for (tick, elapsed_s) in [(1, 0.3), (2, 0.1), (3, 0.1)] {
        f.tick = tick;
        f.elapsed_s = elapsed_s;
        let e = capture
            .capture(&f, |_, _, _| panic!("out of order"))
            .unwrap_err();
        assert_eq!(e.code, "E-RENDER");
    }
    let out = capture.finish().unwrap();
    assert_eq!(&out.metadata[..3], first.as_slice());
    assert_eq!(out.metadata.last().unwrap().tick, 2);
    assert_eq!(out.images.len(), 6);
    assert!(MultiviewCapture::new(config()).unwrap().finish().is_err());
}

#[test]
fn one_extraction_per_sample_during_pause() {
    // The stronger hardware variant is also run explicitly on desktop Vulkan.
    let backend = if cfg!(target_os = "macos") {
        BackendPref::Auto
    } else {
        BackendPref::Software
    };
    check_device(backend);
}

#[test]
#[ignore = "requires a physical GPU"]
fn hardware_multiview() {
    check_device(BackendPref::Hardware);
}

fn check_device(backend: BackendPref) {
    let cfg = config();
    let mut renderer = Renderer::new(RenderConfig {
        width: cfg.width,
        height: cfg.height,
        shadow_size: 128,
        backend,
    })
    .unwrap();
    let mut capture = MultiviewCapture::new(cfg.clone()).unwrap();
    let mut sim = App::new().build(&Config::default()).unwrap();
    let mut calls = 0;
    let mut extract = |sim: &scrim_core::Sim| {
        calls += 1;
        let scene = fixture();
        Frame {
            instances: scene.instances,
            custom_meshes: scene.custom_meshes,
            ..Frame::from_sim(sim).unwrap()
        }
    };
    let mut frames = Vec::new();
    for i in 0..3 {
        if i != 1 {
            sim.step().unwrap();
        }
        let before = sim.state_hash().unwrap();
        let mut f = extract(&sim);
        if i == 2 {
            f.instances[2].position += Vec3::new(0.45, 1.05, 0.2);
        }
        f.textures.insert(
            5,
            TextureData::from_rgba_srgb(1, 1, [121, 35, 86, 255]).unwrap(),
        );
        f.instances[2].material.base_color_texture = Some(5);
        // An excluded instance has its own assets. Keep them in the IR hash
        // without paying for their uploads until we actually draw the context.
        f.custom_meshes.insert(
            "context".into(),
            crate::build_cube(Vec3::new(0.4, 0.7, 0.25)),
        );
        f.instances[0].mesh = Primitive::Custom("context".into());
        f.textures.insert(
            7,
            TextureData::from_rgba_srgb(1, 1, [35, 86, 121, 255]).unwrap(),
        );
        f.instances[0].material.base_color_texture = Some(7);
        let original = f.clone();
        let ptr = f.instances.as_ptr();
        let source = f.ir_hash().unwrap();
        capture.capture_frame(&mut renderer, &f).unwrap();
        assert_eq!(sim.state_hash().unwrap(), before);
        assert_eq!(f, original);
        assert_eq!(ptr, f.instances.as_ptr());
        assert_eq!(f.ir_hash().unwrap(), source);
        assert_eq!(capture.metadata[3 * i].source_ir_hash, source);
        frames.push(f);
    }
    assert_eq!(calls, 3);
    let f = &frames[2];
    assert!(capture.capture_frame(&mut renderer, f).is_err());
    assert_eq!(renderer.cached_texture_count(), 1);
    let passes = renderer.passes;
    // Frame 0 uploads custom mesh "piece" + 3 instances; paused frame 1 reuses both (0 uploads);
    // frame 2 reuses "piece" and uploads only the moved instance slice.
    assert_eq!(
        (
            passes.mesh_uploads,
            passes.instance_uploads,
            passes.shadows,
            passes.views
        ),
        (1, 2, 3, 9)
    );
    let out = capture.finish().unwrap();
    assert_eq!(out.images.len(), 9);
    assert_eq!(out.metadata.len(), 9);
    assert_eq!(
        (out.sheet.width(), out.sheet.height()),
        contact_sheet_dimensions(9, 131, 89, 3, 2).unwrap()
    );
    for (j, meta) in out.metadata.iter().enumerate() {
        assert_eq!(meta.matched_ids, [10, 11]);
        assert_eq!(meta.tick, if j < 6 { 1 } else { 2 });
        let frame = &frames[j / 3];
        let expected = cfg.resolve(frame).unwrap();
        assert_eq!(meta.selection_world_aabb, expected.selection_world_aabb);
        assert_eq!(meta.camera, expected.cameras[j % 3]);
        assert_eq!(meta.pixel_hash, out.images[j].metrics().pixel_hash);
        assert_eq!(meta.view_name, cfg.views[j % 3].name);
        // fixture() has 3 instances matching ids 10..=11 (all sharing custom mesh "piece",
        // with texture 5 on the middle instance): main pass splits into 3 material runs while
        // the solid shadow pass coalesces all 3 into 1 draw on view 0 and 0 on secondary views.
        assert_eq!(meta.render_stats.instance_count, 3);
        assert_eq!(meta.render_stats.main_draws, 3);
        assert_eq!(meta.render_stats.opaque_draws, 3);
        assert_eq!(meta.render_stats.translucent_draws, 0);
        assert_eq!(
            meta.render_stats.shadow_draws,
            if j % 3 == 0 { 1 } else { 0 },
            "tile {j}"
        );
        assert_ne!(meta.view_ir_hash, meta.source_ir_hash);
        let mut reference = frame.clone();
        reference.instances.retain(|i| i.id != 23);
        reference.camera = expected.cameras[j % 3].clone();
        assert_eq!(reference.ir_hash().unwrap(), meta.view_ir_hash);
        assert_eq!(
            renderer.render(&reference).unwrap(),
            out.images[j],
            "tile {j}"
        );
        assert_tile(&out.sheet, &out.images[j], j as u32, &cfg);
    }
    assert_ne!(out.images[0], out.images[1]);
    for j in 0..3 {
        assert_eq!(out.images[j], out.images[j + 3]);
        assert_ne!(out.images[j], out.images[j + 6]);
    }
    opposite_transparency(&mut renderer);
    let mut wider = MultiviewCapture::new(MultiviewConfig {
        isolate: false,
        ..cfg.clone()
    })
    .unwrap();
    wider.capture_frame(&mut renderer, f).unwrap();
    let context = wider.finish().unwrap();
    assert_eq!(renderer.cached_texture_count(), 2);
    assert_eq!(context.metadata[2].view_ir_hash, f.ir_hash().unwrap());
    assert_ne!(context.images[0], out.images[6]);
    let mut wrong = MultiviewCapture::new(MultiviewConfig { width: 132, ..cfg }).unwrap();
    assert_eq!(
        wrong.capture_frame(&mut renderer, f).unwrap_err().code,
        "E-RENDER"
    );
}

#[test]
fn narrow_sheet_numbers_similar_view_names_and_enforces_device_dimensions() {
    let mut cfg = config();
    cfg.views.truncate(2);
    cfg.width = 4097;
    cfg.validate().unwrap();
    assert!(MultiviewCapture::new(cfg.clone()).is_err());
    cfg.views[0].name = "detail FRONT".into();
    cfg.views[1].name = "detail SIDE".into();
    cfg.width = 44;
    cfg.cols = 2;
    let mut capture = MultiviewCapture::new(cfg).unwrap();
    capture
        .capture(&fixture(), |_, _, _| {
            Ok(vec![RenderedImage::filled(44, 89, [0; 4])?; 2])
        })
        .unwrap();
    let out = capture.finish().unwrap();
    assert_eq!(out.metadata[1].view_name, "detail SIDE");
    // 44px fits just the first six characters. Compare the two headers.
    assert!((3..19).any(|y| (3..47).any(|x| out.sheet.pixel(x, y) != out.sheet.pixel(x + 48, y))));
}

fn assert_tile(sheet: &RenderedImage, tile: &RenderedImage, j: u32, cfg: &MultiviewConfig) {
    let x = cfg.pad + (j % cfg.cols) * (cfg.width + 2 + cfg.pad) + 1;
    let y = cfg.pad + (j / cfg.cols) * (cfg.height + 18 + cfg.pad) + 17;
    let row_bytes = 4 * cfg.width as usize;
    for row in 0..cfg.height {
        let dst = 4 * ((row + y) * sheet.width() + x) as usize;
        let src = row as usize * row_bytes;
        assert_eq!(
            &sheet.rgba()[dst..dst + row_bytes],
            &tile.rgba()[src..src + row_bytes],
            "tile {j}, row {row}"
        );
    }
}

fn opposite_transparency(renderer: &mut Renderer) {
    let mut frame = fixture();
    frame.instances.retain(|i| i.id != 23);
    frame.instances.truncate(2);
    for (i, (z, emissive)) in [(0.65, [1., 0., 0.]), (-0.65, [0., 0., 1.])]
        .into_iter()
        .enumerate()
    {
        let inst = &mut frame.instances[i];
        inst.position = Vec3::Z * z;
        inst.material = Material {
            albedo: [0., 0., 0., 0.55],
            emissive,
            ..Default::default()
        };
    }
    let mut cfg = config();
    cfg.views = [("north", 4.), ("south", -4.)]
        .map(|(label, z)| ViewSpec {
            name: label.into(),
            camera: ViewCamera::Absolute(Camera {
                eye: Vec3::Z * z,
                target: Vec3::ZERO,
                up: Vec3::Y,
                ..Default::default()
            }),
        })
        .into();
    let mut capture = MultiviewCapture::new(cfg.clone()).unwrap();
    capture.capture_frame(renderer, &frame).unwrap();
    let out = capture.finish().unwrap();
    let center = |i: usize| out.images[i].pixel(cfg.width / 2, cfg.height / 2).unwrap();
    assert!(
        center(0)[0] > center(0)[2] && center(1)[0] < center(1)[2],
        "opposite layers {:?} {:?}",
        center(0),
        center(1)
    );
    for (i, v) in cfg.views.iter().enumerate() {
        let ViewCamera::Absolute(ref c) = v.camera else {
            unreachable!()
        };
        frame.camera = c.clone();
        assert_eq!(out.images[i], renderer.render(&frame).unwrap());
        assert_eq!(out.metadata[i].view_ir_hash, frame.ir_hash().unwrap());
        // North view sorts translucent instances [1, 0] (non-contiguous -> 2 draws);
        // south view sorts [0, 1] (contiguous with shared mesh + texture key -> 1 draw).
        let expected_draws = if i == 0 { 2 } else { 1 };
        assert_eq!(out.metadata[i].render_stats.instance_count, 2);
        assert_eq!(out.metadata[i].render_stats.opaque_draws, 0);
        assert_eq!(
            out.metadata[i].render_stats.translucent_draws,
            expected_draws
        );
        assert_eq!(out.metadata[i].render_stats.main_draws, expected_draws);
        assert_eq!(out.metadata[i].render_stats.shadow_draws, 0);
    }
}
