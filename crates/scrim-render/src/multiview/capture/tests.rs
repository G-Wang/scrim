use super::*;
use crate::multiview::tests::{config, fixture};
use crate::{BackendPref, TextureData};
use scrim_core::{App, Config};

#[test]
fn failed_view_restores_frame_and_discards_incomplete_tick() {
    let mut f = fixture();
    f.textures
        .insert(1, TextureData::from_rgba_srgb(1, 1, vec![255; 4]).unwrap());
    f.instances[1].material.base_color_texture = Some(1);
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
    let mut calls = 0;
    let failure = capture
        .capture(&mut f, |sample| {
            calls += 1;
            assert_eq!(buffers(sample).1, base.1);
            assert_eq!(buffers(sample).2, base.2);
            assert_ne!(sample.camera, original.camera);
            assert_eq!(
                sample.instances.iter().map(|i| i.id).collect::<Vec<_>>(),
                [10, 11, 10]
            );
            if calls == 2 {
                return Err(render_err("injected failure"));
            }
            RenderedImage::filled(131, 89, [0; 4])
        })
        .unwrap_err();
    assert!(failure.message.contains("side"));
    assert_eq!(capture.images.len(), 0);
    assert!(capture.metadata.is_empty());
    assert_eq!(buffers(&f), base);
    assert_eq!(f, original);
    f.tick = 9;
    capture
        .capture(&mut f, |_| RenderedImage::filled(131, 89, [0; 4]))
        .unwrap();
    f.tick = 8;
    assert_eq!(
        capture
            .capture(&mut f, |_| panic!("out of order"))
            .unwrap_err()
            .code,
        "E-RENDER"
    );
    assert_eq!(capture.finish().unwrap().images.len(), 3);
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
    let mut f = Frame::default();
    for i in 0..3 {
        if i != 1 {
            sim.step().unwrap();
        }
        let before = sim.state_hash().unwrap();
        f = extract(&sim);
        let original = f.clone();
        let ptr = f.instances.as_ptr();
        let source = f.ir_hash().unwrap();
        capture.capture_frame(&mut renderer, &mut f).unwrap();
        assert_eq!(sim.state_hash().unwrap(), before);
        assert_eq!(f, original);
        assert_eq!(ptr, f.instances.as_ptr());
        assert_eq!(f.ir_hash().unwrap(), source);
        assert_eq!(capture.metadata[3 * i].source_ir_hash, source);
    }
    assert_eq!(calls, 3);
    assert!(capture.capture_frame(&mut renderer, &mut f).is_err());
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
        assert_eq!(
            meta.selection_world_aabb,
            out.metadata[0].selection_world_aabb
        );
        assert_eq!(meta.pixel_hash, out.images[j % 3].metrics().pixel_hash);
        assert_eq!(meta.view_name, cfg.views[j % 3].name);
        assert_ne!(meta.view_ir_hash, meta.source_ir_hash);
    }
    assert_ne!(out.images[0], out.images[1]);
    let mut reference = f.clone();
    reference.instances.retain(|i| i.id != 23);
    reference.camera = out.metadata[6].camera.clone();
    assert_eq!(reference.ir_hash().unwrap(), out.metadata[6].view_ir_hash);
    assert_eq!(renderer.render(&reference).unwrap(), out.images[6]);
    let mut wider = MultiviewCapture::new(MultiviewConfig {
        isolate: false,
        ..cfg.clone()
    })
    .unwrap();
    wider.capture_frame(&mut renderer, &mut f).unwrap();
    let context = wider.finish().unwrap();
    assert_eq!(context.metadata[2].view_ir_hash, f.ir_hash().unwrap());
    assert_ne!(context.images[0], out.images[6]);
    let mut wrong = MultiviewCapture::new(MultiviewConfig { width: 132, ..cfg }).unwrap();
    assert_eq!(
        wrong.capture_frame(&mut renderer, &mut f).unwrap_err().code,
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
        .capture(&mut fixture(), |_| RenderedImage::filled(44, 89, [0; 4]))
        .unwrap();
    let out = capture.finish().unwrap();
    assert_eq!(out.metadata[1].view_name, "detail SIDE");
    // 44px fits just the first six characters. Compare the two headers.
    assert!((3..19).any(|y| (3..47).any(|x| out.sheet.pixel(x, y) != out.sheet.pixel(x + 48, y))));
}
