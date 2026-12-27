use super::*;
use crate::{
    InstanceSelection, Material, MultiviewCapture, MultiviewConfig, OccludedHighlightConfig,
    SkinInfluenceData, SkinPaletteData, TextureData, ViewCamera, ViewSpec,
};

fn cue(ids: &[u64]) -> OccludedHighlightConfig {
    OccludedHighlightConfig {
        ids: ids.to_vec(),
        color: [0.0, 1.0, 0.0],
        opacity: 1.0,
        depth_threshold: 0.0,
    }
}

fn stack() -> Frame {
    let mut frame = Frame::default();
    frame.camera.eye = Vec3::Z * 5.;
    frame.camera.target = Vec3::ZERO;
    frame.environment.fog_density = 0.0;
    frame.sun.casts_shadow = false;
    frame.instances = vec![
        Instance::new(
            1,
            "front",
            Primitive::cube(0.85, 0.85, 0.25),
            Vec3::Z,
            Material::default(),
        ),
        Instance::new(
            2,
            "behind",
            Primitive::cube(0.5, 0.5, 0.25),
            Vec3::NEG_Z,
            Material::default(),
        ),
    ];
    frame
}

#[test]
fn highlight_keeps_the_nearest_surface_and_only_colors_hidden_pixels() {
    let mut r = Renderer::new(RenderConfig {
        width: 127,
        height: 119,
        shadow_size: 256,
        backend: BackendPref::Auto,
    })
    .unwrap();
    eprintln!("{:?}", r.adapter_summary());
    for hdr in [false, true, false] {
        if hdr && !r.hdr_supported() {
            continue;
        }
        let mut f = stack();
        f.post_fx.hdr_pipeline = hdr;
        let base = r.render(&f).unwrap();
        let cold = r.highlight.is_none();
        let old_depth = r.depth_view.clone();
        let old_selected = r.highlight.as_ref().map(|h| h.selected.clone());
        let passes = r.passes.highlight_passes;
        for ids in [&[77][..], &[88, 77]] {
            f.occluded_highlight = Some(cue(ids));
            assert!(base.rgba() == r.render(&f).unwrap().rgba());
            assert_eq!(cold, r.highlight.is_none());
        }
        let mut silent = cue(&[2]);
        silent.opacity = 0.;
        f.occluded_highlight = Some(silent);
        assert!(base.rgba() == r.render(&f).unwrap().rgba());
        assert_eq!(cold, r.highlight.is_none());

        assert_eq!(passes, r.passes.highlight_passes);
        assert_eq!(old_depth, r.depth_view);
        assert_eq!(
            old_selected.as_ref(),
            r.highlight.as_ref().map(|h| &h.selected)
        );

        for ids in [&[1][..], &[2, 1]] {
            f.occluded_highlight = Some(cue(ids));
            assert!(base.rgba() == r.render(&f).unwrap().rgba());
        }
        f.occluded_highlight = Some(cue(&[2]));
        let lit = r.render(&f).unwrap();
        assert_eq!(passes + 6, r.passes.highlight_passes);
        let delta = lit.diff(&base).unwrap().diff_pixels;
        assert!(delta > 100);
        assert_eq!(Some([0, 255, 0, 255]), lit.pixel(63, 59));
        assert_eq!(base.pixel(0, 0), lit.pixel(0, 0));
        eprintln!("hdr={hdr} delta={delta}");
        check_views(&mut r, &f, &lit);
        // The gap between front faces is 2 metres.
        f.occluded_highlight.as_mut().unwrap().depth_threshold = 2.1;
        assert!(base.rgba() == r.render(&f).unwrap().rgba());
        f.occluded_highlight.as_mut().unwrap().depth_threshold = 1.9;
        assert!(lit.rgba() == r.render(&f).unwrap().rgba());
        f.occluded_highlight = None;
        f.tick += 1;
        assert!(base.rgba() == r.render(&f).unwrap().rgba());
    }
    check_partial_coverage(&mut r);
    check_skin_and_cutouts(&mut r);
}

fn check_views(r: &mut Renderer, f: &Frame, lit: &RenderedImage) {
    // A different host extent forces both depth attachments to resize.
    let (tex, view) = post_fx_tests::make_target(&r.device, r.target_format, 89, 91);
    r.render_to_view(f, &view, 89, 91).unwrap();
    let host = post_fx_tests::readback_texture(&r.device, &r.queue, &tex, 89, 91, r.target_format);
    assert_eq!(Some([0, 255, 0, 255]), host.pixel(44, 45));
    assert!(lit.rgba() == r.render(f).unwrap().rgba());

    let back = Camera {
        eye: -f.camera.eye,
        ..f.camera.clone()
    };
    for (ids, isolated) in [(vec![1, 2], false), (vec![2], true)] {
        let mut capture = MultiviewCapture::new(MultiviewConfig {
            selection: InstanceSelection::Ids(ids),
            isolate: true,
            views: vec![
                ViewSpec {
                    name: "front".into(),
                    camera: ViewCamera::Absolute(f.camera.clone()),
                },
                ViewSpec {
                    name: "back".into(),
                    camera: ViewCamera::Absolute(back.clone()),
                },
            ],
            width: r.config().width,
            height: r.config().height,
            max_ticks: 1,
            cols: 2,
            pad: 0,
        })
        .unwrap();
        capture.capture_frame(r, f).unwrap();
        let actual = capture.finish().unwrap().images;
        let mut plain = f.clone();
        if isolated {
            plain.instances.remove(0);
            plain.occluded_highlight = None;
        }
        assert!(r.render(&plain).unwrap().rgba() == actual[0].rgba());
        plain.camera = back.clone();
        plain.occluded_highlight = None;
        assert!(r.render(&plain).unwrap().rgba() == actual[1].rgba());
    }
}

fn check_skin_and_cutouts(r: &mut Renderer) {
    let mut f = stack();
    let mesh = generate_primitive(&f.instances[1].mesh).unwrap();
    let weights = vec![SkinInfluence::rigid(0); mesh.vertices.len()];
    f.custom_meshes.insert("gear".into(), mesh);
    f.skin_influences
        .insert("gear".into(), SkinInfluenceData::new(weights).unwrap());
    let translate = Mat4::from_translation(Vec3::X * 0.55).to_cols_array();
    f.skin_palettes
        .insert(1, SkinPaletteData::new(vec![translate]).unwrap());
    let mut part = f.instances.pop().unwrap();
    part.mesh = Primitive::Custom("gear".into());
    // Match the same ID twice, once rigid and once transformed by a palette.
    let mut left = part.clone();
    left.position.x = -0.55;
    f.instances.push(left);
    f.instances.push(part.with_skin_palette(1));
    f.occluded_highlight = Some(cue(&[2]));
    let both = r.render(&f).unwrap();
    assert_eq!(both.pixel(51, 59), Some([0, 255, 0, 255]));
    assert_eq!(both.pixel(75, 59), Some([0, 255, 0, 255]));
    assert_ne!(both.pixel(63, 59), Some([0, 255, 0, 255]));
    let masked = Material::default()
        .with_base_color_texture(8, [1.; 2], [0.; 2])
        .with_alpha_cutoff(0.5);
    f.textures.insert(
        8,
        TextureData::from_rgba_srgb(1, 1, [255, 255, 255, 0]).unwrap(),
    );
    f.instances[2].material = masked;
    let cut = r.render(&f).unwrap();
    assert_ne!(cut.pixel(75, 59), Some([0, 255, 0, 255]));
    assert_eq!(cut.pixel(51, 59), Some([0, 255, 0, 255]));
    f.instances[0].material = masked;
    let no_wall = r.render(&f).unwrap();
    f.occluded_highlight = None;
    assert!(no_wall.rgba() == r.render(&f).unwrap().rgba());
}

#[test]
fn highlight_cold_resized_unorm_host_blends_encoded_bytes_and_preserves_alpha() {
    let format = wgpu::TextureFormat::Rgba8Unorm;
    let (device, queue, mut r) = post_fx_tests::host_device(format, 103, 83);
    let (host, view) = post_fx_tests::make_target(&device, format, 97, 91);
    let pixel = || {
        post_fx_tests::readback_texture(&device, &queue, &host, 97, 91, format)
            .pixel(48, 45)
            .unwrap()
    };
    let mut f = stack();
    f.occluded_highlight = Some(OccludedHighlightConfig {
        opacity: 0.5,
        color: [0., 0.5, 1.],
        ..cue(&[2])
    });
    assert!(r.highlight.is_none());
    assert!(
        !r.depth_view
            .texture()
            .usage()
            .contains(wgpu::TextureUsages::TEXTURE_BINDING)
    );
    r.render_to_view(&f, &view, 97, 91).unwrap();
    let mixed = pixel();
    let depth = r.depth_view.texture();
    assert!(depth.usage().contains(wgpu::TextureUsages::TEXTURE_BINDING));
    assert_eq!((depth.width(), depth.height()), (97, 91));

    f.occluded_highlight = None;
    r.render_to_view(&f, &view, 97, 91).unwrap();
    let base = pixel();
    assert_eq!(base[3], mixed[3]);
    // The linear tint encodes to [0, 188, 255] before hardware blending.
    for (channel, tint) in [0., 188., 255.].into_iter().enumerate() {
        let expected = (f32::from(base[channel]) + tint) * 0.5;
        assert!(
            (f32::from(mixed[channel]) - expected).abs() <= 1.5,
            "base={base:?} mixed={mixed:?} channel={channel}"
        );
    }
}

#[test]
fn highlight_srgb_host_blends_in_linear_light_and_skips_blended_geometry() {
    let (device, queue, mut r) =
        post_fx_tests::host_device(wgpu::TextureFormat::Bgra8UnormSrgb, 97, 97);
    let (host, view) = post_fx_tests::make_target(&device, r.target_format, 97, 97);
    let mut f = stack();
    let mut pixel = |frame: &Frame| {
        r.render_to_view(frame, &view, 97, 97).unwrap();
        post_fx_tests::readback_texture(&device, &queue, &host, 97, 97, r.target_format)
            .pixel(48, 48)
            .unwrap()
    };
    let base = pixel(&f);
    f.occluded_highlight = Some(OccludedHighlightConfig {
        opacity: 0.5,
        color: [0.04, 0.5, 0.95],
        ..cue(&[2])
    });
    let mixed = pixel(&f);
    assert_eq!(base[3], mixed[3]);
    for (channel, linear) in [0.04, 0.5, 0.95].into_iter().enumerate() {
        let decode = |byte| crate::srgb_to_linear_channel(f32::from(byte) / 255.);
        let expected = (decode(base[channel]) + linear) * 0.5;
        assert!(
            (decode(mixed[channel]) - expected).abs() < 0.015,
            "base={base:?} mixed={mixed:?} channel={channel}"
        );
    }
    for i in 0..2 {
        f = stack();
        f.instances[i].material.albedo[3] = 0.5;
        let reference = pixel(&f);
        f.occluded_highlight = Some(cue(&[2]));
        assert_eq!(pixel(&f), reference);
    }
}

fn check_partial_coverage(r: &mut Renderer) {
    let mut f = stack();
    f.instances[1].rotation = scrim_core::glam::Quat::from_xyzw(0.0, 0.6, 0.0, 0.8);
    f.instances[0].position.x = -0.85;
    let base = r.render(&f).unwrap();
    f.occluded_highlight = Some(cue(&[2]));
    let mixed = r.render(&f).unwrap();
    assert_eq!(mixed.pixel(57, 59), Some([0, 255, 0, 255]));
    assert_eq!(mixed.pixel(69, 59), base.pixel(69, 59));
    let changed = base.diff(&mixed).unwrap().diff_pixels;
    assert!(changed > 100);
    // Even on a slope, the frontmost surface must not tint itself.
    f.occluded_highlight = Some(cue(&[1, 2]));
    assert!(base.rgba() == r.render(&f).unwrap().rgba());

    // A cutout covers only half the blocker. Compare the changed
    // count with an opaque wall and an empty wall at the same position.
    f.instances[0].position.x = 0.;
    f.occluded_highlight = None;
    let full = r.render(&f).unwrap();
    f.occluded_highlight = Some(cue(&[2]));
    let all = full.diff(&r.render(&f).unwrap()).unwrap().diff_pixels;
    let mut stripe = Vec::new();
    for i in 0..8 {
        stripe.extend_from_slice(&[255, 255, 255, if i < 4 { 0 } else { 255 }]);
    }
    f.textures
        .insert(9, TextureData::from_rgba_srgb(8, 1, stripe).unwrap());
    f.instances[0].material = Material::default()
        .with_base_color_texture(9, [1.; 2], [0.; 2])
        .with_alpha_cutoff(0.5);
    let masked = r.render(&f).unwrap();
    f.occluded_highlight = None;
    let partial = masked.diff(&r.render(&f).unwrap()).unwrap().diff_pixels;
    assert!(
        partial > all / 4 && partial < all * 3 / 4,
        "{partial} of {all} hidden pixels"
    );
    eprintln!(
        "mixed cover {changed}, cutout {partial}/{all}, baseline {} {}",
        base.metrics().pixel_hash,
        full.metrics().pixel_hash
    );
}
