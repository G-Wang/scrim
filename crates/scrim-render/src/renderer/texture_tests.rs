//! Small numeric fixtures verify sampling rather than relying on a screenshot.
use super::*;
use crate::ir::{Instance, Material, TextureColorSpace, TextureData};

fn image(width: u32, height: u32, bytes: &[u8]) -> TextureData {
    TextureData::from_rgba_srgb(width, height, bytes).unwrap()
}
fn plain() -> Material {
    Material::matte(1., 1., 1., 0.93)
}
fn floor(id: u64, key: u64) -> Instance {
    Instance::new(
        id,
        "floor",
        Primitive::plane(2., 2.),
        Vec3::ZERO,
        plain().with_base_color_texture(key, [1.; 2], [0.; 2]),
    )
}

fn renderer(pref: BackendPref) -> Renderer {
    let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
    desc.backends = wgpu::Backends::PRIMARY;
    let instance = wgpu::Instance::new(desc);
    let adapter = request_adapter(&instance, pref).unwrap();
    let mut limits = required_limits(&adapter.limits());
    limits.max_texture_dimension_2d = 1024;
    let (d, q) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_limits: limits,
        ..Default::default()
    }))
    .unwrap();
    let cfg = RenderConfig {
        width: 96,
        height: 96,
        shadow_size: 128,
        backend: pref,
    };
    Renderer::from_device(
        d,
        q,
        adapter.get_info().into(),
        wgpu::TextureFormat::Rgba8Unorm,
        cfg,
    )
    .unwrap()
}

fn frame() -> Frame {
    let mut f = Frame::default();
    f.camera.eye = Vec3::Y * 4.;
    f.camera.target = Vec3::ZERO;
    f.camera.up = Vec3::NEG_Z;
    f.camera.fov_y_deg = 53.13;
    f.sun.direction = Vec3::NEG_Y;
    f.environment.fog_density = 0.;
    f.instances.push(floor(1, 42));
    f.textures.insert(
        42,
        image(
            2,
            2,
            &[
                255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 255, 255, 255, 255,
            ],
        ),
    );
    f
}

fn both(r: &mut Renderer, f: &Frame) -> RenderedImage {
    let result = r.render(f).unwrap();
    let target = r.device.create_texture(&wgpu::TextureDescriptor {
        label: None,
        size: r.color_tex.size(),
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: r.target_format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    r.render_to_view(f, &target.create_view(&Default::default()), 96, 96)
        .unwrap();
    let cmd = r.device.create_command_encoder(&Default::default());
    assert_eq!(result.rgba(), r.readback(cmd, &target).unwrap().rgba());
    result
}

fn close(a: &RenderedImage, b: &RenderedImage, allowed: u8) {
    let worst = a
        .rgba()
        .iter()
        .zip(b.rgba())
        .map(|(x, y)| x.abs_diff(*y))
        .max()
        .unwrap();
    assert!(worst <= allowed, "max channel delta {worst} > {allowed}");
}

fn sampling(r: &mut Renderer) {
    let mut f = frame();
    let first = both(r, &f);
    let group = r.textures.base_group(Some(42)).clone();
    assert_eq!(r.cached_texture_bytes(), 16);
    assert_eq!(r.cached_texture_count(), 1);
    let check = |picture: &RenderedImage, x, y, channel: usize| {
        let p = picture.pixel(x, y).unwrap();
        for i in 0..3 {
            if i != channel {
                assert!(p[channel].saturating_sub(p[i]) > 50, "at ({x},{y}): {p:?}");
            }
        }
    };
    check(&first, 24, 24, 0);
    check(&first, 72, 24, 1);
    check(&first, 24, 72, 2);
    let white = first.pixel(72, 72).unwrap();
    assert!(white[..3].iter().all(|x| *x > 120));
    f.instances[0].material.uv_scale = [-1., 1.];
    f.instances[0].material.uv_offset = [1., 0.5];
    let flip = both(r, &f);
    check(&flip, 72, 24, 2);
    check(&flip, 24, 72, 1);
    assert_eq!(r.textures.base_group(Some(42)), &group);

    // Both the center and the repeating seam lie halfway between black and
    // white. Linear-light filtering should match a constant 0.5 albedo.
    let mut seam = frame();
    seam.instances[0].material = Material::matte(0.5, 0.5, 0.5, 0.93);
    let half = both(r, &seam);
    seam.textures
        .insert(42, image(2, 1, &[0, 0, 0, 255, 255, 255, 255, 255]));
    for u in [0.5, 1.] {
        seam.instances[0].material = plain().with_base_color_texture(42, [0.; 2], [u, 0.5]);
        close(&half, &both(r, &seam), 2);
    }

    // Sample a constant grey corner of a shared image. Both draws must keep their tint.
    f.textures
        .insert(42, image(2, 2, &[188, 188, 188, 255].repeat(4)));
    let mut tile = floor(2, 42);
    tile.scale.x = 0.5;
    tile.position.x = -1.;
    tile.material.albedo = [0.15, 0.87, 0.29, 1.];
    tile.material.checker_scale = 2.;
    let mut right = tile.clone();
    right.id = 3;
    right.position.x = 1.;
    right.material.albedo = [0.82, 0.13, 0.34, 1.];
    f.instances = vec![tile, right];
    let tinted = both(r, &f);
    assert_ne!(r.textures.base_group(Some(42)), &group);
    let updated = r.textures.base_group(Some(42)).clone();
    assert_eq!(r.cached_texture_count(), 1);
    check(&tinted, 24, 24, 1);
    check(&tinted, 72, 24, 0);
    let mut control = f.clone();
    control.textures.clear();
    for i in &mut control.instances {
        i.material.base_color_texture = None;
        for x in &mut i.material.albedo[..3] {
            *x *= 0.5028865;
        }
    }
    close(&tinted, &both(r, &control), 3);
    // Same byte stream, different sampling layout.
    f.textures
        .insert(42, image(4, 1, &[188, 188, 188, 255].repeat(4)));
    close(&tinted, &both(r, &f), 0);
    assert_ne!(r.textures.base_group(Some(42)), &updated);
    f.textures.insert(42, image(1, 1, &[255; 4]));
    let neutral = both(r, &f);
    assert_eq!(r.cached_texture_bytes(), 4);
    for i in &mut f.instances {
        i.material.base_color_texture = None;
    }
    close(&neutral, &both(r, &f), 0);

    // A fully transparent image in front of an opaque plane leaves no silhouette.
    let mut glass = floor(4, 9);
    glass.position = Vec3::Y * 0.8;
    f.instances.push(glass);
    f.textures.insert(9, image(1, 1, &[255, 255, 255, 0]));
    let bounds = shadow_caster_aabb(&PreparedFrame::prepare(&f).unwrap(), &f.instances).unwrap();
    assert_eq!(bounds.max.y, 0.);
    close(&neutral, &both(r, &f), 0);
    f.textures.insert(9, image(1, 1, &[255, 255, 255, 128]));
    f.instances[2].material.albedo[3] = 0.8;
    let alpha = both(r, &f);
    assert_ne!(neutral.rgba(), alpha.rgba());
    f.instances[2].material.base_color_texture = None;
    f.instances[2].material.albedo[3] *= 128. / 255.;
    close(&alpha, &both(r, &f), 1);

    // Two distinct opaque bindings, swapped in the next frame. Neither
    // draw order nor a stale binding may leak between instances.
    let mut pair = frame();
    pair.textures.insert(42, image(1, 1, &[255, 0, 0, 255]));
    pair.textures.insert(43, image(1, 1, &[0, 255, 0, 255]));
    pair.instances = vec![floor(6, 42), floor(7, 43)];
    pair.instances[0].position.x = -1.;
    pair.instances[1].position.x = 1.;
    pair.instances[0].scale.x = 0.5;
    pair.instances[1].scale.x = 0.5;
    let red_green = both(r, &pair);
    check(&red_green, 24, 48, 0);
    check(&red_green, 72, 48, 1);
    pair.instances[0].material.base_color_texture = Some(43);
    pair.instances[1].material.base_color_texture = Some(42);
    let green_red = both(r, &pair);
    check(&green_red, 24, 48, 1);
    check(&green_red, 72, 48, 0);
}

fn cache(r: &mut Renderer) {
    let mut f = frame();
    let cold = r.textures.base_group(Some(42)).clone();
    let original = r.cached_texture_bytes();
    // An error on a different key must not replace the existing binding.
    let reject = |r: &mut Renderer, f: &Frame| {
        assert_eq!(r.render(f).unwrap_err().code, "E-RENDER");
        assert_eq!(r.textures.base_group(Some(42)), &cold);
        assert_eq!(r.cached_texture_bytes(), original);
    };
    f.instances.push(floor(2, 999));
    reject(r, &f);
    f.instances.pop();
    f.instances[0].material.uv_offset[0] = f32::INFINITY;
    reject(r, &f);
    f.instances[0].material.uv_offset[0] = 0.;
    f.textures.insert(1, image(1025, 1, &[0; 4100]));
    reject(r, &f);
    f.textures.insert(1, image(1, 1025, &[0; 4100]));
    reject(r, &f);
    let chunk = TextureData::from_rgba_srgb(1024, 1024, vec![255; 1024 * 1024 * 4]).unwrap();
    let total = MAX_TEXTURE_CACHE_BYTES / chunk.byte_size();
    for k in 0..total as u64 {
        f.textures.insert(k, chunk.clone());
        f.instances.push(floor(k + 2, k));
    }
    reject(r, &f);
    // Fill the cache at a single sequence number so the first eviction has a tie.
    let one = image(1, 1, &[147, 33, 55, 255]);
    f.instances.clear();
    f.textures.clear();
    for k in 0..MAX_CACHED_TEXTURES as u64 {
        f.textures.insert(k, one.clone());
        f.instances.push(floor(k, k));
    }
    r.render(&f).unwrap();
    let first = r.textures.base_group(Some(0)).clone();
    let second = r.textures.base_group(Some(1)).clone();
    let third = r.textures.base_group(Some(2)).clone();
    f.instances = vec![floor(1, 1)];
    r.render(&f).unwrap(); // 1 is recent, 0 will be pinned.
    f.textures.insert(u64::MAX, one.clone());
    f.instances = vec![floor(2, u64::MAX), floor(3, 0)];
    r.render(&f).unwrap();
    assert_eq!(r.cached_texture_count(), MAX_CACHED_TEXTURES);
    assert_eq!(r.cached_texture_bytes(), 4 * MAX_CACHED_TEXTURES);
    assert_eq!(&first, r.textures.base_group(Some(0)));
    assert_eq!(&second, r.textures.base_group(Some(1)));
    f.instances = vec![floor(4, 2)];
    r.render(&f).unwrap();
    assert_ne!(&third, r.textures.base_group(Some(2)));

    // A same-key replacement grows while an earlier cache hit is pinned.
    // A tiny byte budget exercises eviction below the key-count limit.
    let mut small = texture::TextureCache::new(&r.device, &r.queue);
    let mut f = Frame::default();
    for key in 1..=3 {
        f.instances.push(floor(key, key));
        f.textures.insert(key, one.clone());
    }
    small.prepare(&r.device, &r.queue, &f, &f.instances, 12);
    let keep = small.base_group(Some(1)).clone();
    let replace = small.base_group(Some(2)).clone();
    let victim = small.base_group(Some(3)).clone();
    f.instances.pop();
    f.textures.insert(2, image(2, 1, &[255; 8]));
    small.prepare(&r.device, &r.queue, &f, &f.instances, 12);
    assert_eq!(small.base_group(Some(1)), &keep);
    assert_ne!(small.base_group(Some(2)), &replace);
    f.instances = vec![floor(3, 3)];
    small.prepare(&r.device, &r.queue, &f, &f.instances, 12);
    assert_ne!(small.base_group(Some(3)), &victim);

    // Mipped replacement grows resident bytes (`4x4` unmipped 64 B -> mipped 84 B) and evicts cold entry.
    let mut mip_cache = texture::TextureCache::new(&r.device, &r.queue);
    let mut mf = Frame::default();
    let tex4 = image(4, 4, &[200; 4 * 4 * 4]);
    let tex2 = image(2, 2, &[100; 2 * 2 * 4]);
    mf.textures.insert(10, tex4.clone());
    mf.textures.insert(11, tex2.clone());
    mf.textures.insert(12, tex2.clone());
    mf.instances = vec![floor(10, 10), floor(11, 11), floor(12, 12)];
    mip_cache.prepare(&r.device, &r.queue, &mf, &mf.instances, 96);
    assert!(mip_cache.has_image(10));
    assert!(mip_cache.has_image(11));
    assert!(mip_cache.has_image(12));
    let id10_before = mip_cache.image_upload_id(10).unwrap();
    let group10_before = mip_cache.base_group(Some(10)).clone();
    // Next frame uses only key 10 with mips enabled (84 B): cannot keep both cold 16 B keys (116 > 96),
    // so deterministic LRU tie-break evicts key 11 (`84 + 16 = 100 > 96`) AND key 12 (`84 <= 96`).
    mf.textures.insert(10, tex4.with_mips(true));
    mf.instances = vec![floor(10, 10)];
    mip_cache.prepare(&r.device, &r.queue, &mf, &mf.instances, 96);
    assert_eq!(mip_cache.image_generate_mips(10), Some(true));
    assert_eq!(mip_cache.cached_bytes(), 84);
    assert_ne!(mip_cache.image_upload_id(10).unwrap(), id10_before);
    assert_ne!(mip_cache.base_group(Some(10)), &group10_before);
    assert!(!mip_cache.has_image(11));
    assert!(!mip_cache.has_image(12));
}

fn renderer_sized(pref: BackendPref, width: u32, height: u32) -> Renderer {
    let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
    desc.backends = wgpu::Backends::PRIMARY;
    let instance = wgpu::Instance::new(desc);
    let adapter = request_adapter(&instance, pref).unwrap();
    let mut limits = required_limits(&adapter.limits());
    limits.max_texture_dimension_2d = 1024;
    let (d, q) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_limits: limits,
        ..Default::default()
    }))
    .unwrap();
    let cfg = RenderConfig {
        width,
        height,
        shadow_size: 128,
        backend: pref,
    };
    Renderer::from_device(
        d,
        q,
        adapter.get_info().into(),
        wgpu::TextureFormat::Rgba8Unorm,
        cfg,
    )
    .unwrap()
}

fn mips_filtering_and_cache(r: &mut Renderer, pref: BackendPref) {
    // 1. Exact Issue #256 repro at 256x256: a 512x1 alternating white/black sRGB texture
    //    mapped across a full-viewport plane (~2 texels per pixel). Shifting uv_offset.x by
    //    {-0.5/512, 0.0, +0.5/512} flashes wildly without mips, and converges to constant
    //    sRGB 188 (linear 0.5) with .with_mips(true).
    let mut r256 = renderer_sized(pref, 256, 256);
    let mut stripe_rgba = Vec::with_capacity(512 * 4);
    for x in 0..512u32 {
        let v = if x % 2 == 0 { 255u8 } else { 0u8 };
        stripe_rgba.extend_from_slice(&[v, v, v, 255]);
    }
    let stripe_unmipped = TextureData::from_rgba_srgb(512, 1, stripe_rgba.clone()).unwrap();
    let stripe_mipped = stripe_unmipped.clone().with_mips(true);
    let gray_control_tex = TextureData::from_rgba_srgb(1, 1, [188, 188, 188, 255]).unwrap();

    let make_repro_frame = |tex: TextureData, u_offset: f32| {
        let mut f = Frame::default();
        // Primitive::plane(2.0, 2.0) spans [-2, +2] (4 m); at eye.y = 4.0 with fov_y = 53.13 deg
        // (tan(fov/2) = 0.5), the 256 px viewport spans exact [-2, +2] -> 512 texels / 256 px = 2.0 texels/px (LOD = 1.0).
        f.camera.eye = Vec3::Y * 4.0;
        f.camera.target = Vec3::ZERO;
        f.camera.up = Vec3::NEG_Z;
        f.camera.fov_y_deg = 53.13;
        f.sun.direction = Vec3::NEG_Y;
        f.environment.fog_density = 0.0;
        f.textures.insert(77, tex);
        f.instances.push(Instance::new(
            1,
            "strip_plane",
            Primitive::plane(2.0, 2.0),
            Vec3::ZERO,
            plain().with_base_color_texture(77, [1.0, 1.0], [u_offset, 0.0]),
        ));
        f
    };

    let offsets = [-0.5 / 512.0, 0.0, 0.5 / 512.0];
    let gray_img = r256
        .render(&make_repro_frame(gray_control_tex.clone(), 0.0))
        .unwrap();

    // Negative check: without mips, phase shifts produce strong subpixel aliasing/flashes.
    let unmipped_imgs: Vec<RenderedImage> = offsets
        .iter()
        .map(|&off| {
            r256.render(&make_repro_frame(stripe_unmipped.clone(), off))
                .unwrap()
        })
        .collect();
    assert_eq!(r256.cached_texture_bytes(), 2_048);
    assert_eq!(r256.textures.image_generate_mips(77), Some(false));
    let upload_unmipped = r256.textures.image_upload_id(77).unwrap();
    let group_unmipped = r256.textures.base_group(Some(77)).clone();

    // Measure center interior patch (64..192)^2 to avoid plane silhouette edges.
    let interior_max_delta = |a: &RenderedImage, b: &RenderedImage| -> u8 {
        let mut worst = 0u8;
        for y in 64..192 {
            for x in 64..192 {
                let pa = a.pixel(x, y).unwrap();
                let pb = b.pixel(x, y).unwrap();
                for c in 0..3 {
                    worst = worst.max(pa[c].abs_diff(pb[c]));
                }
            }
        }
        worst
    };
    let unmipped_flash = interior_max_delta(&unmipped_imgs[0], &unmipped_imgs[1])
        .max(interior_max_delta(&unmipped_imgs[1], &unmipped_imgs[2]))
        .max(interior_max_delta(&unmipped_imgs[0], &gray_img));
    assert!(
        unmipped_flash > 30,
        "negative unmipped repro must exhibit strong subpixel aliasing/flash (got delta={unmipped_flash})"
    );

    // Positive check: toggling generate_mips=true on key 77 invalidates cache & bind group,
    // updates cached_texture_bytes() to exact 4,092 B, and matches gray control within <= 2.
    let mipped_imgs: Vec<RenderedImage> = offsets
        .iter()
        .map(|&off| {
            r256.render(&make_repro_frame(stripe_mipped.clone(), off))
                .unwrap()
        })
        .collect();
    assert_eq!(r256.cached_texture_bytes(), 4_092);
    assert_eq!(r256.textures.image_generate_mips(77), Some(true));
    let upload_mipped = r256.textures.image_upload_id(77).unwrap();
    let group_mipped = r256.textures.base_group(Some(77)).clone();
    assert_ne!(upload_mipped, upload_unmipped);
    assert_ne!(group_mipped, group_unmipped);
    for (idx, img) in mipped_imgs.iter().enumerate() {
        let err = interior_max_delta(img, &gray_img);
        assert!(
            err <= 2,
            "mipped phase {idx} diverged from linear-0.5 sRGB-188 control by {err} (> 2)"
        );
    }
    assert!(
        interior_max_delta(&mipped_imgs[0], &mipped_imgs[1]) <= 1
            && interior_max_delta(&mipped_imgs[1], &mipped_imgs[2]) <= 1,
        "mipped phases must not flash across sub-texel uv_offset shifts"
    );

    // Re-rendering with same mipped texture is a pure cache hit; toggling back invalidates again.
    r256.render(&make_repro_frame(stripe_mipped, 0.0)).unwrap();
    assert_eq!(r256.textures.image_upload_id(77), Some(upload_mipped));
    assert_eq!(r256.textures.base_group(Some(77)), &group_mipped);
    r256.render(&make_repro_frame(stripe_unmipped, 0.0))
        .unwrap();
    assert_eq!(r256.cached_texture_bytes(), 2_048);
    assert_eq!(r256.textures.image_generate_mips(77), Some(false));
    assert_ne!(r256.textures.image_upload_id(77), Some(upload_mipped));

    // 2a. Emissive sRGB: negative unmipped flash vs positive mipped convergence to sRGB-188 control.
    let emissive_unmipped = TextureData::from_rgba_srgb(512, 1, stripe_rgba.clone()).unwrap();
    let emissive_mipped = emissive_unmipped.clone().with_mips(true);
    let make_em_frame = |tex: TextureData, u_offset: f32| {
        let mut f = Frame::default();
        f.camera.eye = Vec3::Y * 4.0;
        f.camera.target = Vec3::ZERO;
        f.camera.up = Vec3::NEG_Z;
        f.camera.fov_y_deg = 53.13;
        f.sun.direction = Vec3::NEG_Y;
        f.sun.intensity = 0.0;
        f.environment.ambient_intensity = 0.0;
        f.environment.fog_density = 0.0;
        f.textures.insert(80, tex);
        f.instances.push(Instance::new(
            1,
            "emissive_strip",
            Primitive::plane(2.0, 2.0),
            Vec3::ZERO,
            Material::matte(0.0, 0.0, 0.0, 1.0)
                .with_emissive_texture(80, [1.0, 1.0, 1.0])
                .with_uv_transform([1.0, 1.0], [u_offset, 0.0]),
        ));
        f
    };
    let em_ctrl = r256
        .render(&make_em_frame(gray_control_tex.clone(), 0.0))
        .unwrap();
    let em_off_imgs: Vec<RenderedImage> = offsets
        .iter()
        .map(|&off| {
            r256.render(&make_em_frame(emissive_unmipped.clone(), off))
                .unwrap()
        })
        .collect();
    let em_unmipped_flash = interior_max_delta(&em_off_imgs[0], &em_off_imgs[1])
        .max(interior_max_delta(&em_off_imgs[1], &em_off_imgs[2]));
    assert!(
        em_unmipped_flash > 30,
        "unmipped emissive stripe must flash across sub-texel shifts (got {em_unmipped_flash})"
    );
    let em_on_imgs: Vec<RenderedImage> = offsets
        .iter()
        .map(|&off| {
            r256.render(&make_em_frame(emissive_mipped.clone(), off))
                .unwrap()
        })
        .collect();
    assert_eq!(r256.textures.image_generate_mips(80), Some(true));
    for (idx, img) in em_on_imgs.iter().enumerate() {
        let err = interior_max_delta(img, &em_ctrl);
        assert!(
            err <= 2,
            "mipped emissive phase {idx} diverged from linear-0.5 control by {err}"
        );
    }
    assert!(
        interior_max_delta(&em_on_imgs[0], &em_on_imgs[1]) <= 1
            && interior_max_delta(&em_on_imgs[1], &em_on_imgs[2]) <= 1,
        "mipped emissive phases must not flash across sub-texel uv shifts"
    );

    // 2b. Lit Linear metallic_roughness_texture: direct overhead sun on pure metal so GGX
    //     specular peak responds strongly to G (roughness) alternating 48 vs 255 (mean -> 152).
    let mut mr_rgba = Vec::with_capacity(512 * 4);
    for x in 0..512u32 {
        let g = if x % 2 == 0 { 48u8 } else { 255u8 };
        mr_rgba.extend_from_slice(&[255, g, 255, 255]);
    }
    let mr_unmipped = TextureData::from_rgba_linear(512, 1, mr_rgba).unwrap();
    let mr_mipped = mr_unmipped.clone().with_mips(true);
    let mr_ctrl_tex = TextureData::from_rgba_linear(1, 1, [255, 152, 255, 255]).unwrap();
    let make_mr_frame = |tex: TextureData, u_offset: f32| {
        let mut f = Frame::default();
        f.camera.eye = Vec3::Y * 4.0;
        f.camera.target = Vec3::ZERO;
        f.camera.up = Vec3::NEG_Z;
        f.camera.fov_y_deg = 53.13;
        f.sun.direction = Vec3::NEG_Y;
        f.sun.intensity = 0.5;
        f.environment.ambient_intensity = 0.0;
        f.environment.fog_density = 0.0;
        f.textures.insert(81, tex);
        f.instances.push(Instance::new(
            1,
            "mr_strip",
            Primitive::plane(2.0, 2.0),
            Vec3::ZERO,
            Material::metal(0.9, 0.9, 0.9, 1.0)
                .with_metallic_roughness_texture(81)
                .with_uv_transform([1.0, 1.0], [u_offset, 0.0]),
        ));
        f
    };
    let mr_ctrl = r256.render(&make_mr_frame(mr_ctrl_tex, 0.0)).unwrap();
    let mr_off_imgs: Vec<RenderedImage> = offsets
        .iter()
        .map(|&off| {
            r256.render(&make_mr_frame(mr_unmipped.clone(), off))
                .unwrap()
        })
        .collect();
    let mr_unmipped_flash = interior_max_delta(&mr_off_imgs[0], &mr_off_imgs[1])
        .max(interior_max_delta(&mr_off_imgs[1], &mr_off_imgs[2]));
    assert!(
        mr_unmipped_flash > 30,
        "unmipped lit metallic_roughness stripe must flash (got {mr_unmipped_flash})"
    );
    let mr_on_imgs: Vec<RenderedImage> = offsets
        .iter()
        .map(|&off| r256.render(&make_mr_frame(mr_mipped.clone(), off)).unwrap())
        .collect();
    assert_eq!(r256.textures.image_generate_mips(81), Some(true));
    for (idx, img) in mr_on_imgs.iter().enumerate() {
        let err = interior_max_delta(img, &mr_ctrl);
        assert!(
            err <= 2,
            "mipped MR phase {idx} diverged from constant G=152 control by {err}"
        );
    }
    assert!(
        interior_max_delta(&mr_on_imgs[0], &mr_on_imgs[1]) <= 1
            && interior_max_delta(&mr_on_imgs[1], &mr_on_imgs[2]) <= 1,
        "mipped lit metallic_roughness phases must not flash"
    );

    // 2c. Lit Linear normal_texture: grazing side light on alternating -X/+X tilted normals
    //     ([0, 128, 180, 255] vs [255, 128, 180, 255] -> linear mean [128, 128, 180, 255]).
    let mut nrm_rgba = Vec::with_capacity(512 * 4);
    for x in 0..512u32 {
        let rx = if x % 2 == 0 { 0u8 } else { 255u8 };
        nrm_rgba.extend_from_slice(&[rx, 128, 180, 255]);
    }
    let nrm_unmipped = TextureData::from_rgba_linear(512, 1, nrm_rgba).unwrap();
    let nrm_mipped = nrm_unmipped.clone().with_mips(true);
    let nrm_ctrl_tex = TextureData::from_rgba_linear(1, 1, [128, 128, 180, 255]).unwrap();
    let make_nrm_frame = |tex: TextureData, u_offset: f32| {
        let mut f = Frame::default();
        f.camera.eye = Vec3::Y * 4.0;
        f.camera.target = Vec3::ZERO;
        f.camera.up = Vec3::NEG_Z;
        f.camera.fov_y_deg = 53.13;
        f.sun.direction = Vec3::new(0.85, -0.52, 0.0).normalize();
        f.sun.intensity = 2.5;
        f.environment.ambient_intensity = 0.0;
        f.environment.fog_density = 0.0;
        f.textures.insert(83, tex);
        f.instances.push(Instance::new(
            1,
            "normal_strip",
            Primitive::plane(2.0, 2.0),
            Vec3::ZERO,
            Material::matte(0.8, 0.8, 0.8, 0.95)
                .with_normal_texture(83, 1.0)
                .with_uv_transform([1.0, 1.0], [u_offset, 0.0]),
        ));
        f
    };
    let nrm_ctrl = r256.render(&make_nrm_frame(nrm_ctrl_tex, 0.0)).unwrap();
    let nrm_off_imgs: Vec<RenderedImage> = offsets
        .iter()
        .map(|&off| {
            r256.render(&make_nrm_frame(nrm_unmipped.clone(), off))
                .unwrap()
        })
        .collect();
    let nrm_unmipped_flash = interior_max_delta(&nrm_off_imgs[0], &nrm_off_imgs[1])
        .max(interior_max_delta(&nrm_off_imgs[1], &nrm_off_imgs[2]));
    assert!(
        nrm_unmipped_flash > 25,
        "unmipped lit normal stripe must flash under grazing sun (got {nrm_unmipped_flash})"
    );
    let nrm_on_imgs: Vec<RenderedImage> = offsets
        .iter()
        .map(|&off| {
            r256.render(&make_nrm_frame(nrm_mipped.clone(), off))
                .unwrap()
        })
        .collect();
    assert_eq!(r256.textures.image_generate_mips(83), Some(true));
    for (idx, img) in nrm_on_imgs.iter().enumerate() {
        let err = interior_max_delta(img, &nrm_ctrl);
        assert!(
            err <= 2,
            "mipped normal phase {idx} diverged from flat [128,128,180] control by {err}"
        );
    }
    assert!(
        interior_max_delta(&nrm_on_imgs[0], &nrm_on_imgs[1]) <= 1
            && interior_max_delta(&nrm_on_imgs[1], &nrm_on_imgs[2]) <= 1,
        "mipped lit normal phases must not flash"
    );

    // 3. Close-up magnification parity on r (96x96): 2x2 texture magnified (~48 px/texel)
    //    must sample mip 0 identically whether generate_mips is false or true (max_delta == 0).
    let mut mag = frame();
    let mag_off = both(r, &mag);
    let mipped_2x2 = mag.textures[&42].clone().with_mips(true);
    mag.textures.insert(42, mipped_2x2);
    let mag_on = both(r, &mag);
    close(&mag_off, &mag_on, 0);

    // 4. 2D-varying NPOT 3x5 mipped sRGB texture rendered under minification (`uv_scale = [32.0, 38.4]`
    //    on 96x96 -> 1.0 tex/px in X and 2.0 tex/px in Y -> isotropic LOD = 1.0, sampling mip 1 directly):
    //    white texels {(0,0), (1,0), (0,2), (0,4), (1,4)} give non-constant row averages [2/3, 0, 1/3, 0, 2/3]
    //    (exercising both 3-tap horizontal and 5-tap vertical polyphase weights and rejecting naive [1,2,1]/4
    //    tent weights which yield 1/4 -> sRGB 137) while converging to exact 1/3 linear -> sRGB 156 at mip 1 & 2.
    let mut npot_rgba = vec![0u8; 3 * 5 * 4];
    for i in 0..15usize {
        npot_rgba[i * 4 + 3] = 255;
    }
    for &(x, y) in &[(0usize, 0usize), (1, 0), (0, 2), (0, 4), (1, 4)] {
        let off = (y * 3 + x) * 4;
        npot_rgba[off] = 255;
        npot_rgba[off + 1] = 255;
        npot_rgba[off + 2] = 255;
    }
    let tables_check = texture::SrgbMipTables::new();
    let mut npot_levels = Vec::new();
    texture::generate_mip_levels(
        3,
        5,
        TextureColorSpace::Srgb,
        &npot_rgba,
        3,
        &tables_check,
        |lvl, mw, mh, data| npot_levels.push((lvl, mw, mh, data.to_vec())),
    );
    assert_eq!(
        npot_levels[0],
        (1, 1, 2, vec![156, 156, 156, 255, 156, 156, 156, 255])
    );
    assert_eq!(npot_levels[1], (2, 1, 1, vec![156, 156, 156, 255]));
    let npot_mipped = TextureData::from_rgba_srgb(3, 5, npot_rgba)
        .unwrap()
        .with_mips(true);
    let gray_156_ctrl_tex = TextureData::from_rgba_srgb(1, 1, [156, 156, 156, 255]).unwrap();
    let mut npot_f = frame();
    npot_f.textures.insert(42, gray_156_ctrl_tex);
    npot_f.instances[0].material = plain().with_base_color_texture(42, [32.0, 38.4], [0.0, 0.0]);
    let gray_156_ctrl = both(r, &npot_f);
    npot_f.textures.insert(42, npot_mipped);
    let npot_img0 = both(r, &npot_f);
    npot_f.instances[0].material.uv_offset = [0.5 / 3.0, 0.5 / 5.0];
    let npot_img1 = both(r, &npot_f);
    close(&npot_img0, &gray_156_ctrl, 2);
    close(&npot_img1, &gray_156_ctrl, 2);
    close(&npot_img0, &npot_img1, 1);

    // 5. Explicit-LOD 0.0 slots (`sun.light_filter` & `surface_field`): toggling `generate_mips`
    //    must invalidate `@group(1)` (`bound_sun_filter_upload_id` & `bound_surface_field_upload_id`),
    //    while sampling remains strictly mip-0-only (zero delta vs unmipped even at 2 texels/px).
    let mut field_rgba = Vec::with_capacity(512 * 4);
    for x in 0..512u32 {
        if x % 2 == 0 {
            field_rgba.extend_from_slice(&[255, 0, 0, 255]);
        } else {
            field_rgba.extend_from_slice(&[0, 0, 255, 255]);
        }
    }
    let filter_off = TextureData::from_rgba_srgb(512, 1, stripe_rgba).unwrap();
    let filter_on = filter_off.clone().with_mips(true);
    let field_off = TextureData::from_rgba_linear(512, 1, field_rgba).unwrap();
    let field_on = field_off.clone().with_mips(true);
    // Use metallic = 1.0 so specular F0 = albedo (no achromatic dielectric F0 = 0.04 in G/B).
    let field_shader = crate::SurfaceShaderData::new(
        "fn eval_surface(in: SurfaceInput) -> SurfaceOutput {\n\
         var out = surface_output_from_input(in);\n\
         out.albedo = in.field.rgb;\n\
         out.metallic = 1.0;\n\
         return out;\n\
         }",
    )
    .unwrap();
    let make_lod0_frame = |flt: TextureData, fld: TextureData, half_texel_sign: f32| {
        let mut f = Frame::default();
        f.camera.eye = Vec3::Y * 4.0;
        f.camera.target = Vec3::ZERO;
        f.camera.up = Vec3::NEG_Z;
        f.camera.fov_y_deg = 53.13;
        f.sun.direction = Vec3::NEG_Y;
        f.sun.intensity = 2.0;
        // Shift by +/- 0.5 texel so 256 px centers land squarely on even (white*red) vs odd (black*blue) mip-0 texel centers.
        let shift = half_texel_sign * (0.5 * 4.0 / 512.0);
        f.sun.light_filter = Some(crate::DirectionalLightFilter::new(
            90,
            Vec3::new(shift, 0.0, 0.0),
            Vec3::X * 4.0,
            Vec3::Z * 4.0,
        ));
        f.surface_field = Some(crate::SurfaceFieldConfig::world_xz(
            91,
            [-2.0 + shift, -2.0],
            [2.0 + shift, 2.0],
        ));
        f.environment.ambient_intensity = 0.0;
        f.environment.fog_density = 0.0;
        f.textures.insert(90, flt);
        f.textures.insert(91, fld);
        f.surface_shaders.insert(900, field_shader.clone());
        f.instances.push(Instance::new(
            1,
            "lod0_plane",
            Primitive::plane(2.0, 2.0),
            Vec3::ZERO,
            Material::matte(1.0, 1.0, 1.0, 0.95).with_surface_shader(900, [[0.0; 4]; 4]),
        ));
        f
    };
    let lod0_img_off = r256
        .render(&make_lod0_frame(filter_off, field_off, 1.0))
        .unwrap();
    let sun_id_off = r256
        .bound_sun_filter_upload_id
        .expect("sun light filter bound");
    let field_id_off = r256
        .bound_surface_field_upload_id
        .expect("surface field bound");
    let lod0_img_on = r256
        .render(&make_lod0_frame(filter_on.clone(), field_on.clone(), 1.0))
        .unwrap();
    assert_ne!(r256.bound_sun_filter_upload_id, Some(sun_id_off));
    assert_ne!(r256.bound_surface_field_upload_id, Some(field_id_off));
    assert_eq!(r256.textures.image_generate_mips(90), Some(true));
    assert_eq!(r256.textures.image_generate_mips(91), Some(true));
    close(&lod0_img_off, &lod0_img_on, 0);
    // Non-vacuity: at +0.5 texel center (128,128) hits white filter * red field (pure bright red),
    // whereas at -0.5 texel center hits black filter * blue field (pure black), independently
    // proving both sun.light_filter and surface_field stay strictly on mip 0.
    let lod0_other_phase = r256
        .render(&make_lod0_frame(filter_on, field_on, -1.0))
        .unwrap();
    let p_lod0_even = lod0_img_on.pixel(128, 128).unwrap();
    let p_lod0_odd = lod0_other_phase.pixel(128, 128).unwrap();
    assert!(
        p_lod0_even[0] > 100 && p_lod0_even[1] < 5 && p_lod0_even[2] < 5,
        "explicit-LOD 0.0 +0.5-texel phase must hit pure red mip-0 texel (got {p_lod0_even:?})"
    );
    assert!(
        p_lod0_odd[0] < 5 && p_lod0_odd[1] < 5 && p_lod0_odd[2] < 5,
        "explicit-LOD 0.0 -0.5-texel phase must hit black mip-0 light filter (got {p_lod0_odd:?})"
    );

    // 6. alpha_cutoff cutout shadow (`shadow_mask.wgsl:160`) + occluded_highlight (`shader.wgsl:802`)
    //    with `with_mips(true)`: verifies mip-allocated binding, perforated shadow casting, and
    //    mip-0 mask parity (opaque half highlighted vs transparent discarded half untouched;
    //    minified alpha-coverage preservation is intentionally out of scope).
    let mut cutout_rgba = Vec::with_capacity(4 * 4 * 4);
    for _y in 0..4u32 {
        for x in 0..4u32 {
            let a = if x < 2 { 255u8 } else { 0u8 };
            cutout_rgba.extend_from_slice(&[40, 220, 40, a]);
        }
    }
    let cutout_tex = TextureData::from_rgba_srgb(4, 4, cutout_rgba)
        .unwrap()
        .with_mips(true);
    let mut cut_f = Frame::default();
    cut_f.camera.eye = Vec3::Y * 4.0;
    cut_f.camera.target = Vec3::ZERO;
    cut_f.camera.up = Vec3::NEG_Z;
    cut_f.camera.fov_y_deg = 53.13;
    // Cast cutout_card's shadow +0.8 m along +Z (onto ground z in [-0.2, +1.8], outside blocker z in [-1, +1]).
    cut_f.sun.direction = Vec3::new(0.0, -0.6, 0.8).normalize();
    cut_f.sun.casts_shadow = true;
    cut_f.environment.fog_density = 0.0;
    cut_f.textures.insert(95, cutout_tex);
    cut_f.instances.push(Instance::new(
        1,
        "ground",
        Primitive::plane(2.0, 2.0),
        Vec3::ZERO,
        Material::matte(0.85, 0.85, 0.85, 0.9),
    ));
    cut_f.instances.push(Instance::new(
        2,
        "cutout_card",
        Primitive::plane(1.0, 1.0),
        Vec3::Y * 0.6,
        Material::matte(1.0, 1.0, 1.0, 0.9)
            .with_base_color_texture(95, [1.0, 1.0], [0.0, 0.0])
            .with_alpha_cutoff(0.5),
    ));
    let mut blocker = Instance::new(
        3,
        "blocker",
        Primitive::plane(0.6, 0.6),
        Vec3::Y * 1.2,
        Material::matte(0.25, 0.35, 0.65, 0.9),
    );
    blocker.cast_shadow = false;
    cut_f.instances.push(blocker);
    let cut_plain = r256.render(&cut_f).unwrap();
    assert_eq!(r256.textures.image_generate_mips(95), Some(true));
    // Ground at z = +1.5 (py = 224) lies outside both blocker ([73..183]) and cutout_card ([53..203]),
    // inside cutout_card's +Z shadow ([-0.2, +1.8]): left (x = -0.5, px = 96) is shadowed by the
    // opaque half, while right (x = +0.5, px = 160) is sunlit through the alpha-discarded half.
    let g_shadow = cut_plain.pixel(96, 224).unwrap();
    let g_lit = cut_plain.pixel(160, 224).unwrap();
    assert!(
        g_lit[0].saturating_sub(g_shadow[0]) > 40,
        "mipped alpha_cutoff card must cast perforated shadow: shadow={g_shadow:?} lit={g_lit:?}"
    );
    cut_f.occluded_highlight = Some(crate::OccludedHighlightConfig {
        ids: vec![2],
        color: [1.0, 0.15, 0.1],
        opacity: 0.7,
        depth_threshold: 0.02,
    });
    let cut_hl = r256.render(&cut_f).unwrap();
    // Blocker spans roughly center [73..183]; card's opaque left half (~x=96, y=128) gets strong
    // red highlight tint while its alpha-discarded right half (~x=160, y=128) stays untouched.
    let p_opaque_plain = cut_plain.pixel(96, 128).unwrap();
    let p_opaque_hl = cut_hl.pixel(96, 128).unwrap();
    assert!(
        p_opaque_hl[0].saturating_sub(p_opaque_plain[0]) > 40,
        "mipped alpha_cutoff opaque half should receive occluded highlight: plain={p_opaque_plain:?} hl={p_opaque_hl:?}"
    );
    let p_hole_plain = cut_plain.pixel(160, 128).unwrap();
    let p_hole_hl = cut_hl.pixel(160, 128).unwrap();
    assert_eq!(
        p_hole_plain, p_hole_hl,
        "mipped alpha_cutoff discarded half must not receive occluded highlight"
    );
}

#[test]
fn cpu_mip_tables_and_polyphase_filter_invariants() {
    let tables = texture::SrgbMipTables::new();
    // 1. Exact monotonic sRGB LUT round-trip across all 256 byte values + edge inputs.
    assert_eq!(tables.decode_u8(0), 0.0);
    assert_eq!(tables.decode_u8(255), 1.0);
    for i in 0..=255u8 {
        if i > 0 {
            assert!(tables.decode_u8(i) > tables.decode_u8(i - 1));
        }
        assert_eq!(
            tables.encode_u8(tables.decode_u8(i)),
            i,
            "sRGB LUT round-trip failed for {i}"
        );
    }
    assert_eq!(tables.encode_u8(0.5), 188);
    assert_eq!(tables.encode_u8(0.0), 0);
    assert_eq!(tables.encode_u8(-0.0), 0);
    assert_eq!(tables.encode_u8(f32::NAN), 0);
    assert_eq!(tables.encode_u8(f32::from_bits(0x7f80_0001)), 0);
    assert_eq!(tables.encode_u8(f32::NEG_INFINITY), 0);
    assert_eq!(tables.encode_u8(f32::INFINITY), 255);
    assert_eq!(tables.encode_u8(1e-40), 0);
    assert_eq!(tables.encode_u8(1.0), 255);
    assert_eq!(tables.encode_u8(-1.0), 0);
    assert_eq!(tables.encode_u8(2.0), 255);

    let collect_mips = |w: u32, h: u32, cs: TextureColorSpace, rgba: &[u8], levels: u32| {
        let mut out = Vec::new();
        texture::generate_mip_levels(w, h, cs, rgba, levels, &tables, |lvl, mw, mh, data| {
            out.push((lvl, mw, mh, data.to_vec()));
        });
        out
    };

    // 2. Single-level textures emit zero extra levels.
    assert!(collect_mips(1, 1, TextureColorSpace::Srgb, &[1, 2, 3, 255], 1).is_empty());
    assert!(collect_mips(8, 8, TextureColorSpace::Srgb, &[1; 256], 1).is_empty());

    // 3. 512x1 and 1x512 sRGB alternating white/black -> every mip 1..=9 is exact [188,188,188,255].
    let mut alt = Vec::with_capacity(512 * 4);
    for i in 0..512u32 {
        let v = if i % 2 == 0 { 255 } else { 0 };
        alt.extend_from_slice(&[v, v, v, 255]);
    }
    let mips_h = collect_mips(512, 1, TextureColorSpace::Srgb, &alt, 10);
    let mips_v = collect_mips(1, 512, TextureColorSpace::Srgb, &alt, 10);
    assert_eq!(mips_h.len(), 9);
    assert_eq!(mips_v.len(), 9);
    for idx in 0..9usize {
        let expected_dim = 256u32 >> idx;
        assert_eq!(
            (mips_h[idx].0, mips_h[idx].1, mips_h[idx].2),
            (idx as u32 + 1, expected_dim, 1)
        );
        assert_eq!(
            (mips_v[idx].0, mips_v[idx].1, mips_v[idx].2),
            (idx as u32 + 1, 1, expected_dim)
        );
        for px in mips_h[idx].3.as_chunks::<4>().0 {
            assert_eq!(px, &[188, 188, 188, 255], "horizontal mip {}", idx + 1);
        }
        for px in mips_v[idx].3.as_chunks::<4>().0 {
            assert_eq!(px, &[188, 188, 188, 255], "vertical mip {}", idx + 1);
        }
    }

    // 4. 512x1 and 1x512 Linear alternating 255/0 -> every mip 1..=9 is exact [128,128,128,255].
    let mips_lin_h = collect_mips(512, 1, TextureColorSpace::Linear, &alt, 10);
    let mips_lin_v = collect_mips(1, 512, TextureColorSpace::Linear, &alt, 10);
    for (lvl, _, _, data) in &mips_lin_h {
        for px in data.as_chunks::<4>().0 {
            assert_eq!(px, &[128, 128, 128, 255], "linear horizontal mip {lvl}");
        }
    }
    for (lvl, _, _, data) in &mips_lin_v {
        for px in data.as_chunks::<4>().0 {
            assert_eq!(px, &[128, 128, 128, 255], "linear vertical mip {lvl}");
        }
    }

    // 5. Exact NPOT polyphase energy conservation on 5x1 and 1x5: impulse at every pos -> root = 51 (= 255/5).
    for impulse in 0..5usize {
        let mut strip = vec![0u8; 5 * 4];
        for i in 0..5 {
            strip[i * 4 + 3] = 255;
        }
        strip[impulse * 4] = 255;
        let mips_x = collect_mips(5, 1, TextureColorSpace::Linear, &strip, 3);
        let mips_y = collect_mips(1, 5, TextureColorSpace::Linear, &strip, 3);
        assert_eq!(
            (mips_x[0].1, mips_x[0].2, mips_x[1].1, mips_x[1].2),
            (2, 1, 1, 1)
        );
        assert_eq!(
            (mips_y[0].1, mips_y[0].2, mips_y[1].1, mips_y[1].2),
            (1, 2, 1, 1)
        );
        assert_eq!(
            mips_x[1].3,
            vec![51, 0, 0, 255],
            "5x1 impulse at {impulse} must conserve exact 1/5 energy"
        );
        assert_eq!(
            mips_y[1].3,
            vec![51, 0, 0, 255],
            "1x5 impulse at {impulse} must conserve exact 1/5 energy"
        );
    }

    // 6. NPOT 3x5, mixed odd/even (2x3, 3x2, 7x13), and long odd-chain (4095x1, 1x4095) constant preservation + corner impulse.
    let const_lin = [77u8, 133, 211, 49].repeat(15);
    let m_const_lin = collect_mips(3, 5, TextureColorSpace::Linear, &const_lin, 3);
    assert_eq!(m_const_lin.len(), 2);
    assert_eq!((m_const_lin[0].1, m_const_lin[0].2), (1, 2));
    assert_eq!(m_const_lin[0].3, [77u8, 133, 211, 49].repeat(2));
    assert_eq!((m_const_lin[1].1, m_const_lin[1].2), (1, 1));
    assert_eq!(m_const_lin[1].3, vec![77u8, 133, 211, 49]);

    let const_srgb = [77u8, 133, 211, 255].repeat(15);
    let m_const_srgb = collect_mips(3, 5, TextureColorSpace::Srgb, &const_srgb, 3);
    assert_eq!(m_const_srgb[0].3, [77u8, 133, 211, 255].repeat(2));
    assert_eq!(m_const_srgb[1].3, vec![77u8, 133, 211, 255]);

    for &(w, h, levels) in &[
        (2u32, 3u32, 2u32),
        (3, 2, 2),
        (7, 13, 4),
        (4095, 1, 12),
        (1, 4095, 12),
    ] {
        let px = [91u8, 144, 203, 255];
        let src = px.repeat((w * h) as usize);
        let m_srgb = collect_mips(w, h, TextureColorSpace::Srgb, &src, levels);
        let m_lin = collect_mips(w, h, TextureColorSpace::Linear, &src, levels);
        assert_eq!(m_srgb.len(), (levels - 1) as usize, "{w}x{h}");
        assert_eq!(m_lin.len(), (levels - 1) as usize, "{w}x{h}");
        assert_eq!(m_srgb.last().unwrap().1, 1);
        assert_eq!(m_srgb.last().unwrap().2, 1);
        assert_eq!(m_srgb.last().unwrap().3, px.to_vec(), "srgb {w}x{h}");
        assert_eq!(m_lin.last().unwrap().3, px.to_vec(), "linear {w}x{h}");
    }

    let mut corner = [0u8, 0, 0, 255].repeat(15);
    corner[(4 * 3 + 2) * 4] = 255; // (2, 4) impulse -> (1/3)*(2/5)*255 = 34 at (0,1), 255/15 = 17 at root.
    let m_corner = collect_mips(3, 5, TextureColorSpace::Linear, &corner, 3);
    assert_eq!(m_corner[0].3, vec![0, 0, 0, 255, 34, 0, 0, 255]);
    assert_eq!(m_corner[1].3, vec![17, 0, 0, 255]);

    // 7. Srgb premultiplied alpha prevents color fringe bleed from alpha==0 neighbors;
    //    all-zero-alpha stays exact zero (no NaN); Linear filters channels independently of alpha.
    let fringe = [255u8, 0, 0, 255, 255, 0, 255, 0];
    let m_fringe = collect_mips(2, 1, TextureColorSpace::Srgb, &fringe, 2);
    assert_eq!(m_fringe[0].3, vec![255, 0, 0, 128]);

    let zero_alpha = [255u8, 128, 64, 0].repeat(4);
    let m_zero = collect_mips(2, 2, TextureColorSpace::Srgb, &zero_alpha, 2);
    assert_eq!(m_zero[0].3, vec![0, 0, 0, 0]);

    let lin_zero_alpha = [200u8, 100, 50, 0, 100, 200, 150, 0];
    let m_lin_zero = collect_mips(2, 1, TextureColorSpace::Linear, &lin_zero_alpha, 2);
    assert_eq!(m_lin_zero[0].3, vec![150, 150, 100, 0]);

    // 8. Bit-exact repeatability.
    assert_eq!(
        collect_mips(3, 5, TextureColorSpace::Srgb, &const_srgb, 3),
        m_const_srgb
    );
}

#[test]
fn base_color_on_headless_adapter() {
    let pref = if cfg!(target_os = "macos") {
        BackendPref::Auto
    } else {
        BackendPref::Software
    };
    let mut r = renderer(pref);
    sampling(&mut r);
    cache(&mut r);
    mips_filtering_and_cache(&mut r, pref);
}
#[test]
#[ignore = "requires a hardware GPU"]
fn base_color_on_hardware() {
    let mut r = renderer(BackendPref::Hardware);
    eprintln!("{:?}", r.adapter_summary());
    sampling(&mut r);
    cache(&mut r);
    mips_filtering_and_cache(&mut r, BackendPref::Hardware);
}
