//! Small numeric fixtures verify sampling rather than relying on a screenshot.
use super::*;
use crate::ir::{Instance, Material, TextureData};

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
}

#[test]
fn base_color_on_headless_adapter() {
    let mut r = renderer(if cfg!(target_os = "macos") {
        BackendPref::Auto
    } else {
        BackendPref::Software
    });
    sampling(&mut r);
    cache(&mut r);
}
#[test]
#[ignore = "requires a hardware GPU"]
fn base_color_on_hardware() {
    let mut r = renderer(BackendPref::Hardware);
    eprintln!("{:?}", r.adapter_summary());
    sampling(&mut r);
    cache(&mut r);
}
