//! Renderer-local sRGB and linear texture uploads with two-level bind-group
//! caching. Neutral 1x1 fallbacks have no public keys and never consume caller
//! cache slots or byte budgets. Bind groups keep their referenced views alive.
use super::*;
use crate::ir::{Material, TextureColorSpace, TextureData};
use std::collections::BTreeSet;

/// Maximum logical image keys resident on this renderer, excluding fallbacks.
pub const MAX_CACHED_TEXTURES: usize = crate::ir::MAX_FRAME_TEXTURES;
/// Upper bound on resident RGBA8 bytes (including generated mip levels), excluding the neutral 1x1 fallbacks.
pub const MAX_TEXTURE_CACHE_BYTES: usize = crate::ir::MAX_FRAME_TEXTURE_BYTES;
/// Baseline cap on cached material bind groups across frames (grows only if a
/// single validated frame simultaneously references more distinct tuples).
pub(super) const MAX_CACHED_GROUPS: usize = 512;

/// Canonical 6-slot material binding tuple:
/// `[base_color, normal, metallic_roughness, emissive, micro_detail, lightmap]`.
pub(super) type MaterialTextureKey = [Option<u64>; 6];

#[derive(Clone, Copy)]
pub(super) struct TexturePrepareOpts {
    pub(super) include_sun_filter: bool,
    pub(super) include_surface_field: bool,
    pub(super) byte_limit: usize,
}

pub(super) fn material_key(m: &Material) -> MaterialTextureKey {
    [
        m.base_color_texture,
        m.normal_texture,
        m.metallic_roughness_texture,
        m.emissive_texture,
        m.micro_detail_texture,
        m.lightmap_texture,
    ]
}

pub(super) struct SrgbMipTables {
    decode: [f32; 256],
    encode_midpoints: [f32; 255],
}

impl SrgbMipTables {
    pub(super) fn new() -> Self {
        let mut decode = [0.0f32; 256];
        for (i, slot) in decode.iter_mut().enumerate() {
            *slot = crate::ir::srgb_to_linear_channel(i as f32 / 255.0);
        }
        let mut encode_midpoints = [0.0f32; 255];
        for (k, slot) in encode_midpoints.iter_mut().enumerate() {
            *slot = crate::ir::srgb_to_linear_channel((k as f32 + 0.5) / 255.0);
        }
        Self {
            decode,
            encode_midpoints,
        }
    }

    #[inline]
    pub(super) fn decode_u8(&self, v: u8) -> f32 {
        self.decode[usize::from(v)]
    }

    #[inline]
    pub(super) fn encode_u8(&self, linear: f32) -> u8 {
        let clamped = scrim_math::dmath::clamp(linear, 0.0, 1.0);
        self.encode_midpoints.partition_point(|&m| clamped >= m) as u8
    }
}

#[inline]
fn encode_unorm_u8(v: f32) -> u8 {
    let clamped = scrim_math::dmath::clamp(v, 0.0, 1.0);
    (clamped * 255.0 + 0.5) as u8
}

fn decode_row_into(
    rgba_row: &[u8],
    color_space: TextureColorSpace,
    tables: &SrgbMipTables,
    out: &mut [[f32; 4]],
) {
    debug_assert_eq!(rgba_row.len(), out.len() * 4);
    let (pixels, rem) = rgba_row.as_chunks::<4>();
    debug_assert!(rem.is_empty());
    match color_space {
        TextureColorSpace::Srgb => {
            for (dst, px) in out.iter_mut().zip(pixels) {
                let a = f32::from(px[3]) / 255.0;
                *dst = [
                    tables.decode_u8(px[0]) * a,
                    tables.decode_u8(px[1]) * a,
                    tables.decode_u8(px[2]) * a,
                    a,
                ];
            }
        }
        TextureColorSpace::Linear => {
            for (dst, px) in out.iter_mut().zip(pixels) {
                *dst = [
                    f32::from(px[0]) / 255.0,
                    f32::from(px[1]) / 255.0,
                    f32::from(px[2]) / 255.0,
                    f32::from(px[3]) / 255.0,
                ];
            }
        }
    }
}

fn encode_mip_rgba(
    src: &[[f32; 4]],
    color_space: TextureColorSpace,
    tables: &SrgbMipTables,
    out: &mut Vec<u8>,
) {
    out.clear();
    out.reserve(src.len() * 4);
    match color_space {
        TextureColorSpace::Srgb => {
            for &[r, g, b, a] in src {
                if a >= 1e-20 {
                    out.push(tables.encode_u8(r / a));
                    out.push(tables.encode_u8(g / a));
                    out.push(tables.encode_u8(b / a));
                    out.push(encode_unorm_u8(a));
                } else {
                    out.extend_from_slice(&[0, 0, 0, 0]);
                }
            }
        }
        TextureColorSpace::Linear => {
            for &[r, g, b, a] in src {
                out.push(encode_unorm_u8(r));
                out.push(encode_unorm_u8(g));
                out.push(encode_unorm_u8(b));
                out.push(encode_unorm_u8(a));
            }
        }
    }
}

/// Deterministic 1D exact area-coverage polyphase box filter from `src.len()` to
/// `dst.len() == (src.len() / 2).max(1)`. Preserves uniform constants and distributes
/// exact equal total weight across all input texels for both even and odd lengths.
fn downsample_row_1d(src: &[[f32; 4]], dst: &mut [[f32; 4]]) {
    let src_n = src.len();
    let dst_n = dst.len();
    debug_assert_eq!(dst_n, (src_n / 2).max(1));
    if src_n == 1 {
        dst[0] = src[0];
        return;
    }
    if src_n == dst_n * 2 {
        for (j, out) in dst.iter_mut().enumerate() {
            let p0 = src[2 * j];
            let p1 = src[2 * j + 1];
            *out = [
                (p0[0] + p1[0]) * 0.5,
                (p0[1] + p1[1]) * 0.5,
                (p0[2] + p1[2]) * 0.5,
                (p0[3] + p1[3]) * 0.5,
            ];
        }
        return;
    }
    debug_assert_eq!(src_n, dst_n * 2 + 1);
    let denom = src_n as f32;
    let w1 = dst_n as f32;
    for (j, out) in dst.iter_mut().enumerate() {
        let w0 = (dst_n - j) as f32;
        let w2 = (j + 1) as f32;
        let p0 = src[2 * j];
        let p1 = src[2 * j + 1];
        let p2 = src[2 * j + 2];
        *out = [
            (w0 * p0[0] + w1 * p1[0] + w2 * p2[0]) / denom,
            (w0 * p0[1] + w1 * p1[1] + w2 * p2[1]) / denom,
            (w0 * p0[2] + w1 * p1[2] + w2 * p2[2]) / denom,
            (w0 * p0[3] + w1 * p1[3] + w2 * p2[3]) / denom,
        ];
    }
}

/// Streams source rows one at a time through horizontal then vertical 1D polyphase
/// box filtering, producing `dst` of size `dst_w * dst_h` where
/// `dst_w = (src_w / 2).max(1)` and `dst_h = (src_h / 2).max(1)`.
fn downsample_2d_stream(
    src_w: usize,
    src_h: usize,
    mut fetch_h_row: impl FnMut(usize, &mut [[f32; 4]]),
    dst: &mut Vec<[f32; 4]>,
    row_buf0: &mut Vec<[f32; 4]>,
    row_buf1: &mut Vec<[f32; 4]>,
    row_buf2: &mut Vec<[f32; 4]>,
) {
    let dst_w = (src_w / 2).max(1);
    let dst_h = (src_h / 2).max(1);
    dst.resize(dst_w * dst_h, [0.0; 4]);
    if src_h == 1 {
        fetch_h_row(0, &mut dst[..dst_w]);
        return;
    }
    row_buf0.resize(dst_w, [0.0; 4]);
    row_buf1.resize(dst_w, [0.0; 4]);
    if src_h == dst_h * 2 {
        for j in 0..dst_h {
            fetch_h_row(2 * j, &mut row_buf0[..dst_w]);
            fetch_h_row(2 * j + 1, &mut row_buf1[..dst_w]);
            let dst_row = &mut dst[j * dst_w..(j + 1) * dst_w];
            for x in 0..dst_w {
                let p0 = row_buf0[x];
                let p1 = row_buf1[x];
                dst_row[x] = [
                    (p0[0] + p1[0]) * 0.5,
                    (p0[1] + p1[1]) * 0.5,
                    (p0[2] + p1[2]) * 0.5,
                    (p0[3] + p1[3]) * 0.5,
                ];
            }
        }
        return;
    }
    debug_assert_eq!(src_h, dst_h * 2 + 1);
    row_buf2.resize(dst_w, [0.0; 4]);
    fetch_h_row(0, &mut row_buf0[..dst_w]);
    let denom = src_h as f32;
    let w1 = dst_h as f32;
    for j in 0..dst_h {
        let w0 = (dst_h - j) as f32;
        let w2 = (j + 1) as f32;
        fetch_h_row(2 * j + 1, &mut row_buf1[..dst_w]);
        fetch_h_row(2 * j + 2, &mut row_buf2[..dst_w]);
        let dst_row = &mut dst[j * dst_w..(j + 1) * dst_w];
        for x in 0..dst_w {
            let p0 = row_buf0[x];
            let p1 = row_buf1[x];
            let p2 = row_buf2[x];
            dst_row[x] = [
                (w0 * p0[0] + w1 * p1[0] + w2 * p2[0]) / denom,
                (w0 * p0[1] + w1 * p1[1] + w2 * p2[1]) / denom,
                (w0 * p0[2] + w1 * p1[2] + w2 * p2[2]) / denom,
                (w0 * p0[3] + w1 * p1[3] + w2 * p2[3]) / denom,
            ];
        }
        std::mem::swap(row_buf0, row_buf2);
    }
}

/// Generates mip levels `1..mip_level_count` progressively in linear `f32` (premultiplied
/// linear for `Srgb`, independent channels for `Linear`), invoking `on_level(level, w, h, rgba)`
/// for each generated mip. Allocates nothing when `mip_level_count <= 1`.
pub(super) fn generate_mip_levels(
    width: u32,
    height: u32,
    color_space: TextureColorSpace,
    mip0_rgba: &[u8],
    mip_level_count: u32,
    tables: &SrgbMipTables,
    mut on_level: impl FnMut(u32, u32, u32, &[u8]),
) {
    if mip_level_count <= 1 {
        return;
    }
    let w0 = width as usize;
    let h0 = height as usize;
    let mut src_row = vec![[0.0f32; 4]; w0];
    let mut row_buf0 = Vec::new();
    let mut row_buf1 = Vec::new();
    let mut row_buf2 = Vec::new();
    let mut cur = Vec::new();
    let mut next = Vec::new();
    let mut encoded = Vec::new();

    // Level 0 -> Level 1 streams mip-0 rows directly from &[u8] to avoid allocating
    // a full-resolution [f32; 4] mip-0 working buffer.
    downsample_2d_stream(
        w0,
        h0,
        |y, out_row| {
            let start = y * w0 * 4;
            decode_row_into(
                &mip0_rgba[start..start + w0 * 4],
                color_space,
                tables,
                &mut src_row,
            );
            downsample_row_1d(&src_row, out_row);
        },
        &mut cur,
        &mut row_buf0,
        &mut row_buf1,
        &mut row_buf2,
    );
    drop(src_row);

    let mut cur_w = (w0 / 2).max(1);
    let mut cur_h = (h0 / 2).max(1);
    encode_mip_rgba(&cur, color_space, tables, &mut encoded);
    on_level(1, cur_w as u32, cur_h as u32, &encoded);

    for level in 2..mip_level_count {
        downsample_2d_stream(
            cur_w,
            cur_h,
            |y, out_row| {
                let start = y * cur_w;
                downsample_row_1d(&cur[start..start + cur_w], out_row);
            },
            &mut next,
            &mut row_buf0,
            &mut row_buf1,
            &mut row_buf2,
        );
        cur_w = (cur_w / 2).max(1);
        cur_h = (cur_h / 2).max(1);
        std::mem::swap(&mut cur, &mut next);
        encode_mip_rgba(&cur, color_space, tables, &mut encoded);
        on_level(level, cur_w as u32, cur_h as u32, &encoded);
    }
}

struct CachedImage {
    width: u32,
    height: u32,
    color_space: TextureColorSpace,
    generate_mips: bool,
    resident_bytes: usize,
    hash: [u64; 2],
    last_used: u64,
    upload_id: u64,
    view: wgpu::TextureView,
}

impl CachedImage {
    fn bytes(&self) -> usize {
        self.resident_bytes
    }

    fn matches(&self, t: &TextureData) -> bool {
        self.width == t.width()
            && self.height == t.height()
            && self.color_space == t.color_space()
            && self.generate_mips == t.generate_mips()
            && self.hash == t.content_hash()
    }
}

struct CachedGroup {
    last_used: u64,
    group: wgpu::BindGroup,
}

pub(super) struct TextureCache {
    pub(super) layout: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    lightmap_sampler: wgpu::Sampler,
    srgb_tables: SrgbMipTables,
    white_srgb: wgpu::TextureView,
    flat_normal: wgpu::TextureView,
    white_linear: wgpu::TextureView,
    black_linear: wgpu::TextureView,
    default_group: wgpu::BindGroup,
    images: BTreeMap<u64, CachedImage>,
    groups: BTreeMap<MaterialTextureKey, CachedGroup>,
    seq: u64,
    next_upload_id: u64,
}

fn tex_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: true },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

impl TextureCache {
    pub(super) fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("scrim-material-bgl"),
            entries: &[
                tex_entry(0),
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                tex_entry(2),
                tex_entry(3),
                tex_entry(4),
                tex_entry(5),
                tex_entry(6),
                wgpu::BindGroupLayoutEntry {
                    binding: 7,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("scrim-material-repeat"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        });
        let lightmap_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("scrim-lightmap-clamp"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let srgb_tables = SrgbMipTables::new();
        let white_srgb = upload_image(
            device,
            queue,
            1,
            1,
            TextureColorSpace::Srgb,
            &[255, 255, 255, 255],
            1,
            &srgb_tables,
            "scrim-fallback-white-srgb",
        );
        let flat_normal = upload_image(
            device,
            queue,
            1,
            1,
            TextureColorSpace::Linear,
            &[128, 128, 255, 255],
            1,
            &srgb_tables,
            "scrim-fallback-flat-normal",
        );
        let white_linear = upload_image(
            device,
            queue,
            1,
            1,
            TextureColorSpace::Linear,
            &[255, 255, 255, 255],
            1,
            &srgb_tables,
            "scrim-fallback-white-linear",
        );
        let black_linear = upload_image(
            device,
            queue,
            1,
            1,
            TextureColorSpace::Linear,
            &[0, 0, 0, 255],
            1,
            &srgb_tables,
            "scrim-fallback-black-linear",
        );
        let default_group = create_material_group(
            device,
            &layout,
            &sampler,
            &lightmap_sampler,
            &white_srgb,
            &flat_normal,
            &white_linear,
            &white_srgb,
            &flat_normal,
            &black_linear,
        );
        Self {
            layout,
            sampler,
            lightmap_sampler,
            srgb_tables,
            white_srgb,
            flat_normal,
            white_linear,
            black_linear,
            default_group,
            images: BTreeMap::new(),
            groups: BTreeMap::new(),
            seq: 0,
            next_upload_id: 1,
        }
    }

    // Called only after all fallible frame preparation. Reserve space for the
    // *entire* working set first, so a replacement that grows cannot evict a hit.
    pub(super) fn prepare(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        frame: &Frame,
        instances: &[crate::Instance],
        byte_limit: usize,
    ) {
        self.prepare_for_keys(
            device,
            queue,
            frame,
            instances.iter().map(|inst| material_key(&inst.material)),
            TexturePrepareOpts {
                include_sun_filter: true,
                include_surface_field: true,
                byte_limit,
            },
        );
    }

    pub(super) fn prepare_for_keys(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        frame: &Frame,
        material_keys: impl Iterator<Item = MaterialTextureKey>,
        opts: TexturePrepareOpts,
    ) {
        if frame.textures.is_empty() {
            return;
        }
        let mut used_keys = BTreeSet::new();
        let mut used_tuples = BTreeSet::new();
        if opts.include_sun_filter
            && let Some((filter_key, _)) = resolve_sun_light_filter(&frame.sun).ok().flatten()
            && frame.textures.contains_key(&filter_key)
        {
            used_keys.insert(filter_key);
        }
        if opts.include_surface_field
            && let Some((field_key, _)) = resolve_surface_field(frame)
        {
            used_keys.insert(field_key);
        }
        for tuple in material_keys {
            if tuple != [None; 6] {
                used_tuples.insert(tuple);
                for key in tuple.into_iter().flatten() {
                    used_keys.insert(key);
                }
            }
        }
        if used_keys.is_empty() {
            return;
        }
        self.seq = self.seq.saturating_add(1);
        let mut count = self.images.len();
        let mut bytes = self.bytes();
        let mut invalidated = BTreeSet::new();

        for key in &used_keys {
            let image = &frame.textures[key];
            if let Some(cached) = self.images.get_mut(key) {
                cached.last_used = self.seq;
                if cached.matches(image) {
                    continue;
                }
                bytes -= cached.bytes();
                self.images.remove(key);
                count -= 1;
                invalidated.insert(*key);
            }
            bytes += image.resident_byte_size();
            count += 1;
        }
        while count > MAX_CACHED_TEXTURES || bytes > opts.byte_limit {
            // The validated frame alone fits, so a cold entry must exist.
            let (&key, item) = self
                .images
                .iter()
                .filter(|(k, _)| !used_keys.contains(k))
                .min_by_key(|(k, item)| (item.last_used, **k))
                .expect("validated texture working set fits an empty cache");
            bytes -= item.bytes();
            count -= 1;
            self.images.remove(&key);
            invalidated.insert(key);
        }
        if !invalidated.is_empty() {
            self.groups
                .retain(|tuple, _| !tuple.iter().flatten().any(|k| invalidated.contains(k)));
        }
        for key in used_keys {
            self.images.entry(key).or_insert_with(|| {
                let image = &frame.textures[&key];
                let view = upload_image(
                    device,
                    queue,
                    image.width(),
                    image.height(),
                    image.color_space(),
                    image.rgba(),
                    image.mip_level_count(),
                    &self.srgb_tables,
                    "scrim-material-tex",
                );
                let upload_id = self.next_upload_id;
                self.next_upload_id = self.next_upload_id.wrapping_add(1).max(1);
                CachedImage {
                    width: image.width(),
                    height: image.height(),
                    color_space: image.color_space(),
                    generate_mips: image.generate_mips(),
                    resident_bytes: image.resident_byte_size(),
                    hash: image.content_hash(),
                    last_used: self.seq,
                    upload_id,
                    view,
                }
            });
        }
        debug_assert_eq!(bytes, self.bytes());

        for &tuple in &used_tuples {
            if let Some(entry) = self.groups.get_mut(&tuple) {
                entry.last_used = self.seq;
                continue;
            }
            let base_v = tuple[0].map_or(&self.white_srgb, |k| &self.images[&k].view);
            let normal_v = tuple[1].map_or(&self.flat_normal, |k| &self.images[&k].view);
            let mr_v = tuple[2].map_or(&self.white_linear, |k| &self.images[&k].view);
            let emissive_v = tuple[3].map_or(&self.white_srgb, |k| &self.images[&k].view);
            let micro_v = tuple[4].map_or(&self.flat_normal, |k| &self.images[&k].view);
            let lightmap_v = tuple[5].map_or(&self.black_linear, |k| &self.images[&k].view);
            let group = create_material_group(
                device,
                &self.layout,
                &self.sampler,
                &self.lightmap_sampler,
                base_v,
                normal_v,
                mr_v,
                emissive_v,
                micro_v,
                lightmap_v,
            );
            self.groups.insert(
                tuple,
                CachedGroup {
                    last_used: self.seq,
                    group,
                },
            );
        }

        let max_groups = MAX_CACHED_GROUPS.max(used_tuples.len());
        while self.groups.len() > max_groups {
            let Some(&victim) = self
                .groups
                .iter()
                .filter(|(tuple, _)| !used_tuples.contains(*tuple))
                .min_by_key(|(tuple, entry)| (entry.last_used, **tuple))
                .map(|(tuple, _)| tuple)
            else {
                break;
            };
            self.groups.remove(&victim);
        }
    }

    fn bytes(&self) -> usize {
        self.images.values().map(CachedImage::bytes).sum()
    }

    pub(super) fn white_srgb_view(&self) -> &wgpu::TextureView {
        &self.white_srgb
    }

    pub(super) fn black_linear_view(&self) -> &wgpu::TextureView {
        &self.black_linear
    }

    pub(super) fn view_and_id(&self, key: Option<u64>) -> (&wgpu::TextureView, Option<u64>) {
        if let Some(k) = key
            && let Some(img) = self.images.get(&k)
        {
            (&img.view, Some(img.upload_id))
        } else {
            (&self.white_srgb, None)
        }
    }

    pub(super) fn view_and_id_or_black(
        &self,
        key: Option<u64>,
    ) -> (&wgpu::TextureView, Option<u64>) {
        if let Some(k) = key
            && let Some(img) = self.images.get(&k)
        {
            (&img.view, Some(img.upload_id))
        } else {
            (&self.black_linear, None)
        }
    }

    pub(super) fn group(&self, key: MaterialTextureKey) -> &wgpu::BindGroup {
        if key == [None; 6] {
            &self.default_group
        } else {
            &self.groups[&key].group
        }
    }

    #[cfg(test)]
    pub(super) fn base_group(&self, key: Option<u64>) -> &wgpu::BindGroup {
        self.group([key, None, None, None, None, None])
    }

    #[cfg(test)]
    pub(super) fn cached_group_count(&self) -> usize {
        self.groups.len()
    }

    #[cfg(test)]
    pub(super) fn has_group(&self, key: MaterialTextureKey) -> bool {
        self.groups.contains_key(&key)
    }

    #[cfg(test)]
    pub(super) fn has_image(&self, key: u64) -> bool {
        self.images.contains_key(&key)
    }

    #[cfg(test)]
    pub(super) fn image_color_space(&self, key: u64) -> Option<TextureColorSpace> {
        self.images.get(&key).map(|img| img.color_space)
    }

    #[cfg(test)]
    pub(super) fn image_upload_id(&self, key: u64) -> Option<u64> {
        self.images.get(&key).map(|img| img.upload_id)
    }

    #[cfg(test)]
    pub(super) fn image_generate_mips(&self, key: u64) -> Option<bool> {
        self.images.get(&key).map(|img| img.generate_mips)
    }

    #[cfg(test)]
    pub(super) fn cached_bytes(&self) -> usize {
        self.bytes()
    }
}

impl Renderer {
    /// Count of user textures resident in this renderer, including reusable cold entries.
    pub fn cached_texture_count(&self) -> usize {
        self.textures.images.len()
    }
    /// Size of cached user RGBA8 data (including generated mip levels), excluding driver
    /// overhead and pending GPU work.
    pub fn cached_texture_bytes(&self) -> usize {
        self.textures.bytes()
    }
}

pub(super) fn device_sizes(frame: &Frame, limit: u32) -> Result<(), Error> {
    for (key, t) in &frame.textures {
        if t.width() > limit || t.height() > limit {
            return Err(render_err(format!(
                "textures[{key}] {}x{} exceeds device max_texture_dimension_2d={limit}",
                t.width(),
                t.height()
            )));
        }
    }
    Ok(())
}

// Both pass selection and shadow fitting call this after Frame::validate.
// Alpha-cutout (`alpha_cutoff.is_some()`) routes through the opaque + cutout-shadow
// pipelines and never through sorted translucency. Transmissive materials always
// route through sorted translucency (Pass 1b when HDR refraction is active).
pub(super) fn translucent(frame: &Frame, m: &Material) -> bool {
    if m.alpha_cutoff.is_some() {
        return false;
    }
    m.transmission.is_active()
        || m.albedo[3] < 1.0
        || m.base_color_texture
            .is_some_and(|k| frame.textures[&k].has_alpha())
}

#[allow(clippy::too_many_arguments)]
fn upload_image(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    width: u32,
    height: u32,
    color_space: TextureColorSpace,
    rgba: &[u8],
    mip_level_count: u32,
    tables: &SrgbMipTables,
    label: &str,
) -> wgpu::TextureView {
    let format = match color_space {
        TextureColorSpace::Srgb => wgpu::TextureFormat::Rgba8UnormSrgb,
        TextureColorSpace::Linear => wgpu::TextureFormat::Rgba8Unorm,
    };
    let size = wgpu::Extent3d {
        width,
        height,
        depth_or_array_layers: 1,
    };
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size,
        mip_level_count,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    queue.write_texture(
        texture.as_image_copy(),
        rgba,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(width * 4),
            rows_per_image: Some(height),
        },
        size,
    );
    generate_mip_levels(
        width,
        height,
        color_space,
        rgba,
        mip_level_count,
        tables,
        |level, mip_w, mip_h, mip_rgba| {
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &texture,
                    mip_level: level,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                mip_rgba,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(mip_w * 4),
                    rows_per_image: Some(mip_h),
                },
                wgpu::Extent3d {
                    width: mip_w,
                    height: mip_h,
                    depth_or_array_layers: 1,
                },
            );
        },
    );
    texture.create_view(&wgpu::TextureViewDescriptor::default())
}

#[allow(clippy::too_many_arguments)]
fn create_material_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    sampler: &wgpu::Sampler,
    lightmap_sampler: &wgpu::Sampler,
    base_color: &wgpu::TextureView,
    normal: &wgpu::TextureView,
    metallic_roughness: &wgpu::TextureView,
    emissive: &wgpu::TextureView,
    micro_detail: &wgpu::TextureView,
    lightmap: &wgpu::TextureView,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        layout,
        label: Some("scrim-material-bg"),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(base_color),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::Sampler(sampler),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::TextureView(normal),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: wgpu::BindingResource::TextureView(metallic_roughness),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: wgpu::BindingResource::TextureView(emissive),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: wgpu::BindingResource::TextureView(micro_detail),
            },
            wgpu::BindGroupEntry {
                binding: 6,
                resource: wgpu::BindingResource::TextureView(lightmap),
            },
            wgpu::BindGroupEntry {
                binding: 7,
                resource: wgpu::BindingResource::Sampler(lightmap_sampler),
            },
        ],
    })
}
