//! Renderer-local sRGB and linear texture uploads with two-level bind-group
//! caching. Neutral 1x1 fallbacks have no public keys and never consume caller
//! cache slots or byte budgets. Bind groups keep their referenced views alive.
use super::*;
use crate::ir::{Material, TextureColorSpace, TextureData};
use std::collections::BTreeSet;

/// Maximum logical image keys resident on this renderer, excluding fallbacks.
pub const MAX_CACHED_TEXTURES: usize = crate::ir::MAX_FRAME_TEXTURES;
/// Upper bound on resident RGBA8 texels, excluding the neutral 1x1 fallbacks.
pub const MAX_TEXTURE_CACHE_BYTES: usize = crate::ir::MAX_FRAME_TEXTURE_BYTES;
/// Baseline cap on cached material bind groups across frames (grows only if a
/// single validated frame simultaneously references more distinct tuples).
pub(super) const MAX_CACHED_GROUPS: usize = 512;

/// Canonical 6-slot material binding tuple:
/// `[base_color, normal, metallic_roughness, emissive, micro_detail, lightmap]`.
pub(super) type MaterialTextureKey = [Option<u64>; 6];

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

struct CachedImage {
    width: u32,
    height: u32,
    color_space: TextureColorSpace,
    hash: [u64; 2],
    last_used: u64,
    upload_id: u64,
    view: wgpu::TextureView,
}

impl CachedImage {
    fn bytes(&self) -> usize {
        self.width as usize * self.height as usize * 4
    }

    fn matches(&self, t: &TextureData) -> bool {
        self.width == t.width()
            && self.height == t.height()
            && self.color_space == t.color_space()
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
        let white_srgb = upload_image(
            device,
            queue,
            1,
            1,
            TextureColorSpace::Srgb,
            &[255, 255, 255, 255],
            "scrim-fallback-white-srgb",
        );
        let flat_normal = upload_image(
            device,
            queue,
            1,
            1,
            TextureColorSpace::Linear,
            &[128, 128, 255, 255],
            "scrim-fallback-flat-normal",
        );
        let white_linear = upload_image(
            device,
            queue,
            1,
            1,
            TextureColorSpace::Linear,
            &[255, 255, 255, 255],
            "scrim-fallback-white-linear",
        );
        let black_linear = upload_image(
            device,
            queue,
            1,
            1,
            TextureColorSpace::Linear,
            &[0, 0, 0, 255],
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
        if frame.textures.is_empty() {
            return;
        }
        let mut used_keys = BTreeSet::new();
        let mut used_tuples = BTreeSet::new();
        if let Some((filter_key, _)) = resolve_sun_light_filter(&frame.sun).ok().flatten()
            && frame.textures.contains_key(&filter_key)
        {
            used_keys.insert(filter_key);
        }
        if let Some((field_key, _)) = resolve_surface_field(frame) {
            used_keys.insert(field_key);
        }
        for inst in instances {
            let tuple = material_key(&inst.material);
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
            bytes += image.byte_size();
            count += 1;
        }
        while count > MAX_CACHED_TEXTURES || bytes > byte_limit {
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
                    "scrim-material-tex",
                );
                let upload_id = self.next_upload_id;
                self.next_upload_id = self.next_upload_id.wrapping_add(1).max(1);
                CachedImage {
                    width: image.width(),
                    height: image.height(),
                    color_space: image.color_space(),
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
}

impl Renderer {
    /// Count of user textures resident in this renderer, including reusable cold entries.
    pub fn cached_texture_count(&self) -> usize {
        self.textures.images.len()
    }
    /// Size of cached user RGBA8 data, excluding driver overhead and pending GPU work.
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

fn upload_image(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    width: u32,
    height: u32,
    color_space: TextureColorSpace,
    rgba: &[u8],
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
        mip_level_count: 1,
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
