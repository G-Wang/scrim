//! Renderer-local sRGB uploads. The white fallback has no public key and does
//! not take up a caller slot. Bind groups keep their views and textures alive.
use super::*;
use crate::ir::{Material, TextureData};

/// Maximum logical image keys resident on this renderer, excluding the fallback.
pub const MAX_CACHED_TEXTURES: usize = crate::ir::MAX_FRAME_TEXTURES;
/// Upper bound on resident RGBA8 texels, excluding the four-byte fallback.
pub const MAX_TEXTURE_CACHE_BYTES: usize = crate::ir::MAX_FRAME_TEXTURE_BYTES;

struct CachedTexture {
    width: u32,
    height: u32,
    hash: [u64; 2],
    last_used: u64,
    group: wgpu::BindGroup,
}
impl CachedTexture {
    fn bytes(&self) -> usize {
        self.width as usize * self.height as usize * 4
    }
    fn matches(&self, t: &TextureData) -> bool {
        self.width == t.width() && self.height == t.height() && self.hash == t.content_hash()
    }
}
pub(super) struct TextureCache {
    pub(super) layout: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    white: wgpu::BindGroup,
    items: BTreeMap<u64, CachedTexture>,
    seq: u64,
}

impl TextureCache {
    pub(super) fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("scrim-material-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("scrim-base-color-repeat"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let white = upload(device, queue, &layout, &sampler, 1, 1, &[255; 4]);
        Self {
            layout,
            sampler,
            white,
            items: BTreeMap::new(),
            seq: 0,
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
        let used: BTreeSet<_> = instances
            .iter()
            .filter_map(|i| i.material.base_color_texture)
            .collect();
        if used.is_empty() {
            return;
        }
        self.seq = self.seq.saturating_add(1);
        let mut count = self.items.len();
        let mut bytes = self.bytes();
        for key in &used {
            let image = &frame.textures[key];
            if let Some(cached) = self.items.get_mut(key) {
                cached.last_used = self.seq;
                if cached.matches(image) {
                    continue;
                }
                bytes -= cached.bytes();
                self.items.remove(key);
                count -= 1;
            }
            bytes += image.byte_size();
            count += 1;
        }
        while count > MAX_CACHED_TEXTURES || bytes > byte_limit {
            // The validated frame alone fits, so a cold entry must exist.
            let (&key, item) = self
                .items
                .iter()
                .filter(|(k, _)| !used.contains(k))
                .min_by_key(|(k, item)| (item.last_used, **k))
                .expect("validated texture working set fits an empty cache");
            bytes -= item.bytes();
            count -= 1;
            self.items.remove(&key);
        }
        for key in used {
            self.items.entry(key).or_insert_with(|| {
                let image = &frame.textures[&key];
                let group = upload(
                    device,
                    queue,
                    &self.layout,
                    &self.sampler,
                    image.width(),
                    image.height(),
                    image.rgba(),
                );
                CachedTexture {
                    width: image.width(),
                    height: image.height(),
                    hash: image.content_hash(),
                    last_used: self.seq,
                    group,
                }
            });
        }
        debug_assert_eq!(bytes, self.bytes());
    }
    fn bytes(&self) -> usize {
        self.items.values().map(CachedTexture::bytes).sum()
    }

    pub(super) fn group(&self, key: Option<u64>) -> &wgpu::BindGroup {
        key.map_or(&self.white, |k| &self.items[&k].group)
    }
}

impl Renderer {
    /// Count of user textures resident in this renderer, including reusable cold entries.
    pub fn cached_texture_count(&self) -> usize {
        self.textures.items.len()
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
pub(super) fn translucent(frame: &Frame, m: &Material) -> bool {
    m.albedo[3] < 1.0
        || m.base_color_texture
            .is_some_and(|k| frame.textures[&k].has_alpha())
}

fn upload(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    layout: &wgpu::BindGroupLayout,
    sampler: &wgpu::Sampler,
    width: u32,
    height: u32,
    rgba: &[u8],
) -> wgpu::BindGroup {
    let size = wgpu::Extent3d {
        width,
        height,
        depth_or_array_layers: 1,
    };
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("scrim-base-color"),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8UnormSrgb,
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
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        layout,
        label: Some("scrim-base-color-bg"),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&view),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::Sampler(sampler),
            },
        ],
    })
}
