//! Private scene-resolution scaling helpers and cached fullscreen blit pass
//! shared by `DesktopRunner` and `OverlappedRenderPipeline`.
//!
//! Renders 3D at `(scene_w, scene_h)` into a persistent swapchain-format texture
//! and linearly blits to native `(surf_w, surf_h)` (`LoadOp::Clear(TRANSPARENT)`,
//! `blend: None`; 1 filterable 2D texture + 1 linear clamp sampler, 0 UBOs/SSBOs/VBs,
//! `Features::empty()`). `*Srgb` formats filter in linear light via hardware
//! sRGB decode/encode; `*Unorm` fallbacks interpolate in encoded space. When
//! `(scene_w, scene_h) == (surf_w, surf_h)`, no texture/blit is created and any
//! cached target is dropped immediately.

use scrim_core::Error;
use scrim_render::render_err;
use std::borrow::Cow;
#[cfg(not(target_family = "wasm"))]
use wgpu::wgc::resource::ParentDevice;
use wgpu::{
    AddressMode, BindGroup, BindGroupDescriptor, BindGroupEntry, BindGroupLayout,
    BindGroupLayoutDescriptor, BindGroupLayoutEntry, BindingResource, BindingType, Color,
    ColorTargetState, ColorWrites, CommandEncoderDescriptor, Device, Extent3d, FilterMode,
    FragmentState, LoadOp, MipmapFilterMode, Operations, PipelineLayout, PipelineLayoutDescriptor,
    Queue, RenderPassColorAttachment, RenderPassDescriptor, RenderPipeline,
    RenderPipelineDescriptor, Sampler, SamplerBindingType, SamplerDescriptor, ShaderModule,
    ShaderModuleDescriptor, ShaderSource, ShaderStages, StoreOp, SubmissionIndex, Texture,
    TextureDescriptor, TextureDimension as Dim, TextureFormat as F, TextureSampleType,
    TextureUsages as Tu, TextureView, TextureViewDimension, VertexState,
};

const SCENE_BLIT_WGSL: &str = r#"
@group(0) @binding(0) var scene_tex: texture_2d<f32>;
@group(0) @binding(1) var scene_sampler: sampler;
struct VsOut { @builtin(position) pos: vec4<f32>, @location(0) uv: vec2<f32> };
@vertex fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
    // Fullscreen triangle covering NDC [-1, 1]^2 with top-left UV (0, 0).
    let x = f32(i32(vid & 1u) * 4 - 1); let y = f32(1 - i32(vid & 2u) * 2);
    return VsOut(vec4<f32>(x, y, 0.0, 1.0), vec2<f32>((x + 1.0) * 0.5, (1.0 - y) * 0.5));
}
@fragment fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    return textureSample(scene_tex, scene_sampler, in.uv);
}"#;

/// Validates `scale` is finite in `(0.0, 1.0]` (`E-USAGE`).
pub(crate) fn validate_scene_scale(scale: f32) -> Result<f32, Error> {
    if !scale.is_finite() || scale <= 0.0 || scale > 1.0 {
        return Err(Error::new(
            "E-USAGE",
            format!("scene_scale must be finite in (0.0, 1.0], got {scale}"),
        ));
    }
    Ok(scale)
}

/// Resolves `(scene_w, scene_h)` in `f64` (`(0, 0)` if minimized).
pub(crate) fn resolve_scene_size(surf_w: u32, surf_h: u32, scale: f32) -> (u32, u32) {
    if surf_w == 0 || surf_h == 0 {
        return (0, 0);
    }
    if scale >= 1.0 {
        return (surf_w, surf_h);
    }
    let scale_d = f64::from(scale);
    let w = (f64::from(surf_w) * scale_d + 0.5) as u32;
    let h = (f64::from(surf_h) * scale_d + 0.5) as u32;
    (w.clamp(1, surf_w), h.clamp(1, surf_h))
}

/// Validates a destination target before allocating or blitting a scaled scene.
pub(crate) fn validate_blit_target(
    device: &Device,
    view: &TextureView,
    format: F,
    width: u32,
    height: u32,
) -> Result<(), Error> {
    let max_dim = crate::session::MAX_SURFACE_DIMENSION;
    let max_tex = device.limits().max_texture_dimension_2d;
    let cap = max_dim.min(max_tex);
    if width == 0 || height == 0 || width > cap || height > cap {
        return Err(render_err(format!(
            "scene scale destination target dimensions {width}x{height} must be in 1..={cap} (surface limit {max_dim}, device max {max_tex})"
        )));
    }
    #[cfg(not(target_family = "wasm"))]
    if let (Some(d), Some(v)) = (device.as_core(), view.as_core())
        && v.same_device(&d).is_err()
    {
        return Err(render_err("target belongs to another device"));
    }
    #[cfg(target_family = "wasm")]
    let _ = device;
    let tex = view.texture();
    if tex.format() != format
        || tex.width() != width
        || tex.height() != height
        || tex.dimension() != Dim::D2
        || tex.depth_or_array_layers() != 1
        || tex.sample_count() != 1
        || tex.mip_level_count() != 1
        || !tex.usage().contains(Tu::RENDER_ATTACHMENT)
        || tex.usage().contains(Tu::TRANSIENT_ATTACHMENT)
    {
        return Err(render_err(format!(
            "expected 1-sample/mip/layer 2D non-transient RENDER_ATTACHMENT {width}x{height} {format:?}, got {}x{} {:?} {:?} {}s/{}m/{}l {:?}",
            tex.width(),
            tex.height(),
            tex.dimension(),
            tex.format(),
            tex.sample_count(),
            tex.mip_level_count(),
            tex.depth_or_array_layers(),
            tex.usage(),
        )));
    }
    Ok(())
}

struct SharedBlitResources {
    pipeline_layout: PipelineLayout,
    bgl: BindGroupLayout,
    shader: ShaderModule,
    sampler: Sampler,
}

struct CachedSceneTarget {
    bind_group: BindGroup,
    view: TextureView,
    _texture: Texture,
    width: u32,
    height: u32,
    format: F,
}

/// Cached fullscreen-triangle linear blit pass for scaled 3D rendering.
#[derive(Default)]
pub(crate) struct SceneBlitter {
    target: Option<CachedSceneTarget>,
    pipeline_format: Option<F>,
    pipeline: Option<RenderPipeline>,
    shared: Option<SharedBlitResources>,
}

impl SceneBlitter {
    pub(crate) const fn new() -> Self {
        Self {
            target: None,
            pipeline_format: None,
            pipeline: None,
            shared: None,
        }
    }

    #[cfg(test)]
    pub(crate) fn target_size(&self) -> Option<(u32, u32)> {
        self.target.as_ref().map(|t| (t.width, t.height))
    }

    #[cfg(test)]
    pub(crate) fn has_shared_objects(&self) -> bool {
        self.shared.is_some()
    }

    /// Drops the cached scene target immediately to release VRAM.
    pub(crate) fn drop_target(&mut self) {
        self.target = None;
    }

    /// Ensures the cached target and pipeline match `(scene_w, scene_h, format)`.
    pub(crate) fn prepare_target(
        &mut self,
        device: &Device,
        format: F,
        scene_w: u32,
        scene_h: u32,
    ) -> Result<&TextureView, Error> {
        if scene_w == 0 || scene_h == 0 {
            self.drop_target();
            return Err(render_err(format!(
                "scene scale target dimensions must be non-zero, got {scene_w}x{scene_h}"
            )));
        }
        let needs_target = match &self.target {
            Some(t) => t.width != scene_w || t.height != scene_h || t.format != format,
            None => true,
        };
        let needs_pipeline = self.pipeline_format != Some(format) || self.pipeline.is_none();
        if needs_target || needs_pipeline {
            self.ensure_shared(device);
        }
        if needs_pipeline {
            self.ensure_pipeline(device, format);
        }
        if needs_target {
            // Drop first to avoid doubling peak VRAM on resize.
            self.target = None;
            let shared = self
                .shared
                .as_ref()
                .ok_or_else(|| render_err("scene blit shared resources unavailable"))?;
            let size = Extent3d {
                width: scene_w,
                height: scene_h,
                depth_or_array_layers: 1,
            };
            let usage = Tu::RENDER_ATTACHMENT
                | Tu::TEXTURE_BINDING
                | if cfg!(test) {
                    Tu::COPY_DST
                } else {
                    Tu::empty()
                };
            let texture = device.create_texture(&TextureDescriptor {
                label: Some("scrim-scene-scale-target"),
                size,
                mip_level_count: 1,
                sample_count: 1,
                dimension: Dim::D2,
                format,
                usage,
                view_formats: &[],
                texture_binding_view_dimension: None,
            });
            let view = texture.create_view(&Default::default());
            let entries = &[
                BindGroupEntry {
                    binding: 0,
                    resource: BindingResource::TextureView(&view),
                },
                BindGroupEntry {
                    binding: 1,
                    resource: BindingResource::Sampler(&shared.sampler),
                },
            ];
            let bind_group = device.create_bind_group(&BindGroupDescriptor {
                label: Some("scrim-scene-scale-bg"),
                layout: &shared.bgl,
                entries,
            });
            self.target = Some(CachedSceneTarget {
                bind_group,
                view,
                _texture: texture,
                width: scene_w,
                height: scene_h,
                format,
            });
        }
        self.target
            .as_ref()
            .map(|t| &t.view)
            .ok_or_else(|| render_err("scene scale target failed to initialize"))
    }

    /// Blits the cached scaled scene texture linearly onto `dst_view` and
    /// returns the queue's optional [`SubmissionIndex`].
    pub(crate) fn blit(
        &self,
        device: &Device,
        queue: &Queue,
        dst_view: &TextureView,
        format: F,
    ) -> Result<Option<SubmissionIndex>, Error> {
        let target = self
            .target
            .as_ref()
            .ok_or_else(|| render_err("scene scale blit called without an active target"))?;
        if target.format != format || self.pipeline_format != Some(format) {
            return Err(render_err(format!(
                "scene scale blit format mismatch: target={:?}, pipeline={:?}, dst={format:?}",
                target.format, self.pipeline_format
            )));
        }
        let pipeline = self
            .pipeline
            .as_ref()
            .ok_or_else(|| render_err("scene scale blit pipeline unavailable"))?;

        let mut encoder = device.create_command_encoder(&CommandEncoderDescriptor {
            label: Some("scrim-scene-scale-encoder"),
        });
        {
            let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
                label: Some("scrim-scene-scale-pass"),
                color_attachments: &[Some(RenderPassColorAttachment {
                    view: dst_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: Operations {
                        load: LoadOp::Clear(Color::TRANSPARENT),
                        store: StoreOp::Store,
                    },
                })],
                ..Default::default()
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &target.bind_group, &[]);
            pass.draw(0..3, 0..1);
        }
        let submitted = queue.submit(std::iter::once(encoder.finish()));
        #[cfg(not(target_family = "wasm"))]
        if submitted.is_none() && device.as_core().is_some() {
            return Err(render_err(
                "scene scale blit queue submission failed without returning a submission index",
            ));
        }
        Ok(submitted)
    }

    fn ensure_shared(&mut self, device: &Device) {
        if self.shared.is_some() {
            return;
        }
        let ty = BindingType::Texture {
            sample_type: TextureSampleType::Float { filterable: true },
            view_dimension: TextureViewDimension::D2,
            multisampled: false,
        };
        let ent = |binding, ty| BindGroupLayoutEntry {
            binding,
            visibility: ShaderStages::FRAGMENT,
            ty,
            count: None,
        };
        let smp_ty = BindingType::Sampler(SamplerBindingType::Filtering);
        let bgl = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("scrim-scene-scale-bgl"),
            entries: &[ent(0, ty), ent(1, smp_ty)],
        });
        let pipeline_layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("scrim-scene-scale-pl"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let shader = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("scrim-scene-scale-shader"),
            source: ShaderSource::Wgsl(Cow::Borrowed(SCENE_BLIT_WGSL)),
        });
        let sampler = device.create_sampler(&SamplerDescriptor {
            label: Some("scrim-scene-scale-sampler"),
            address_mode_u: AddressMode::ClampToEdge,
            address_mode_v: AddressMode::ClampToEdge,
            address_mode_w: AddressMode::ClampToEdge,
            mag_filter: FilterMode::Linear,
            min_filter: FilterMode::Linear,
            mipmap_filter: MipmapFilterMode::Nearest,
            ..Default::default()
        });
        self.shared = Some(SharedBlitResources {
            pipeline_layout,
            bgl,
            shader,
            sampler,
        });
    }

    fn ensure_pipeline(&mut self, device: &Device, format: F) {
        if let Some(shared) = &self.shared {
            let target = ColorTargetState {
                format,
                blend: None,
                write_mask: ColorWrites::ALL,
            };
            let pipeline = device.create_render_pipeline(&RenderPipelineDescriptor {
                label: Some("scrim-scene-scale-pipeline"),
                layout: Some(&shared.pipeline_layout),
                vertex: VertexState {
                    module: &shared.shader,
                    entry_point: Some("vs_main"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                fragment: Some(FragmentState {
                    module: &shared.shader,
                    entry_point: Some("fs_main"),
                    compilation_options: Default::default(),
                    targets: &[Some(target)],
                }),
                primitive: Default::default(),
                depth_stencil: None,
                multisample: Default::default(),
                multiview_mask: None,
                cache: None,
            });
            self.pipeline = Some(pipeline);
            self.pipeline_format = Some(format);
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    use wgpu::{
        Backends, BufferDescriptor, BufferUsages as Bu, DeviceDescriptor, ErrorFilter, Instance,
        InstanceDescriptor, MapMode, PollType, RequestAdapterOptions, TexelCopyBufferInfo,
        TexelCopyBufferLayout, Texture,
    };

    fn req_dev() -> (Device, Queue) {
        let mut d = InstanceDescriptor::new_without_display_handle();
        d.backends = Backends::VULKAN | Backends::METAL | Backends::DX12;
        let i = Instance::new(d);
        let rq = |fb| {
            pollster::block_on(i.request_adapter(&RequestAdapterOptions {
                force_fallback_adapter: fb,
                ..Default::default()
            }))
        };
        let fb = !cfg!(target_os = "macos");
        let a = rq(fb).or_else(|_| rq(!fb)).unwrap();
        pollster::block_on(a.request_device(&DeviceDescriptor {
            required_limits: crate::required_limits(&a.limits()),
            ..Default::default()
        }))
        .unwrap()
    }

    pub(crate) fn mk_tex(
        dev: &Device,
        format: F,
        width: u32,
        height: u32,
    ) -> (Texture, TextureView) {
        let size = Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        };
        let desc = TextureDescriptor {
            label: None,
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: Dim::D2,
            format,
            usage: Tu::RENDER_ATTACHMENT | Tu::COPY_SRC,
            view_formats: &[],
            texture_binding_view_dimension: None,
        };
        let t = dev.create_texture(&desc);
        let v = t.create_view(&Default::default());
        (t, v)
    }

    fn readback(dev: &Device, q: &Queue, tex: &Texture, w: u32, h: u32) -> Vec<u8> {
        let bpr = (w * 4).div_ceil(256) * 256;
        let b = dev.create_buffer(&BufferDescriptor {
            label: None,
            size: u64::from(bpr) * u64::from(h),
            usage: Bu::COPY_DST | Bu::MAP_READ,
            mapped_at_creation: false,
        });
        let mut enc = dev.create_command_encoder(&Default::default());
        let l = TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(bpr),
            rows_per_image: Some(h),
        };
        let sz = Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        };
        enc.copy_texture_to_buffer(
            tex.as_image_copy(),
            TexelCopyBufferInfo {
                buffer: &b,
                layout: l,
            },
            sz,
        );
        q.submit([enc.finish()]);
        let (sl, (tx, rx)) = (b.slice(..), std::sync::mpsc::channel());
        sl.map_async(MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        let _ = dev.poll(PollType::wait_indefinitely());
        rx.recv().unwrap().unwrap();
        let data = sl.get_mapped_range().unwrap();
        let out = (0..h as usize)
            .flat_map(|y| data[y * bpr as usize..][..(w * 4) as usize].iter().copied())
            .collect();
        drop(data);
        b.unmap();
        out
    }

    #[test]
    fn validate_and_resolve_scene_scale() {
        for bad in [
            0.0,
            -0.0,
            -1e-6,
            -0.5,
            1.0 + f32::EPSILON,
            1.5,
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
        ] {
            assert_eq!(validate_scene_scale(bad).unwrap_err().code, "E-USAGE");
        }
        for ok in [
            f32::MIN_POSITIVE,
            f32::from_bits(1),
            0.25,
            640.0 / 1440.0,
            0.5,
            0.9999,
            1.0,
        ] {
            assert_eq!(validate_scene_scale(ok).unwrap(), ok);
        }
        let rs = resolve_scene_size;
        assert_eq!(
            (rs(0, 0, 0.5), rs(0, 810, 0.5), rs(1440, 0, 0.5)),
            ((0, 0), (0, 0), (0, 0))
        );
        assert_eq!(
            (rs(1440, 810, 1.0), rs(1440, 810, 640.0 / 1440.0)),
            ((1440, 810), (640, 360))
        );
        assert_eq!(
            (rs(1441, 811, 0.5), rs(1441, 811, 640.0 / 1440.0)),
            ((721, 406), (640, 360))
        );
        assert_eq!(
            (rs(1, 1, 0.25), rs(1, 1, f32::MIN_POSITIVE)),
            ((1, 1), (1, 1))
        );
        assert_eq!(
            (rs(1440, 810, 0.9999), rs(4096, 2160, 0.9999)),
            ((1440, 810), (4096, 2160))
        );
        assert_eq!(
            (rs(4096, 4096, 0.5), rs(1000, 10, 0.99)),
            ((2048, 2048), (990, 10))
        );
        assert_eq!(
            (rs(160, 90, 0.999), rs(1000, 100, 0.999)),
            ((160, 90), (999, 100))
        );
    }

    #[test]
    fn blitter_caches_resizes_drops_validates_and_preserves_quadrants() {
        let (dev, q) = req_dev();
        let (rgba, bgra, cap) = (
            F::Rgba8UnormSrgb,
            F::Bgra8UnormSrgb,
            crate::session::MAX_SURFACE_DIMENSION,
        );
        let mut bl = SceneBlitter::new();
        bl.drop_target();
        assert!(bl.target_size().is_none() && !bl.has_shared_objects());
        for fmt in [rgba, bgra, F::Rgba8Unorm, F::Bgra8Unorm] {
            let is_bgra = matches!(fmt, F::Bgra8UnormSrgb | F::Bgra8Unorm);
            let enc = |c: [u8; 4]| if is_bgra { [c[2], c[1], c[0], c[3]] } else { c };
            let exp = [
                [255, 0, 0, 255],
                [0, 255, 0, 255],
                [0, 0, 255, 255],
                [255, 255, 0, 255],
            ];
            let [r, g, b, y] = exp.map(enc);
            let img: Vec<u8> = [r, r, g, g, r, r, g, g, b, b, y, y, b, b, y, y]
                .into_iter()
                .flatten()
                .collect();
            let sv = bl.prepare_target(&dev, fmt, 4, 4).unwrap();
            let l = TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(16),
                rows_per_image: Some(4),
            };
            let sz = Extent3d {
                width: 4,
                height: 4,
                depth_or_array_layers: 1,
            };
            q.write_texture(sv.texture().as_image_copy(), &img, l, sz);
            let (dt, dv) = mk_tex(&dev, fmt, 8, 8);
            validate_blit_target(&dev, &dv, fmt, 8, 8).unwrap();
            bl.blit(&dev, &q, &dv, fmt).unwrap();
            let px = readback(&dev, &q, &dt, 8, 8);
            let at = |x: usize, y: usize| enc(px[(y * 8 + x) * 4..][..4].try_into().unwrap());
            assert_eq!([at(0, 0), at(7, 0), at(0, 7), at(7, 7)], exp, "{fmt:?}");
        }
        assert!(bl.prepare_target(&dev, rgba, 64, 36).is_ok());
        assert_eq!(bl.target_size(), Some((64, 36)));
        let ((_dt, dv), (odev, _)) = (mk_tex(&dev, rgba, 128, 72), req_dev());
        assert!(bl.blit(&dev, &q, &dv, rgba).is_ok());
        assert!(bl.prepare_target(&dev, rgba, 96, 54).is_ok());
        assert_eq!(bl.target_size(), Some((96, 54)));
        let (_ot, ov) = mk_tex(&odev, rgba, 128, 72);
        let vb = |v, f, w, h| validate_blit_target(&dev, v, f, w, h).unwrap_err().code;
        assert_eq!(vb(&dv, rgba, 0, 72), "E-RENDER");
        assert_eq!(vb(&dv, rgba, cap + 1, 72), "E-RENDER");
        assert_eq!(vb(&dv, bgra, 128, 72), "E-RENDER");
        assert_eq!(vb(&dv, rgba, 64, 72), "E-RENDER");
        assert_eq!(vb(&ov, rgba, 128, 72), "E-RENDER");
        let (dead_t, dead_v) = mk_tex(&dev, rgba, 128, 72);
        dead_t.destroy();
        let scope = dev.push_error_scope(ErrorFilter::Validation);
        let err = bl.blit(&dev, &q, &dead_v, rgba).unwrap_err();
        assert!(err.code == "E-RENDER" && err.message.contains("scene scale blit"));
        let _ = pollster::block_on(scope.pop());
        bl.drop_target();
        assert!(bl.target_size().is_none());
        assert_eq!(bl.blit(&dev, &q, &dv, rgba).unwrap_err().code, "E-RENDER");
        if dev.limits().max_texture_dimension_2d > cap {
            let ((_bt, bv), mut obl) = (mk_tex(&dev, rgba, cap + 1, 16), SceneBlitter::new());
            for s in [0.9_f32, 0.5_f32] {
                let (sw, sh) = resolve_scene_size(cap + 1, 16, s);
                let res = validate_blit_target(&dev, &bv, rgba, cap + 1, 16)
                    .and_then(|()| obl.prepare_target(&dev, rgba, sw, sh).map(|_| ()));
                assert!(sw < cap + 1 && sh <= 16 && res.unwrap_err().code == "E-RENDER");
                assert!(obl.target_size().is_none() && !obl.has_shared_objects());
            }
        }
    }
}
