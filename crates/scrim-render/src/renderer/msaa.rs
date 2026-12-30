//! Opt-in stateless 4× hardware MSAA target management, capability probing, and
//! fullscreen `Depth32Float` min-resolve pass (Issue #156).
//!
//! Zero allocations or pipelines are created when `PostFxConfig::msaa_samples == 1`,
//! and 4× color/depth VRAM targets are released immediately when a renderer reverts
//! from `4` back to `1` while keeping compiled MSAA pipelines cached for stall-free
//! re-enabling.

/// Standard `wgpu::MultisampleState` for a `1` or `4` sample render pipeline.
///
/// Always keeps `alpha_to_coverage_enabled: false` (`alpha_cutoff` cutouts receive
/// standard crisp alpha-testing rather than coverage dithering).
#[inline]
pub(super) const fn multisample_state(sample_count: u32) -> wgpu::MultisampleState {
    wgpu::MultisampleState {
        count: sample_count,
        mask: !0,
        alpha_to_coverage_enabled: false,
    }
}

/// Lazily initialized 4× MSAA SDR scene pipelines (created only when `!use_hdr && msaa_active`).
pub(super) struct MsaaSdrPipelines {
    pub(super) sky_pipeline: wgpu::RenderPipeline,
    pub(super) opaque_pipeline: wgpu::RenderPipeline,
    pub(super) translucent_pipeline: wgpu::RenderPipeline,
    pub(super) transparent_translucent_pipeline: Option<wgpu::RenderPipeline>,
}

/// Lazily initialized 4× MSAA HDR scene pipelines (created only when `use_hdr && msaa_active`).
pub(super) struct MsaaHdrPipelines {
    pub(super) sky_pipeline: wgpu::RenderPipeline,
    pub(super) opaque_pipeline: wgpu::RenderPipeline,
    pub(super) translucent_pipeline: wgpu::RenderPipeline,
}

/// Capability probe for opt-in 4× hardware MSAA on HDR (`Rgba16Float`) and SDR targets.
#[derive(Clone, Copy, Debug)]
pub(super) struct MsaaCaps {
    pub(super) hdr_supported: bool,
    pub(super) hdr_reason: &'static str,
    pub(super) sdr_supported: bool,
    pub(super) sdr_reason: &'static str,
}

impl MsaaCaps {
    /// Returns `true` when 4× MSAA format/limit capabilities are met for the requested path
    /// (HDR callers must also verify `HdrCaps::supported`).
    #[inline]
    pub(super) const fn supported(self, hdr_pipeline: bool) -> bool {
        if hdr_pipeline {
            self.hdr_supported
        } else {
            self.sdr_supported
        }
    }

    /// Returns the format/limit fallback reason for the requested path, or `None` when supported.
    #[inline]
    pub(super) const fn fallback_reason(self, hdr_pipeline: bool) -> Option<&'static str> {
        if hdr_pipeline {
            if self.hdr_supported {
                None
            } else {
                Some(self.hdr_reason)
            }
        } else if self.sdr_supported {
            None
        } else {
            Some(self.sdr_reason)
        }
    }

    /// Probes 4× MSAA capabilities from both adapter format features and guaranteed WebGPU
    /// features (used by [`super::Renderer::new`]).
    pub(super) fn from_adapter_and_device(
        adapter: &wgpu::Adapter,
        device: &wgpu::Device,
        target_format: wgpu::TextureFormat,
    ) -> Self {
        let base = Self::from_device(device, target_format);
        let hdr_f = adapter.get_texture_format_features(wgpu::TextureFormat::Rgba16Float);
        let depth_f = adapter.get_texture_format_features(wgpu::TextureFormat::Depth32Float);
        let target_f = adapter.get_texture_format_features(target_format);
        let adapter_caps = Self::evaluate(device.limits(), hdr_f, depth_f, target_f);
        Self {
            hdr_supported: base.hdr_supported && adapter_caps.hdr_supported,
            hdr_reason: if !base.hdr_supported {
                base.hdr_reason
            } else {
                adapter_caps.hdr_reason
            },
            sdr_supported: base.sdr_supported && adapter_caps.sdr_supported,
            sdr_reason: if !base.sdr_supported {
                base.sdr_reason
            } else {
                adapter_caps.sdr_reason
            },
        }
    }

    /// Probes 4× MSAA capabilities from device limits and WebGPU guaranteed format features
    /// (used by [`super::Renderer::from_device`], where the host owns the adapter).
    pub(super) fn from_device(device: &wgpu::Device, target_format: wgpu::TextureFormat) -> Self {
        let features = device.features();
        let hdr_f = wgpu::TextureFormat::Rgba16Float.guaranteed_format_features(features);
        let depth_f = wgpu::TextureFormat::Depth32Float.guaranteed_format_features(features);
        let target_f = target_format.guaranteed_format_features(features);
        Self::evaluate(device.limits(), hdr_f, depth_f, target_f)
    }

    fn evaluate(
        limits: wgpu::Limits,
        hdr_f: wgpu::TextureFormatFeatures,
        depth_f: wgpu::TextureFormatFeatures,
        target_f: wgpu::TextureFormatFeatures,
    ) -> Self {
        let depth_need =
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING;
        let depth_ok = depth_f.flags.sample_count_supported(4)
            && depth_f.allowed_usages.contains(depth_need)
            && limits.max_sampled_textures_per_shader_stage >= 1;

        let (hdr_supported, hdr_reason) = if limits.max_color_attachments < 1
            || limits.max_color_attachment_bytes_per_sample < 8
        {
            (
                false,
                "device color attachment limits cannot host a 4x MSAA Rgba16Float target",
            )
        } else if !depth_ok {
            (
                false,
                "Depth32Float lacks 4x MSAA or TEXTURE_BINDING support for depth resolve",
            )
        } else if !hdr_f.flags.sample_count_supported(4)
            || !hdr_f
                .flags
                .contains(wgpu::TextureFormatFeatureFlags::MULTISAMPLE_RESOLVE)
            || !hdr_f
                .allowed_usages
                .contains(wgpu::TextureUsages::RENDER_ATTACHMENT)
        {
            (
                false,
                "Rgba16Float lacks 4x MSAA or MULTISAMPLE_RESOLVE support",
            )
        } else {
            (true, "")
        };

        let (sdr_supported, sdr_reason) = if limits.max_color_attachments < 1
            || limits.max_color_attachment_bytes_per_sample < 4
        {
            (
                false,
                "device color attachment limits cannot host a 4x MSAA render target",
            )
        } else if !depth_ok {
            // Conservatively require `Depth32Float` `TEXTURE_BINDING` for SDR 4x as well so
            // toggling `occluded_highlight` on the same renderer never fails depth resolve.
            (
                false,
                "Depth32Float lacks 4x MSAA or TEXTURE_BINDING support for depth resolve",
            )
        } else if !target_f.flags.sample_count_supported(4)
            || !target_f
                .flags
                .contains(wgpu::TextureFormatFeatureFlags::MULTISAMPLE_RESOLVE)
            || !target_f
                .allowed_usages
                .contains(wgpu::TextureUsages::RENDER_ATTACHMENT)
        {
            (
                false,
                "render target format lacks 4x MSAA or MULTISAMPLE_RESOLVE support",
            )
        } else {
            (true, "")
        };

        Self {
            hdr_supported,
            hdr_reason,
            sdr_supported,
            sdr_reason,
        }
    }
}

/// Creates a 4× multisampled `Depth32Float` target usable as both render attachment and
/// `texture_depth_multisampled_2d` input to the min-depth resolve pass.
pub(super) fn make_msaa4_depth_view(
    device: &wgpu::Device,
    label: &str,
    width: u32,
    height: u32,
) -> wgpu::TextureView {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 4,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Depth32Float,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    tex.create_view(&wgpu::TextureViewDescriptor::default())
}

/// Lazily initialized 4× MSAA render targets and fullscreen min-depth resolve pipeline.
///
/// The resolve pipeline stays resident across `4× -> 1× -> 4×` toggles so re-enabling
/// incurs zero shader/pipeline compilation, while full-resolution color/depth attachments
/// are released immediately when `msaa_samples` reverts to `1`.
pub(super) struct MsaaState {
    depth_resolve_bgl: wgpu::BindGroupLayout,
    depth_resolve_pipeline: wgpu::RenderPipeline,
    color: Option<(u32, u32, wgpu::TextureFormat, wgpu::TextureView)>,
    depth: Option<(u32, u32, wgpu::TextureView)>,
    scene_depth_resolve_bg: Option<wgpu::BindGroup>,
}

impl MsaaState {
    /// Compiles the fullscreen 4× min-depth resolve pipeline once (allocates zero targets).
    pub(super) fn new(device: &wgpu::Device) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("scrim-msaa-depth-resolve-shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../depth_resolve.wgsl").into()),
        });
        let depth_resolve_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("scrim-msaa-depth-resolve-bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Depth,
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: true,
                },
                count: None,
            }],
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("scrim-msaa-depth-resolve-layout"),
            bind_group_layouts: &[Some(&depth_resolve_bgl)],
            immediate_size: 0,
        });
        let depth_resolve_pipeline =
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("scrim-msaa-depth-resolve-pipeline"),
                layout: Some(&pl),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_resolve_depth"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    buffers: &[],
                },
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    front_face: wgpu::FrontFace::Ccw,
                    cull_mode: None,
                    ..wgpu::PrimitiveState::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: wgpu::TextureFormat::Depth32Float,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(wgpu::CompareFunction::Always),
                    stencil: wgpu::StencilState::default(),
                    bias: wgpu::DepthBiasState::default(),
                }),
                multisample: wgpu::MultisampleState::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fs_resolve_depth"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    targets: &[],
                }),
                multiview_mask: None,
                cache: None,
            });
        Self {
            depth_resolve_bgl,
            depth_resolve_pipeline,
            color: None,
            depth: None,
            scene_depth_resolve_bg: None,
        }
    }

    /// Allocates or resizes the 4× color and depth attachments for `(width, height, color_format)`.
    /// Returns `true` iff any target was allocated or recreated.
    pub(super) fn ensure_targets(
        &mut self,
        device: &wgpu::Device,
        width: u32,
        height: u32,
        color_format: wgpu::TextureFormat,
    ) -> bool {
        let mut resized = false;
        let color_matches = self
            .color
            .as_ref()
            .is_some_and(|(w, h, fmt, _)| *w == width && *h == height && *fmt == color_format);
        if !color_matches {
            let tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("scrim-msaa4-color"),
                size: wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 4,
                dimension: wgpu::TextureDimension::D2,
                format: color_format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
                texture_binding_view_dimension: None,
            });
            let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
            self.color = Some((width, height, color_format, view));
            resized = true;
        }

        let depth_matches = self
            .depth
            .as_ref()
            .is_some_and(|(w, h, _)| *w == width && *h == height);
        if !depth_matches {
            let view = make_msaa4_depth_view(device, "scrim-msaa4-depth", width, height);
            let bg = self.create_depth_resolve_bg(device, "scrim-msaa-depth-resolve-bg", &view);
            self.depth = Some((width, height, view));
            self.scene_depth_resolve_bg = Some(bg);
            resized = true;
        }
        resized
    }

    /// Releases full-resolution 4× color/depth attachments when reverting to `1×`, while
    /// keeping the compiled depth-resolve pipeline cached. Returns `true` iff VRAM was freed.
    pub(super) fn release_targets(&mut self) -> bool {
        let had_any =
            self.color.is_some() || self.depth.is_some() || self.scene_depth_resolve_bg.is_some();
        self.color = None;
        self.depth = None;
        self.scene_depth_resolve_bg = None;
        had_any
    }

    #[cfg(test)]
    pub(super) fn has_targets(&self) -> bool {
        self.color.is_some() || self.depth.is_some() || self.scene_depth_resolve_bg.is_some()
    }

    /// Creates a resolve bind group targeting any 4× `Depth32Float` view (used by both the
    /// main scene depth target and `Highlight`'s 4× selected silhouette depth target).
    pub(super) fn create_depth_resolve_bg(
        &self,
        device: &wgpu::Device,
        label: &str,
        depth_msaa_view: &wgpu::TextureView,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(label),
            layout: &self.depth_resolve_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(depth_msaa_view),
            }],
        })
    }

    #[inline]
    pub(super) fn color_view(&self) -> &wgpu::TextureView {
        &self
            .color
            .as_ref()
            .expect("msaa color target initialized")
            .3
    }

    #[inline]
    pub(super) fn depth_view(&self) -> &wgpu::TextureView {
        &self
            .depth
            .as_ref()
            .expect("msaa depth target initialized")
            .2
    }

    pub(super) fn encode_scene_depth_resolve(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        dest_depth_view: &wgpu::TextureView,
        label_passes: bool,
        timestamp_writes: Option<wgpu::RenderPassTimestampWrites<'_>>,
    ) {
        let bg = self
            .scene_depth_resolve_bg
            .as_ref()
            .expect("scene depth resolve bind group initialized");
        self.encode_depth_resolve_bg(
            encoder,
            bg,
            dest_depth_view,
            label_passes,
            "scrim-msaa-depth-resolve",
            timestamp_writes,
        );
    }

    pub(super) fn encode_depth_resolve_bg(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        src_resolve_bg: &wgpu::BindGroup,
        dest_depth_view: &wgpu::TextureView,
        label_passes: bool,
        pass_label: &str,
        timestamp_writes: Option<wgpu::RenderPassTimestampWrites<'_>>,
    ) {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: label_passes.then_some(pass_label),
            color_attachments: &[],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: dest_depth_view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(1.0),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes,
            ..Default::default()
        });
        pass.set_pipeline(&self.depth_resolve_pipeline);
        pass.set_bind_group(0, src_resolve_bg, &[]);
        pass.draw(0..3, 0..1);
    }
}
