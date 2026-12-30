//! Opt-in linear HDR (`Rgba16Float`) + sampleable `Depth32Float` + unified post-FX
//! pipeline (`bloom` pyramid, reconstructed `depth_fog`, `outline`, `exposure`, and
//! `Aces` / `Reinhard` / `AgX` tone mapping) shared by `render()`, `render_to_view()`,
//! and `MultiviewCapture`.
use super::*;
use crate::ir::{PostFxConfig, TonemapMode};
use crate::mesh::Vertex;
use bytemuck::{Pod, Zeroable};

/// Capability probe for the opt-in linear HDR + sampleable depth path.
#[derive(Clone, Copy, Debug)]
pub(super) struct HdrCaps {
    pub(super) supported: bool,
    pub(super) filterable_hdr: bool,
    pub(super) copy_src_hdr: bool,
    pub(super) copy_src_depth: bool,
    pub(super) reason: &'static str,
}

impl HdrCaps {
    /// Returns `true` when both the linear HDR scene color target and `Depth32Float`
    /// scene depth target support snapshot copies for depth-aware screen-space refraction.
    #[inline]
    pub(super) fn refraction_supported(self) -> bool {
        self.supported && self.copy_src_hdr && self.copy_src_depth
    }

    /// Probes capabilities from both adapter format features and guaranteed WebGPU
    /// features (used by [`Renderer::new`]).
    pub(super) fn from_adapter_and_device(adapter: &wgpu::Adapter, device: &wgpu::Device) -> Self {
        let base = Self::from_device(device);
        if !base.supported {
            return base;
        }
        let hdr_f = adapter.get_texture_format_features(wgpu::TextureFormat::Rgba16Float);
        let depth_f = adapter.get_texture_format_features(wgpu::TextureFormat::Depth32Float);
        let adapter_caps = Self::evaluate(hdr_f, depth_f);
        if !adapter_caps.supported {
            return adapter_caps;
        }
        Self {
            supported: true,
            filterable_hdr: base.filterable_hdr && adapter_caps.filterable_hdr,
            copy_src_hdr: base.copy_src_hdr && adapter_caps.copy_src_hdr,
            copy_src_depth: base.copy_src_depth && adapter_caps.copy_src_depth,
            reason: "",
        }
    }

    /// Probes capabilities from device limits and guaranteed format features
    /// (used by [`Renderer::from_device`], where the adapter is owned by the host).
    pub(super) fn from_device(device: &wgpu::Device) -> Self {
        let limits = device.limits();
        if limits.max_color_attachments < 1 || limits.max_color_attachment_bytes_per_sample < 8 {
            return Self {
                supported: false,
                filterable_hdr: false,
                copy_src_hdr: false,
                copy_src_depth: false,
                reason: "device color attachment limits cannot host an Rgba16Float (8 B/sample) target",
            };
        }
        if limits.max_bind_groups < 3
            || limits.max_sampled_textures_per_shader_stage < 5
            || limits.max_samplers_per_shader_stage < 2
        {
            return Self {
                supported: false,
                filterable_hdr: false,
                copy_src_hdr: false,
                copy_src_depth: false,
                reason: "device bind-group, texture, or sampler limits are insufficient for HDR composite",
            };
        }
        let features = device.features();
        let hdr_f = wgpu::TextureFormat::Rgba16Float.guaranteed_format_features(features);
        let depth_f = wgpu::TextureFormat::Depth32Float.guaranteed_format_features(features);
        Self::evaluate(hdr_f, depth_f)
    }

    fn evaluate(hdr_f: wgpu::TextureFormatFeatures, depth_f: wgpu::TextureFormatFeatures) -> Self {
        let hdr_need = wgpu::TextureUsages::RENDER_ATTACHMENT
            | wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_DST;
        let depth_need =
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING;
        if !hdr_f.allowed_usages.contains(hdr_need)
            || !hdr_f
                .flags
                .contains(wgpu::TextureFormatFeatureFlags::BLENDABLE)
        {
            return Self {
                supported: false,
                filterable_hdr: false,
                copy_src_hdr: false,
                copy_src_depth: false,
                reason: "Rgba16Float lacks RENDER_ATTACHMENT, TEXTURE_BINDING, COPY_DST, or BLENDABLE support",
            };
        }
        if !depth_f.allowed_usages.contains(depth_need) {
            return Self {
                supported: false,
                filterable_hdr: false,
                copy_src_hdr: false,
                copy_src_depth: false,
                reason: "Depth32Float lacks RENDER_ATTACHMENT or TEXTURE_BINDING support",
            };
        }
        let filterable_hdr = hdr_f
            .flags
            .contains(wgpu::TextureFormatFeatureFlags::FILTERABLE);
        let copy_src_hdr = hdr_f.allowed_usages.contains(wgpu::TextureUsages::COPY_SRC);
        let copy_src_depth = depth_f
            .allowed_usages
            .contains(wgpu::TextureUsages::COPY_SRC | wgpu::TextureUsages::COPY_DST);
        Self {
            supported: true,
            filterable_hdr,
            copy_src_hdr,
            copy_src_depth,
            reason: "",
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct LocalFogVolumeGpu {
    center_density: [f32; 4],
    radii_falloff: [f32; 4],
    color_pad: [f32; 4],
}
const _: () = assert!(size_of::<LocalFogVolumeGpu>() == 48);

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(super) struct PostFxUniformsGpu {
    cam_right: [f32; 4],
    cam_up: [f32; 4],
    cam_fwd: [f32; 4],
    fog_color_density: [f32; 4],
    outline_color_strength: [f32; 4],
    params0: [f32; 4],
    params1: [f32; 4],
    flags: [f32; 4],
    ao_params: [f32; 4],
    ssgi_params: [f32; 4],
    dof_params: [f32; 4],
    aa_params: [f32; 4],
    tint_key: [f32; 4],
    camera_pos_fog_max: [f32; 4],
    light_view_proj: [[f32; 4]; 4],
    sun_dir_shafts: [f32; 4],
    sun_color_intensity: [f32; 4],
    shaft_params: [f32; 4],
    vol_meta: [f32; 4],
    fog_volumes: [LocalFogVolumeGpu; crate::ir::MAX_LOCAL_FOG_VOLUMES],
}
const _: () = assert!(size_of::<PostFxUniformsGpu>() == 736);

/// Outcome of [`HdrState::ensure_targets`].
#[derive(Clone, Copy, Debug)]
pub(super) struct HdrTargetChange {
    pub(super) targets_changed: bool,
    pub(super) refraction_cleared: bool,
}

/// Lazily initialized HDR render targets, bloom pyramid, and post-FX pipelines.
pub(super) struct HdrState {
    pub(super) hdr_sky_pipeline: wgpu::RenderPipeline,
    pub(super) hdr_opaque_pipeline: wgpu::RenderPipeline,
    pub(super) hdr_translucent_pipeline: wgpu::RenderPipeline,
    pub(super) msaa_pipelines: Option<super::msaa::MsaaHdrPipelines>,
    bloom_bgl: wgpu::BindGroupLayout,
    ssgi_bgl: wgpu::BindGroupLayout,
    composite_bgl: wgpu::BindGroupLayout,
    sun_shadow_read_bgl: wgpu::BindGroupLayout,
    sun_shadow_bg: wgpu::BindGroup,
    bloom_extract_pipeline: wgpu::RenderPipeline,
    bloom_downsample_pipeline: wgpu::RenderPipeline,
    bloom_upsample_pipeline: wgpu::RenderPipeline,
    ssgi_gather_pipeline: wgpu::RenderPipeline,
    composite_pipeline: wgpu::RenderPipeline,
    composite_ssgi_pipeline: wgpu::RenderPipeline,
    sampler: wgpu::Sampler,
    uniform_buf: wgpu::Buffer,
    black_fallback: wgpu::TextureView,
    width: u32,
    height: u32,
    copy_src_hdr: bool,
    copy_src_depth: bool,
    pub(super) scene_hdr_view: wgpu::TextureView,
    pub(super) scene_depth_view: wgpu::TextureView,
    pub(super) refraction_color_view: Option<wgpu::TextureView>,
    pub(super) refraction_depth_view: Option<wgpu::TextureView>,
    bloom_mips: Vec<wgpu::TextureView>,
    bloom_requested_levels: u8,
    ssgi_view: Option<wgpu::TextureView>,
}

impl HdrState {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene_shader: &wgpu::ShaderModule,
        frame_bgl: &wgpu::BindGroupLayout,
        shadow_bgl: &wgpu::BindGroupLayout,
        material_bgl: &wgpu::BindGroupLayout,
        shadow_view: &wgpu::TextureView,
        shadow_sampler: &wgpu::Sampler,
        target_format: wgpu::TextureFormat,
        caps: HdrCaps,
        width: u32,
        height: u32,
    ) -> Self {
        let filterable_hdr = caps.filterable_hdr;
        let hdr_format = wgpu::TextureFormat::Rgba16Float;
        let (hdr_sky_pipeline, hdr_opaque_pipeline, hdr_translucent_pipeline) =
            create_hdr_scene_pipelines(
                device,
                scene_shader,
                frame_bgl,
                shadow_bgl,
                material_bgl,
                1,
            );

        let post_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("scrim-post-fx-shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../post_fx.wgsl").into()),
        });

        let sample_type = wgpu::TextureSampleType::Float {
            filterable: filterable_hdr,
        };
        let sampler_binding = if filterable_hdr {
            wgpu::SamplerBindingType::Filtering
        } else {
            wgpu::SamplerBindingType::NonFiltering
        };
        let filter_mode = if filterable_hdr {
            wgpu::FilterMode::Linear
        } else {
            wgpu::FilterMode::Nearest
        };

        let uniform_entry = wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let sampler_entry = wgpu::BindGroupLayoutEntry {
            binding: 4,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Sampler(sampler_binding),
            count: None,
        };

        let bloom_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("scrim-bloom-bgl"),
            entries: &[
                uniform_entry,
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                sampler_entry,
            ],
        });

        let ssgi_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("scrim-ssgi-bgl"),
            entries: &[
                uniform_entry,
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });

        let composite_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("scrim-composite-bgl"),
            entries: &[
                uniform_entry,
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                sampler_entry,
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });

        let sun_shadow_read_bgl =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("scrim-post-sun-shadow-bgl"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Depth,
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
                        count: None,
                    },
                ],
            });
        let sun_shadow_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("scrim-post-sun-shadow-bg"),
            layout: &sun_shadow_read_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(shadow_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(shadow_sampler),
                },
            ],
        });

        let bloom_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("scrim-bloom-layout"),
            bind_group_layouts: &[Some(&bloom_bgl)],
            immediate_size: 0,
        });
        let ssgi_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("scrim-ssgi-layout"),
            bind_group_layouts: &[Some(&ssgi_bgl)],
            immediate_size: 0,
        });
        let composite_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("scrim-composite-layout"),
            bind_group_layouts: &[Some(&composite_bgl), Some(&sun_shadow_read_bgl)],
            immediate_size: 0,
        });

        let make_fullscreen_pipeline =
            |label: &str,
             layout: &wgpu::PipelineLayout,
             entry_point: &str,
             format: wgpu::TextureFormat,
             blend: wgpu::BlendState| {
                device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some(label),
                    layout: Some(layout),
                    vertex: wgpu::VertexState {
                        module: &post_shader,
                        entry_point: Some("vs_fullscreen"),
                        compilation_options: wgpu::PipelineCompilationOptions::default(),
                        buffers: &[],
                    },
                    primitive: wgpu::PrimitiveState {
                        topology: wgpu::PrimitiveTopology::TriangleList,
                        front_face: wgpu::FrontFace::Ccw,
                        cull_mode: None,
                        ..wgpu::PrimitiveState::default()
                    },
                    depth_stencil: None,
                    multisample: wgpu::MultisampleState::default(),
                    fragment: Some(wgpu::FragmentState {
                        module: &post_shader,
                        entry_point: Some(entry_point),
                        compilation_options: wgpu::PipelineCompilationOptions::default(),
                        targets: &[Some(wgpu::ColorTargetState {
                            format,
                            blend: Some(blend),
                            write_mask: wgpu::ColorWrites::ALL,
                        })],
                    }),
                    multiview_mask: None,
                    cache: None,
                })
            };

        let bloom_extract_pipeline = make_fullscreen_pipeline(
            "scrim-bloom-extract",
            &bloom_pl,
            "fs_bloom_extract",
            hdr_format,
            wgpu::BlendState::REPLACE,
        );
        let bloom_downsample_pipeline = make_fullscreen_pipeline(
            "scrim-bloom-downsample",
            &bloom_pl,
            "fs_bloom_downsample",
            hdr_format,
            wgpu::BlendState::REPLACE,
        );
        let additive_blend = wgpu::BlendState {
            color: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::One,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::Add,
            },
            alpha: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::Zero,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::Add,
            },
        };
        let bloom_upsample_pipeline = make_fullscreen_pipeline(
            "scrim-bloom-upsample",
            &bloom_pl,
            "fs_bloom_upsample",
            hdr_format,
            additive_blend,
        );
        let ssgi_gather_pipeline = make_fullscreen_pipeline(
            "scrim-ssgi-gather",
            &ssgi_pl,
            "fs_ssgi_gather",
            hdr_format,
            wgpu::BlendState::REPLACE,
        );
        let composite_pipeline = make_fullscreen_pipeline(
            "scrim-post-composite",
            &composite_pl,
            "fs_composite",
            target_format,
            wgpu::BlendState::REPLACE,
        );
        let composite_ssgi_pipeline = make_fullscreen_pipeline(
            "scrim-post-composite-ssgi",
            &composite_pl,
            "fs_composite_ssgi",
            target_format,
            wgpu::BlendState::REPLACE,
        );

        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("scrim-post-fx-sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: filter_mode,
            min_filter: filter_mode,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            ..Default::default()
        });
        let uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("scrim-post-fx-uniforms"),
            size: size_of::<PostFxUniformsGpu>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let black_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("scrim-post-fx-black-fallback"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: hdr_format,
            usage: wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        queue.write_texture(
            black_tex.as_image_copy(),
            &[0u8; 8],
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(8),
                rows_per_image: Some(1),
            },
            wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
        );
        let black_fallback = black_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let scene_hdr_view =
            make_hdr_target_with_copy(device, width, height, "scrim-scene-hdr", caps.copy_src_hdr);
        let scene_depth_view =
            make_sampleable_depth_with_copy(device, width, height, caps.copy_src_depth);

        Self {
            hdr_sky_pipeline,
            hdr_opaque_pipeline,
            hdr_translucent_pipeline,
            msaa_pipelines: None,
            bloom_bgl,
            ssgi_bgl,
            composite_bgl,
            sun_shadow_read_bgl,
            sun_shadow_bg,
            bloom_extract_pipeline,
            bloom_downsample_pipeline,
            bloom_upsample_pipeline,
            ssgi_gather_pipeline,
            composite_pipeline,
            composite_ssgi_pipeline,
            sampler,
            uniform_buf,
            black_fallback,
            width,
            height,
            copy_src_hdr: caps.copy_src_hdr,
            copy_src_depth: caps.copy_src_depth,
            scene_hdr_view,
            scene_depth_view,
            refraction_color_view: None,
            refraction_depth_view: None,
            bloom_mips: Vec::new(),
            bloom_requested_levels: 0,
            ssgi_view: None,
        }
    }

    /// Lazily compiles the 4× MSAA HDR scene pipelines (returns `true` iff newly compiled).
    pub(super) fn ensure_msaa_pipelines(
        &mut self,
        device: &wgpu::Device,
        scene_shader: &wgpu::ShaderModule,
        frame_bgl: &wgpu::BindGroupLayout,
        shadow_bgl: &wgpu::BindGroupLayout,
        material_bgl: &wgpu::BindGroupLayout,
    ) -> bool {
        if self.msaa_pipelines.is_some() {
            return false;
        }
        let (sky_pipeline, opaque_pipeline, translucent_pipeline) = create_hdr_scene_pipelines(
            device,
            scene_shader,
            frame_bgl,
            shadow_bgl,
            material_bgl,
            4,
        );
        self.msaa_pipelines = Some(super::msaa::MsaaHdrPipelines {
            sky_pipeline,
            opaque_pipeline,
            translucent_pipeline,
        });
        true
    }

    pub(super) fn rebuild_sun_shadow_bg(
        &mut self,
        device: &wgpu::Device,
        shadow_view: &wgpu::TextureView,
        shadow_sampler: &wgpu::Sampler,
    ) {
        self.sun_shadow_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("scrim-post-sun-shadow-bg"),
            layout: &self.sun_shadow_read_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(shadow_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(shadow_sampler),
                },
            ],
        });
    }

    /// Resizes HDR scene/post-FX targets when dimensions or PostFx settings change.
    /// Reports whether any GPU target was allocated/resized and whether previously
    /// allocated refraction snapshot targets were cleared by a resize.
    pub(super) fn ensure_targets(
        &mut self,
        device: &wgpu::Device,
        width: u32,
        height: u32,
        post_fx: &PostFxConfig,
    ) -> HdrTargetChange {
        let mut targets_changed = false;
        let mut refraction_cleared = false;
        let size_changed = self.width != width || self.height != height;
        if size_changed {
            targets_changed = true;
            self.width = width;
            self.height = height;
            self.scene_hdr_view = make_hdr_target_with_copy(
                device,
                width,
                height,
                "scrim-scene-hdr",
                self.copy_src_hdr,
            );
            self.scene_depth_view =
                make_sampleable_depth_with_copy(device, width, height, self.copy_src_depth);
            refraction_cleared =
                self.refraction_color_view.is_some() || self.refraction_depth_view.is_some();
            self.refraction_color_view = None;
            self.refraction_depth_view = None;
            self.bloom_mips.clear();
            self.bloom_requested_levels = 0;
            self.ssgi_view = None;
        }
        let need_bloom = post_fx.bloom.enabled && post_fx.bloom.intensity > 0.0;
        if need_bloom {
            if self.bloom_mips.is_empty() || self.bloom_requested_levels != post_fx.bloom.mip_levels
            {
                targets_changed = true;
                self.bloom_mips = build_bloom_mips(device, width, height, post_fx.bloom.mip_levels);
                self.bloom_requested_levels = post_fx.bloom.mip_levels;
            }
        } else if !self.bloom_mips.is_empty() {
            self.bloom_mips.clear();
            self.bloom_requested_levels = 0;
        }
        let need_ssgi = post_fx.ssgi.enabled && post_fx.ssgi.intensity > 0.0;
        if need_ssgi {
            if self.ssgi_view.is_none() {
                targets_changed = true;
                let ssgi_w = width.div_ceil(2);
                let ssgi_h = height.div_ceil(2);
                self.ssgi_view = Some(make_hdr_target(device, ssgi_w, ssgi_h, "scrim-ssgi-gather"));
            }
        } else if self.ssgi_view.is_some() {
            self.ssgi_view = None;
        }
        HdrTargetChange {
            targets_changed,
            refraction_cleared,
        }
    }

    /// Lazily allocates full-resolution `Rgba16Float` + `Depth32Float` opaque-scene
    /// snapshot targets for depth-aware screen-space refraction. Returns `true` when
    /// newly allocated so the caller rebuilds `@group(1)` bind groups.
    pub(super) fn ensure_refraction_targets(&mut self, device: &wgpu::Device) -> bool {
        if self.refraction_color_view.is_some() && self.refraction_depth_view.is_some() {
            return false;
        }
        self.refraction_color_view = Some(make_refraction_color_target(
            device,
            self.width,
            self.height,
        ));
        self.refraction_depth_view = Some(make_refraction_depth_target(
            device,
            self.width,
            self.height,
        ));
        true
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn encode_post_passes(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        label_passes: bool,
        frame: &Frame,
        camera: &Camera,
        frame_uniforms: &FrameUniformsGpu,
        target_format: wgpu::TextureFormat,
        dst_view: &wgpu::TextureView,
        mut gpu_timing: Option<&mut super::timing::ActiveSubmitTiming>,
        view_index: usize,
    ) {
        let p = &frame.post_fx;
        let bloom_active =
            p.bloom.enabled && p.bloom.intensity > 0.0 && !self.bloom_mips.is_empty();
        let ssgi_active = p.ssgi.enabled && p.ssgi.intensity > 0.0 && self.ssgi_view.is_some();
        let tonemap_id = match p.tonemap {
            TonemapMode::Aces => 0.0,
            TonemapMode::Reinhard => 1.0,
            TonemapMode::AgX => 2.0,
        };
        let mut fog_volumes = [LocalFogVolumeGpu::zeroed(); crate::ir::MAX_LOCAL_FOG_VOLUMES];
        let mut active_fog_count = 0usize;
        for vol in &frame.local_fog_volumes {
            if vol.density > 0.0 && active_fog_count < crate::ir::MAX_LOCAL_FOG_VOLUMES {
                fog_volumes[active_fog_count] = LocalFogVolumeGpu {
                    center_density: [vol.center.x, vol.center.y, vol.center.z, vol.density],
                    radii_falloff: [vol.radii.x, vol.radii.y, vol.radii.z, vol.falloff],
                    color_pad: [vol.color[0], vol.color[1], vol.color[2], 0.0],
                };
                active_fog_count += 1;
            }
        }
        let shafts_active = p.sun_shafts.enabled
            && p.sun_shafts.intensity > 0.0
            && p.sun_shafts.density > 0.0
            && frame.sun.casts_shadow
            && frame.sun.intensity > 0.0;
        // 0.0 sentinel indicates no explicit `fog_max_distance` cap (preserves pre-#67 unclamped
        // Euclidean `depth_fog` at wide-FOV screen corners while bounding sky local fog at `camera.far`).
        let fog_max = p.fog_max_distance.unwrap_or(0.0);
        let uniforms = PostFxUniformsGpu {
            cam_right: frame_uniforms.cam_right,
            cam_up: frame_uniforms.cam_up,
            cam_fwd: frame_uniforms.cam_fwd,
            fog_color_density: [
                frame.environment.fog_color[0],
                frame.environment.fog_color[1],
                frame.environment.fog_color[2],
                frame.environment.fog_density,
            ],
            outline_color_strength: [
                p.outline.color[0],
                p.outline.color[1],
                p.outline.color[2],
                p.outline.strength,
            ],
            params0: [p.exposure, camera.near, camera.far, tonemap_id],
            params1: [
                p.bloom.threshold,
                p.bloom.soft_knee,
                p.bloom.intensity,
                p.outline.depth_threshold,
            ],
            flags: [
                f32::from(p.depth_fog),
                f32::from(bloom_active),
                f32::from(p.outline.enabled),
                f32::from(target_format.has_srgb_suffix()),
            ],
            ao_params: [
                p.contact_ao.radius_px,
                p.contact_ao.world_radius,
                p.contact_ao.bias,
                p.contact_ao.strength,
            ],
            ssgi_params: [
                p.ssgi.radius_px,
                p.ssgi.intensity,
                p.ssgi.depth_falloff,
                f32::from(ssgi_active),
            ],
            dof_params: [
                p.dof.focus_dist,
                p.dof.focus_range,
                p.dof.max_blur_px,
                f32::from(p.dof.enabled),
            ],
            aa_params: [
                p.spatial_aa.strength,
                p.spatial_aa.edge_threshold,
                f32::from(p.spatial_aa.enabled),
                f32::from(p.dither),
            ],
            tint_key: [
                p.tint_key[0],
                p.tint_key[1],
                p.tint_key[2],
                f32::from(p.contact_ao.enabled),
            ],
            camera_pos_fog_max: [camera.eye.x, camera.eye.y, camera.eye.z, fog_max],
            light_view_proj: frame_uniforms.light_view_proj,
            sun_dir_shafts: [
                frame_uniforms.sun_dir[0],
                frame_uniforms.sun_dir[1],
                frame_uniforms.sun_dir[2],
                f32::from(shafts_active),
            ],
            sun_color_intensity: frame_uniforms.sun_color,
            shaft_params: [
                p.sun_shafts.intensity,
                p.sun_shafts.density,
                p.sun_shafts.anisotropy,
                p.sun_shafts.max_distance,
            ],
            vol_meta: [
                active_fog_count as f32,
                if shafts_active {
                    p.sun_shafts.steps as f32
                } else {
                    0.0
                },
                p.bloom.spread,
                if frame_uniforms.cascade_atlas[1] < 0.75 {
                    frame_uniforms.cascade_atlas[2]
                } else {
                    0.0
                },
            ],
            fog_volumes,
        };
        queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&uniforms));

        // Optional Pass 2: Bloom extract -> downsample pyramid -> additive upsample pyramid.
        if bloom_active {
            // Pass 2a: Extract bright HDR into mip[0].
            let extract_bg = self.make_bloom_bg(device, &self.scene_hdr_view);
            {
                let timestamp_writes = gpu_timing
                    .as_deref_mut()
                    .and_then(|t| t.next_pass_writes("bloom_extract", view_index));
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: label_passes.then_some("scrim-bloom-extract-pass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &self.bloom_mips[0],
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                pass.set_pipeline(&self.bloom_extract_pipeline);
                pass.set_bind_group(0, &extract_bg, &[]);
                pass.draw(0..3, 0..1);
            }

            // Pass 2b: Progressive downsample mip[i-1] -> mip[i].
            for i in 1..self.bloom_mips.len() {
                let bg = self.make_bloom_bg(device, &self.bloom_mips[i - 1]);
                let timestamp_writes = gpu_timing
                    .as_deref_mut()
                    .and_then(|t| t.next_pass_writes(format!("bloom_down_{i}"), view_index));
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: label_passes.then_some("scrim-bloom-downsample-pass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &self.bloom_mips[i],
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                pass.set_pipeline(&self.bloom_downsample_pipeline);
                pass.set_bind_group(0, &bg, &[]);
                pass.draw(0..3, 0..1);
            }

            // Pass 2c: Additive tent upsample mip[i] -> mip[i-1].
            for i in (1..self.bloom_mips.len()).rev() {
                let bg = self.make_bloom_bg(device, &self.bloom_mips[i]);
                let timestamp_writes = gpu_timing
                    .as_deref_mut()
                    .and_then(|t| t.next_pass_writes(format!("bloom_up_{i}"), view_index));
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: label_passes.then_some("scrim-bloom-upsample-pass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &self.bloom_mips[i - 1],
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Load,
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                pass.set_pipeline(&self.bloom_upsample_pipeline);
                pass.set_bind_group(0, &bg, &[]);
                pass.draw(0..3, 0..1);
            }
        }

        // Optional Pass 2d: half-res 12-tap IGN-rotated upper-20% trimmed SSGI gather (zero-spill SSA).
        if let Some(ssgi_dst) = self.ssgi_view.as_ref().filter(|_| ssgi_active) {
            let ssgi_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("scrim-ssgi-bg"),
                layout: &self.ssgi_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.uniform_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(&self.scene_hdr_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(&self.scene_depth_view),
                    },
                ],
            });
            let timestamp_writes = gpu_timing
                .as_deref_mut()
                .and_then(|t| t.next_pass_writes("ssgi_gather", view_index));
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: label_passes.then_some("scrim-ssgi-gather-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: ssgi_dst,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.ssgi_gather_pipeline);
            pass.set_bind_group(0, &ssgi_bg, &[]);
            pass.draw(0..3, 0..1);
        }

        // Pass 3: Final composite into destination color target (capture or host surface).
        let bloom_view = if bloom_active {
            &self.bloom_mips[0]
        } else {
            &self.black_fallback
        };
        let ssgi_view = self
            .ssgi_view
            .as_ref()
            .filter(|_| ssgi_active)
            .unwrap_or(&self.black_fallback);
        let composite_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("scrim-composite-bg"),
            layout: &self.composite_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&self.scene_hdr_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&self.scene_depth_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(bloom_view),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::TextureView(ssgi_view),
                },
            ],
        });

        let timestamp_writes = gpu_timing.and_then(|t| t.next_pass_writes("composite", view_index));
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: label_passes.then_some("scrim-post-composite-pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: dst_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(if ssgi_active {
            &self.composite_ssgi_pipeline
        } else {
            &self.composite_pipeline
        });
        pass.set_bind_group(0, &composite_bg, &[]);
        pass.set_bind_group(1, &self.sun_shadow_bg, &[]);
        pass.draw(0..3, 0..1);
    }

    fn make_bloom_bg(
        &self,
        device: &wgpu::Device,
        src_view: &wgpu::TextureView,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("scrim-bloom-bg"),
            layout: &self.bloom_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(src_view),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
            ],
        })
    }

    #[cfg(test)]
    pub(super) fn target_size(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    #[cfg(test)]
    pub(super) fn bloom_mip_sizes(&self) -> Vec<(u32, u32)> {
        self.bloom_mips
            .iter()
            .map(|view| {
                let tex = view.texture();
                (tex.width(), tex.height())
            })
            .collect()
    }

    #[cfg(test)]
    pub(super) fn has_ssgi_target(&self) -> bool {
        self.ssgi_view.is_some()
    }

    #[cfg(test)]
    pub(super) fn ssgi_target_size(&self) -> Option<(u32, u32)> {
        self.ssgi_view.as_ref().map(|view| {
            let tex = view.texture();
            (tex.width(), tex.height())
        })
    }

    #[cfg(test)]
    pub(super) fn has_refraction_targets(&self) -> bool {
        self.refraction_color_view.is_some() && self.refraction_depth_view.is_some()
    }

    #[cfg(test)]
    pub(super) fn refraction_target_size(&self) -> Option<(u32, u32)> {
        self.refraction_color_view.as_ref().map(|view| {
            let tex = view.texture();
            (tex.width(), tex.height())
        })
    }
}

fn make_hdr_target(
    device: &wgpu::Device,
    width: u32,
    height: u32,
    label: &str,
) -> wgpu::TextureView {
    make_hdr_target_with_copy(device, width, height, label, false)
}

fn make_hdr_target_with_copy(
    device: &wgpu::Device,
    width: u32,
    height: u32,
    label: &str,
    copy_src: bool,
) -> wgpu::TextureView {
    let mut usage = wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING;
    if copy_src {
        usage |= wgpu::TextureUsages::COPY_SRC;
    }
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba16Float,
        usage,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    tex.create_view(&wgpu::TextureViewDescriptor::default())
}

pub(super) fn make_sampleable_depth(
    device: &wgpu::Device,
    width: u32,
    height: u32,
) -> wgpu::TextureView {
    make_sampleable_depth_with_copy(device, width, height, false)
}

fn make_sampleable_depth_with_copy(
    device: &wgpu::Device,
    width: u32,
    height: u32,
    copy_src: bool,
) -> wgpu::TextureView {
    let mut usage = wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING;
    if copy_src {
        usage |= wgpu::TextureUsages::COPY_SRC;
    }
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("scrim-hdr-depth-target"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Depth32Float,
        usage,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    tex.create_view(&wgpu::TextureViewDescriptor::default())
}

fn make_refraction_color_target(
    device: &wgpu::Device,
    width: u32,
    height: u32,
) -> wgpu::TextureView {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("scrim-refraction-opaque-color"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba16Float,
        usage: wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    tex.create_view(&wgpu::TextureViewDescriptor::default())
}

fn make_refraction_depth_target(
    device: &wgpu::Device,
    width: u32,
    height: u32,
) -> wgpu::TextureView {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("scrim-refraction-opaque-depth"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Depth32Float,
        usage: wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    tex.create_view(&wgpu::TextureViewDescriptor::default())
}

fn build_bloom_mips(
    device: &wgpu::Device,
    width: u32,
    height: u32,
    mip_levels: u8,
) -> Vec<wgpu::TextureView> {
    let mut mips = Vec::with_capacity(usize::from(mip_levels));
    let mut w = (width / 2).max(1);
    let mut h = (height / 2).max(1);
    for level in 0..mip_levels {
        mips.push(make_hdr_target(
            device,
            w,
            h,
            &format!("scrim-bloom-mip-{level}"),
        ));
        if w == 1 && h == 1 {
            break;
        }
        w = (w / 2).max(1);
        h = (h / 2).max(1);
    }
    mips
}

fn create_hdr_scene_pipelines(
    device: &wgpu::Device,
    scene_shader: &wgpu::ShaderModule,
    frame_bgl: &wgpu::BindGroupLayout,
    shadow_bgl: &wgpu::BindGroupLayout,
    material_bgl: &wgpu::BindGroupLayout,
    sample_count: u32,
) -> (
    wgpu::RenderPipeline,
    wgpu::RenderPipeline,
    wgpu::RenderPipeline,
) {
    let hdr_format = wgpu::TextureFormat::Rgba16Float;
    let multisample = super::msaa::multisample_state(sample_count);
    let prefix = if sample_count == 4 {
        "scrim-msaa4-hdr"
    } else {
        "scrim-hdr"
    };
    let vertex_layout = wgpu::VertexBufferLayout {
        array_stride: size_of::<Vertex>() as wgpu::BufferAddress,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &wgpu::vertex_attr_array![
            0 => Float32x3,
            1 => Float32x3,
            2 => Float32x2,
        ],
    };
    let sky_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(&format!("{prefix}-sky-layout")),
        bind_group_layouts: &[Some(frame_bgl)],
        immediate_size: 0,
    });
    let main_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(&format!("{prefix}-main-layout")),
        bind_group_layouts: &[Some(frame_bgl), Some(shadow_bgl), Some(material_bgl)],
        immediate_size: 0,
    });

    let hdr_sky_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(&format!("{prefix}-sky-pipeline")),
        layout: Some(&sky_pl),
        vertex: wgpu::VertexState {
            module: scene_shader,
            entry_point: Some("vs_sky"),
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
            depth_write_enabled: Some(false),
            depth_compare: Some(wgpu::CompareFunction::LessEqual),
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        }),
        multisample,
        fragment: Some(wgpu::FragmentState {
            module: scene_shader,
            entry_point: Some("fs_sky"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format: hdr_format,
                blend: Some(wgpu::BlendState::REPLACE),
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        multiview_mask: None,
        cache: None,
    });

    let hdr_opaque_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(&format!("{prefix}-opaque-pipeline")),
        layout: Some(&main_pl),
        vertex: wgpu::VertexState {
            module: scene_shader,
            entry_point: Some("vs_main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: &[
                Some(vertex_layout.clone()),
                Some(skin::vertex_layout_lightmap_uv()),
            ],
        },
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            strip_index_format: None,
            front_face: wgpu::FrontFace::Ccw,
            cull_mode: Some(wgpu::Face::Back),
            unclipped_depth: false,
            polygon_mode: wgpu::PolygonMode::Fill,
            conservative: false,
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: wgpu::TextureFormat::Depth32Float,
            depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::Less),
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        }),
        multisample,
        fragment: Some(wgpu::FragmentState {
            module: scene_shader,
            entry_point: Some("fs_main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format: hdr_format,
                blend: Some(wgpu::BlendState::REPLACE),
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        multiview_mask: None,
        cache: None,
    });

    let hdr_translucent_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(&format!("{prefix}-translucent-pipeline")),
        layout: Some(&main_pl),
        vertex: wgpu::VertexState {
            module: scene_shader,
            entry_point: Some("vs_main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: &[Some(vertex_layout), Some(skin::vertex_layout_lightmap_uv())],
        },
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            strip_index_format: None,
            front_face: wgpu::FrontFace::Ccw,
            cull_mode: Some(wgpu::Face::Back),
            unclipped_depth: false,
            polygon_mode: wgpu::PolygonMode::Fill,
            conservative: false,
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: wgpu::TextureFormat::Depth32Float,
            depth_write_enabled: Some(false),
            depth_compare: Some(wgpu::CompareFunction::Less),
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        }),
        multisample,
        fragment: Some(wgpu::FragmentState {
            module: scene_shader,
            entry_point: Some("fs_main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format: hdr_format,
                blend: Some(wgpu::BlendState {
                    color: wgpu::BlendComponent {
                        src_factor: wgpu::BlendFactor::SrcAlpha,
                        dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                        operation: wgpu::BlendOperation::Add,
                    },
                    alpha: wgpu::BlendComponent {
                        src_factor: wgpu::BlendFactor::Zero,
                        dst_factor: wgpu::BlendFactor::One,
                        operation: wgpu::BlendOperation::Add,
                    },
                }),
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        multiview_mask: None,
        cache: None,
    });

    (
        hdr_sky_pipeline,
        hdr_opaque_pipeline,
        hdr_translucent_pipeline,
    )
}
