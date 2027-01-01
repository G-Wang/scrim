//! Adapter discovery, WebGPU downlevel limit validation, core render pipeline
//! construction, and `@group(0)` / `@group(1)` bind-group management for [`Renderer`].

#[cfg(doc)]
use super::GpuTimingStatus;
#[cfg(test)]
use super::PassCounts;
use super::{
    AdapterSummary, BackendPref, FrameUniformsGpu, InstanceGpu, RenderConfig, Renderer, area_light,
    mesh_cache, msaa, planar_reflection, point_shadow, post_fx, reflection_probe, skin,
    surface_shader, texture, timing,
};
use crate::ir::render_err;
use crate::mesh::Vertex;
use bytemuck::Zeroable;
use scrim_core::Error;
use std::collections::BTreeMap;
#[cfg(not(target_family = "wasm"))]
use wgpu::wgc::resource::ParentDevice;

// Device limits, not adapter limits, are enforced after device creation.
// A second render target (e.g. picking) or storage buffer must raise these caps.
pub(super) fn required_limits(adapter: &wgpu::Limits) -> wgpu::Limits {
    // The shadow pass is depth-only. Sky and geometry share one RGBA target.
    // Both shader stages read the same instance buffer with no dynamic offset.
    // Three samplers (comparison, repeating material, and ClampToEdge lightmap)
    // and up to fifteen sampled textures total across spliced SurfaceShader pipelines
    // (shadow + pbr_lut [packed SSS + LTC] + point_shadow_atlas + planar_reflection_tex +
    // surface_field_tex + reflection_probe_tex + opaque_color_tex + opaque_depth_tex +
    // sun_light_filter_tex in group 1; base_color, normal, metallic_roughness, emissive,
    // micro_detail, lightmap in group 2) plus three fragment UBOs (frame in group 0;
    // point_shadows + area_lights in group 1). Neither requires a storage texture.
    wgpu::Limits {
        max_color_attachments: 1,
        max_color_attachment_bytes_per_sample: 8, // Rgba8Unorm target cost in WebGPU
        max_dynamic_storage_buffers_per_pipeline_layout: 0,
        max_storage_buffers_per_shader_stage: 1,
        max_storage_buffers_in_vertex_stage: 1,
        max_storage_buffers_in_fragment_stage: 1,
        max_storage_textures_per_shader_stage: 0,
        max_storage_textures_in_vertex_stage: 0,
        max_storage_textures_in_fragment_stage: 0,
        ..wgpu::Limits::downlevel_defaults().using_resolution(adapter.clone())
    }
}

/// Width of the packed static `Rgba16Float` PBR LUT (`max(SSS_LUT_WIDTH=129, LTC_LUT_WIDTH=64)`).
pub(super) const PBR_LUT_WIDTH: u32 = crate::sss_lut::SSS_LUT_WIDTH;
/// Vertical offset where the `64 × 128` GGX LTC bands begin inside `pbr_lut_tex`.
pub(super) const PBR_LUT_LTC_Y_OFFSET: u32 = crate::sss_lut::SSS_LUT_HEIGHT;
/// Total height of the packed static `Rgba16Float` PBR LUT (`65 + 128 = 193`).
pub(super) const PBR_LUT_HEIGHT: u32 =
    crate::sss_lut::SSS_LUT_HEIGHT + crate::ltc_lut::LTC_LUT_HEIGHT;

const _: () = assert!(crate::sss_lut::SSS_LUT_WIDTH >= crate::ltc_lut::LTC_LUT_WIDTH);
const _: () = assert!(PBR_LUT_WIDTH == 129);
const _: () = assert!(PBR_LUT_LTC_Y_OFFSET == 65);
const _: () = assert!(PBR_LUT_HEIGHT == 193);

/// Packs the deterministic `129 × 65` skin SSS LUT (rows `0..65`, cols `0..129`)
/// and `64 × 128` GGX LTC LUT (rows `65..193`, cols `0..64`, Band 0 at `y = 65..129`,
/// Band 1 at `y = 129..193`) into a single `129 × 193` `Rgba16Float` atlas.
///
/// Unused texels in rows `65..193`, cols `64..129` are zero-initialized so uploaded
/// VRAM is deterministic on every driver.
pub(super) fn build_pbr_lut_rgba16f() -> Vec<u8> {
    let sss_bytes = crate::sss_lut::build_sss_lut_rgba16f();
    let ltc_bytes = crate::ltc_lut::build_ltc_lut_rgba16f();
    let dst_row_bytes = (PBR_LUT_WIDTH as usize) * 8;
    let ltc_row_bytes = (crate::ltc_lut::LTC_LUT_WIDTH as usize) * 8;
    let mut out = vec![0u8; dst_row_bytes * (PBR_LUT_HEIGHT as usize)];
    debug_assert_eq!(
        sss_bytes.len(),
        dst_row_bytes * (crate::sss_lut::SSS_LUT_HEIGHT as usize)
    );
    out[..sss_bytes.len()].copy_from_slice(&sss_bytes);
    for y in 0..(crate::ltc_lut::LTC_LUT_HEIGHT as usize) {
        let src_off = y * ltc_row_bytes;
        let dst_off = ((PBR_LUT_LTC_Y_OFFSET as usize) + y) * dst_row_bytes;
        out[dst_off..dst_off + ltc_row_bytes]
            .copy_from_slice(&ltc_bytes[src_off..src_off + ltc_row_bytes]);
    }
    out
}

/// Uploads the unified static `129 × 193` `Rgba16Float` PBR LUT (SSS + GGX LTC) once at startup.
pub(super) fn create_pbr_lut_texture(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
) -> wgpu::TextureView {
    let bytes = build_pbr_lut_rgba16f();
    let size = wgpu::Extent3d {
        width: PBR_LUT_WIDTH,
        height: PBR_LUT_HEIGHT,
        depth_or_array_layers: 1,
    };
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("scrim-pbr-lut"),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba16Float,
        usage: wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    queue.write_texture(
        tex.as_image_copy(),
        &bytes,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(PBR_LUT_WIDTH * 8),
            rows_per_image: Some(PBR_LUT_HEIGHT),
        },
        size,
    );
    tex.create_view(&wgpu::TextureViewDescriptor::default())
}

pub(super) fn should_label_passes(info: &wgpu::AdapterInfo) -> bool {
    // Some CPU Vulkan stacks lack the command label entry points. AdapterInfo
    // exposes the driver, not the loader version. Skip pass command-buffer
    // names on this path, preserving validation, resource and encoder names.
    info.backend != wgpu::Backend::Vulkan || info.device_type != wgpu::DeviceType::Cpu
}

#[allow(clippy::too_many_arguments)]
pub(super) fn create_shadow_bind_group(
    device: &wgpu::Device,
    shadow_bgl: &wgpu::BindGroupLayout,
    shadow_view: &wgpu::TextureView,
    shadow_sampler: &wgpu::Sampler,
    pbr_lut_view: &wgpu::TextureView,
    point_shadow_view: &wgpu::TextureView,
    point_shadow_uniform_buf: &wgpu::Buffer,
    planar_refl_view: &wgpu::TextureView,
    surface_field_view: &wgpu::TextureView,
    area_light_uniform_buf: &wgpu::Buffer,
    reflection_probe_view: &wgpu::TextureView,
    opaque_color_view: &wgpu::TextureView,
    opaque_depth_view: &wgpu::TextureView,
    sun_light_filter_view: &wgpu::TextureView,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("scrim-shadow-bg"),
        layout: shadow_bgl,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(shadow_view),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::Sampler(shadow_sampler),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::TextureView(pbr_lut_view),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: wgpu::BindingResource::TextureView(point_shadow_view),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: point_shadow_uniform_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: wgpu::BindingResource::TextureView(planar_refl_view),
            },
            wgpu::BindGroupEntry {
                binding: 6,
                resource: wgpu::BindingResource::TextureView(surface_field_view),
            },
            wgpu::BindGroupEntry {
                binding: 7,
                resource: area_light_uniform_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 8,
                resource: wgpu::BindingResource::TextureView(reflection_probe_view),
            },
            wgpu::BindGroupEntry {
                binding: 9,
                resource: wgpu::BindingResource::TextureView(opaque_color_view),
            },
            wgpu::BindGroupEntry {
                binding: 10,
                resource: wgpu::BindingResource::TextureView(opaque_depth_view),
            },
            wgpu::BindGroupEntry {
                binding: 11,
                resource: wgpu::BindingResource::TextureView(sun_light_filter_view),
            },
        ],
    })
}

pub(super) fn make_depth(device: &wgpu::Device, cfg: RenderConfig) -> wgpu::TextureView {
    let depth_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("scrim-depth-target"),
        size: wgpu::Extent3d {
            width: cfg.width,
            height: cfg.height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Depth32Float,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    depth_tex.create_view(&wgpu::TextureViewDescriptor::default())
}

pub(super) fn make_shadow_atlas_view(device: &wgpu::Device, dims: [u32; 2]) -> wgpu::TextureView {
    let shadow_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("scrim-shadow-map"),
        size: wgpu::Extent3d {
            width: dims[0],
            height: dims[1],
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Depth32Float,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    shadow_tex.create_view(&wgpu::TextureViewDescriptor::default())
}

pub(super) fn request_adapter(
    instance: &wgpu::Instance,
    pref: BackendPref,
) -> Result<wgpu::Adapter, Error> {
    let try_req = |fallback: bool| {
        pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: fallback,
            apply_limit_buckets: false,
        }))
    };

    match pref {
        BackendPref::Software => {
            let hint = if cfg!(target_os = "macos") {
                "macOS Metal does not expose a CPU software adapter; pass `--backend auto` to use Metal"
            } else if cfg!(target_os = "windows") {
                "ensure Microsoft Basic Render Driver (DX12 WARP) is available or pass `--backend auto`"
            } else {
                "install `libvulkan1 mesa-vulkan-drivers` and point `VK_DRIVER_FILES` at `lvp_icd.json`"
            };
            let adapter = try_req(true).map_err(|e| {
                render_err(format!(
                    "no software fallback GPU adapter available ({hint}): {e}"
                ))
            })?;
            if adapter.get_info().device_type != wgpu::DeviceType::Cpu {
                return Err(render_err(format!(
                    "requested Software backend, but adapter `{}` reported non-CPU device_type {:?} ({hint})",
                    adapter.get_info().name,
                    adapter.get_info().device_type
                )));
            }
            Ok(adapter)
        }
        BackendPref::Hardware => {
            let adapter = try_req(false)
                .map_err(|e| render_err(format!("no hardware GPU adapter available: {e}")))?;
            if adapter.get_info().device_type == wgpu::DeviceType::Cpu {
                return Err(render_err(format!(
                    "requested Hardware backend, but only CPU adapter `{}` was found",
                    adapter.get_info().name
                )));
            }
            Ok(adapter)
        }
        BackendPref::Auto => try_req(false).or_else(|_| try_req(true)).map_err(|e| {
            let hint = if cfg!(target_os = "macos") {
                "ensure a Metal-capable macOS environment is available"
            } else if cfg!(target_os = "windows") {
                "ensure DX12/Vulkan drivers or Microsoft Basic Render Driver (WARP) are available"
            } else {
                "on headless Linux install `libvulkan1 mesa-vulkan-drivers` for Lavapipe"
            };
            render_err(format!(
                "no hardware or software GPU adapter available ({hint}): {e}"
            ))
        }),
    }
}

pub(super) fn create_frame_bind_group(
    device: &wgpu::Device,
    frame_bgl: &wgpu::BindGroupLayout,
    uniform_buf: &wgpu::Buffer,
    inst_buf: &wgpu::Buffer,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("scrim-frame-bg"),
        layout: frame_bgl,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: inst_buf.as_entire_binding(),
            },
        ],
    })
}

pub(super) fn create_sky_pipeline(
    device: &wgpu::Device,
    sky_pl: &wgpu::PipelineLayout,
    shader: &wgpu::ShaderModule,
    target_format: wgpu::TextureFormat,
    sample_count: u32,
) -> wgpu::RenderPipeline {
    let label = if sample_count > 1 {
        "scrim-sky-msaa4-pipeline"
    } else {
        "scrim-sky-pipeline"
    };
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(sky_pl),
        vertex: wgpu::VertexState {
            module: shader,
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
        multisample: msaa::multisample_state(sample_count),
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some("fs_sky"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format: target_format,
                blend: Some(wgpu::BlendState::REPLACE),
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        multiview_mask: None,
        cache: None,
    })
}

pub(super) fn create_opaque_pipeline(
    device: &wgpu::Device,
    main_pl: &wgpu::PipelineLayout,
    shader: &wgpu::ShaderModule,
    target_format: wgpu::TextureFormat,
    sample_count: u32,
) -> wgpu::RenderPipeline {
    let vertex_layout = wgpu::VertexBufferLayout {
        array_stride: size_of::<Vertex>() as wgpu::BufferAddress,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &wgpu::vertex_attr_array![
            0 => Float32x3,
            1 => Float32x3,
            2 => Float32x2,
        ],
    };
    let label = if sample_count > 1 {
        "scrim-opaque-msaa4-pipeline"
    } else {
        "scrim-opaque-pipeline"
    };
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(main_pl),
        vertex: wgpu::VertexState {
            module: shader,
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
            depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::Less),
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        }),
        multisample: msaa::multisample_state(sample_count),
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some("fs_main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format: target_format,
                blend: Some(wgpu::BlendState::REPLACE),
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        multiview_mask: None,
        cache: None,
    })
}

pub(super) fn create_translucent_pipeline(
    device: &wgpu::Device,
    main_pl: &wgpu::PipelineLayout,
    shader: &wgpu::ShaderModule,
    target_format: wgpu::TextureFormat,
    transparent_background: bool,
    sample_count: u32,
) -> wgpu::RenderPipeline {
    let vertex_layout = wgpu::VertexBufferLayout {
        array_stride: size_of::<Vertex>() as wgpu::BufferAddress,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &wgpu::vertex_attr_array![
            0 => Float32x3,
            1 => Float32x3,
            2 => Float32x2,
        ],
    };
    let (label, alpha_blend) = if transparent_background {
        (
            if sample_count > 1 {
                "scrim-transparent-translucent-msaa4-pipeline"
            } else {
                "scrim-transparent-translucent-pipeline"
            },
            wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::One,
                dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                operation: wgpu::BlendOperation::Add,
            },
        )
    } else {
        (
            if sample_count > 1 {
                "scrim-translucent-msaa4-pipeline"
            } else {
                "scrim-translucent-pipeline"
            },
            wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::Zero,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::Add,
            },
        )
    };
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(main_pl),
        vertex: wgpu::VertexState {
            module: shader,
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
        multisample: msaa::multisample_state(sample_count),
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some("fs_main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format: target_format,
                blend: Some(wgpu::BlendState {
                    color: wgpu::BlendComponent {
                        src_factor: wgpu::BlendFactor::SrcAlpha,
                        dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                        operation: wgpu::BlendOperation::Add,
                    },
                    alpha: alpha_blend,
                }),
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        multiview_mask: None,
        cache: None,
    })
}

impl Renderer {
    /// Initializes a headless `wgpu` device (`Features::empty()` on `downlevel_defaults()`),
    /// pipelines, and offscreen targets.
    pub fn new(cfg: RenderConfig) -> Result<Self, Error> {
        Self::new_with_features(cfg, false)
    }

    /// Initializes a headless `wgpu` device, additionally requesting
    /// `wgpu::Features::TIMESTAMP_QUERY` when supported by the selected adapter
    /// so opt-in GPU pass timings ([`Self::set_timing_enabled`]) can record pass
    /// intervals without blocking. Succeeds cleanly with GPU timing reported as
    /// [`GpuTimingStatus::Unavailable`] if the adapter lacks timestamp queries.
    pub fn new_with_gpu_timestamps(cfg: RenderConfig) -> Result<Self, Error> {
        Self::new_with_features(cfg, true)
    }

    fn new_with_features(cfg: RenderConfig, opt_in_gpu_timestamps: bool) -> Result<Self, Error> {
        cfg.validate()?;

        let mut instance_desc = wgpu::InstanceDescriptor::new_without_display_handle();
        instance_desc.backends = wgpu::Backends::PRIMARY;
        let instance = wgpu::Instance::new(instance_desc);

        let adapter = request_adapter(&instance, cfg.backend)?;
        let adapter_summary = AdapterSummary::from(adapter.get_info());
        let required_features = if opt_in_gpu_timestamps
            && adapter.features().contains(wgpu::Features::TIMESTAMP_QUERY)
        {
            wgpu::Features::TIMESTAMP_QUERY
        } else {
            wgpu::Features::empty()
        };

        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("scrim-render-device"),
            required_features,
            required_limits: required_limits(&adapter.limits()),
            ..wgpu::DeviceDescriptor::default()
        }))
        .map_err(|e| {
            render_err(format!(
                "failed to create wgpu device on adapter `{}` ({}): {e}",
                adapter_summary.name, adapter_summary.backend
            ))
        })?;

        let hdr_caps = post_fx::HdrCaps::from_adapter_and_device(&adapter, &device);
        let msaa_caps = msaa::MsaaCaps::from_adapter_and_device(
            &adapter,
            &device,
            wgpu::TextureFormat::Rgba8Unorm,
        );
        Self::from_device_with_caps(
            device,
            queue,
            adapter_summary,
            wgpu::TextureFormat::Rgba8Unorm,
            cfg,
            hdr_caps,
            msaa_caps,
        )
    }

    /// Uses a device and queue acquired together by the host, e.g. from a surface-compatible
    /// adapter. The host owns surface acquisition, configuration and presentation.
    /// Choose RGBA8 or BGRA8 Unorm, either linear or sRGB. The configuration's size
    /// governs [`render`](Self::render) only. The shadow size applies to both draw paths.
    /// The backend preference is ignored. Only native core exposes cross-device queue checks.
    /// Use downlevel limits with one storage binding in both shader stages (at least 4 bind
    /// groups, 15 sampled textures, 3 fragment UBOs, and 3 samplers — all within
    /// `wgpu::Limits::downlevel_defaults()`). Smaller instance buffers are allowed. Frames must
    /// fit the device's storage binding size.
    /// Supply `AdapterSummary::from(device.adapter_info())` for the selected device.
    /// Opaque colors use a single sRGB conversion. Translucency blends in linear light
    /// on sRGB targets and in encoded space on Unorm, as in existing captures.
    pub fn from_device(
        device: wgpu::Device,
        queue: wgpu::Queue,
        adapter_summary: AdapterSummary,
        target_format: wgpu::TextureFormat,
        cfg: RenderConfig,
    ) -> Result<Self, Error> {
        let hdr_caps = post_fx::HdrCaps::from_device(&device);
        let msaa_caps = msaa::MsaaCaps::from_device(&device, target_format);
        Self::from_device_with_caps(
            device,
            queue,
            adapter_summary,
            target_format,
            cfg,
            hdr_caps,
            msaa_caps,
        )
    }

    fn from_device_with_caps(
        device: wgpu::Device,
        queue: wgpu::Queue,
        adapter_summary: AdapterSummary,
        target_format: wgpu::TextureFormat,
        cfg: RenderConfig,
        hdr_caps: post_fx::HdrCaps,
        msaa_caps: msaa::MsaaCaps,
    ) -> Result<Self, Error> {
        cfg.validate()?;
        if !matches!(
            target_format.remove_srgb_suffix(),
            wgpu::TextureFormat::Rgba8Unorm | wgpu::TextureFormat::Bgra8Unorm
        ) {
            return Err(render_err(format!(
                "unsupported render target format {target_format:?}, expected Rgba8Unorm, Bgra8Unorm, Rgba8UnormSrgb or Bgra8UnormSrgb"
            )));
        }
        let info = device.adapter_info();
        let label_passes = should_label_passes(&info);
        if AdapterSummary::from(info) != adapter_summary {
            return Err(render_err("adapter summary does not match device"));
        }
        #[cfg(not(target_family = "wasm"))]
        if let (Some(d), Some(q)) = (device.as_core(), queue.as_core())
            && q.same_device(&d).is_err()
        {
            return Err(render_err("queue belongs to another device"));
        }
        let limits = device.limits();
        let mut missing = Vec::new();
        // The device may intentionally restrict the storage binding to a small
        // number of instances. Even an empty draw needs space for one entry.
        let required = wgpu::Limits {
            max_storage_buffer_binding_size: size_of::<InstanceGpu>() as u64,
            ..required_limits(&limits)
        };
        required.check_limits_with_fail_fn(&limits, false, |field, required, allowed| {
            missing.push(format!("{field}: need {required}, got {allowed}"));
        });
        if !missing.is_empty() {
            return Err(render_err(format!(
                "insufficient device limits: {}",
                missing.join(", ")
            )));
        }
        let max_tex = limits.max_texture_dimension_2d;
        if cfg.width > max_tex || cfg.height > max_tex || cfg.shadow_size > max_tex {
            return Err(render_err(format!(
                "render dimensions {}x{} / shadow {} exceed device limit max_texture_dimension_2d={max_tex}",
                cfg.width, cfg.height, cfg.shadow_size
            )));
        }

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("scrim-pbr-shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shader.wgsl").into()),
        });

        let frame_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("scrim-frame-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        // @group(1) ABI (shared across static, skinned, SDR, and HDR main passes):
        //   0: directional shadow map (`texture_depth_2d`)
        //   1: comparison sampler (`sampler_comparison`, shared with point-light atlas)
        //   2: packed 129x193 Rgba16Float PBR LUT (rows 0..65 = skin SSS, rows 65..193 = GGX LTC, non-filterable)
        //   3: point-light 6-face cube shadow atlas (`texture_depth_2d`, Issue #64)
        //   4: point-light shadow uniforms (`PointShadowUniformsGpu`, Issue #64)
        //   5: planar reflection color texture (`texture_2d<f32>`, non-filterable, Issue #66)
        //   6: shared world-space linear surface field (`texture_2d<f32>`, filterable, Issue #224)
        //   7: rectangular area-light uniforms (`AreaLightUniformsGpu`, Issue #114)
        //   8: baked 2D octahedral HDR reflection probe (`texture_2d<f32>`, non-filterable, Issue #146)
        //   9: opaque-scene linear HDR color snapshot (`texture_2d<f32>`, non-filterable, Issue #168)
        //  10: opaque-scene depth snapshot (`texture_depth_2d`, Issue #168)
        //  11: directional sun light filter ("cookie"/"gobo", `texture_2d<f32>`, filterable, Issue #222)
        let shadow_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("scrim-shadow-bgl"),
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
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(size_of::<
                            point_shadow::PointShadowUniformsGpu,
                        >() as u64),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 7,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(size_of::<
                            area_light::AreaLightUniformsGpu,
                        >() as u64),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 8,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 9,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 10,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 11,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });

        let vertex_layout = wgpu::VertexBufferLayout {
            array_stride: size_of::<Vertex>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &wgpu::vertex_attr_array![
                0 => Float32x3,
                1 => Float32x3,
                2 => Float32x2,
            ],
        };

        let shadow_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("scrim-shadow-layout"),
            bind_group_layouts: &[Some(&frame_bgl)],
            immediate_size: 0,
        });
        let shadow_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("scrim-shadow-pipeline"),
            layout: Some(&shadow_pl),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_shadow"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[Some(vertex_layout.clone())],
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
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState {
                    constant: 2,
                    slope_scale: 2.0,
                    clamp: 0.0,
                },
            }),
            multisample: wgpu::MultisampleState::default(),
            fragment: None,
            multiview_mask: None,
            cache: None,
        });

        let sky_pipeline = create_sky_pipeline(&device, &shadow_pl, &shader, target_format, 1);

        let textures = texture::TextureCache::new(&device, &queue);
        let shadow_mask_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("scrim-shadow-mask-shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shadow_mask.wgsl").into()),
        });
        let shadow_mask_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("scrim-shadow-mask-layout"),
            bind_group_layouts: &[Some(&frame_bgl), Some(&textures.layout)],
            immediate_size: 0,
        });
        let shadow_mask_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("scrim-shadow-mask-pipeline"),
            layout: Some(&shadow_mask_pl),
            vertex: wgpu::VertexState {
                module: &shadow_mask_shader,
                entry_point: Some("vs_shadow_mask"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[Some(vertex_layout.clone())],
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
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState {
                    constant: 2,
                    slope_scale: 2.0,
                    clamp: 0.0,
                },
            }),
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &shadow_mask_shader,
                entry_point: Some("fs_shadow_mask"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[],
            }),
            multiview_mask: None,
            cache: None,
        });

        let main_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("scrim-main-layout"),
            bind_group_layouts: &[Some(&frame_bgl), Some(&shadow_bgl), Some(&textures.layout)],
            immediate_size: 0,
        });
        let opaque_pipeline = create_opaque_pipeline(&device, &main_pl, &shader, target_format, 1);

        // Translucent pass: depth test on, depth write off, preserve opaque destination alpha (= 1.0).
        let translucent_pipeline =
            create_translucent_pipeline(&device, &main_pl, &shader, target_format, false, 1);

        let uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("scrim-frame-uniforms"),
            size: size_of::<FrameUniformsGpu>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let color_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("scrim-color-target"),
            size: wgpu::Extent3d {
                width: cfg.width,
                height: cfg.height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: target_format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let color_view = color_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let depth_view = make_depth(&device, cfg);

        let shadow_atlas_dims = [cfg.shadow_size, cfg.shadow_size];
        let shadow_view = make_shadow_atlas_view(&device, shadow_atlas_dims);
        let shadow_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("scrim-shadow-sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            compare: Some(wgpu::CompareFunction::LessEqual),
            ..wgpu::SamplerDescriptor::default()
        });
        let pbr_lut_view = create_pbr_lut_texture(&device, &queue);
        let area_light_uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("scrim-area-light-uniforms"),
            size: size_of::<area_light::AreaLightUniformsGpu>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(
            &area_light_uniform_buf,
            0,
            bytemuck::bytes_of(&area_light::AreaLightUniformsGpu::zeroed()),
        );

        let point_shadow_fallback_view = point_shadow::make_fallback_depth_view(&device);
        let planar_refl_fallback_view =
            planar_reflection::make_fallback_color_view(&device, &queue);
        let reflection_probe_fallback_view =
            reflection_probe::make_fallback_probe_view(&device, &queue);
        let point_shadow_uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("scrim-point-shadow-uniforms"),
            size: size_of::<point_shadow::PointShadowUniformsGpu>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(
            &point_shadow_uniform_buf,
            0,
            bytemuck::bytes_of(&point_shadow::PointShadowUniformsGpu::zeroed()),
        );

        let shadow_bind_group = create_shadow_bind_group(
            &device,
            &shadow_bgl,
            &shadow_view,
            &shadow_sampler,
            &pbr_lut_view,
            &point_shadow_fallback_view,
            &point_shadow_uniform_buf,
            &planar_refl_fallback_view,
            textures.black_linear_view(),
            &area_light_uniform_buf,
            &reflection_probe_fallback_view,
            &planar_refl_fallback_view,
            &point_shadow_fallback_view,
            textures.white_srgb_view(),
        );

        let unpadded = cfg.width * 4;
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let padded_bytes_per_row = unpadded.div_ceil(align) * align;
        let readback_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("scrim-readback-buf"),
            size: u64::from(padded_bytes_per_row) * u64::from(cfg.height),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        let inst_buf_cap = 1usize;
        let inst_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("scrim-instances-buf"),
            size: (inst_buf_cap * size_of::<InstanceGpu>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let frame_bg = create_frame_bind_group(&device, &frame_bgl, &uniform_buf, &inst_buf);
        let timing = timing::TimingState::new(&device, &queue);

        Ok(Self {
            cfg,
            adapter_summary,
            label_passes,
            priming: Default::default(),
            device,
            queue,
            scene_shader: shader,
            shadow_mask_shader,
            frame_bgl,
            shadow_bgl,
            shadow_bind_group,
            refraction_shadow_bind_group: None,
            sky_pl: shadow_pl,
            main_pl,
            shadow_pipeline,
            shadow_mask_pipeline,
            sky_pipeline,
            opaque_pipeline,
            translucent_pipeline,
            transparent_translucent_pipeline: None,
            msaa_sdr: None,
            uniform_buf,
            inst_buf,
            inst_buf_cap,
            inst_shadow: Vec::new(),
            frame_bg,
            target_format,
            color_tex,
            color_view,
            depth_view,
            shadow_view,
            shadow_atlas_dims,
            sun_cascade_vp_staging_buf: None,
            shadow_sampler,
            pbr_lut_view,
            area_light_uniform_buf,
            area_light_active_last_frame: false,
            point_shadow_fallback_view,
            point_shadow_uniform_buf,
            point_shadow_atlas: None,
            point_shadow_active_last_frame: false,
            planar_refl_fallback_view,
            planar_reflection: None,
            reflection_probe_fallback_view,
            reflection_probe_cache: None,
            bound_sun_filter_upload_id: None,
            bound_surface_field_upload_id: None,
            readback_buf,
            padded_bytes_per_row,
            primitive_cache: BTreeMap::new(),
            custom_mesh_cache: mesh_cache::CustomMeshCache::new(),
            #[cfg(test)]
            passes: PassCounts::default(),
            textures,
            hdr_caps,
            hdr: None,
            msaa_caps,
            msaa: None,
            skin_bgl: None,
            skin: None,
            surface_shaders: surface_shader::SurfaceShaderCache::new(),
            highlight: None,
            last_stats: None,
            last_shadow_diagnostics: Vec::new(),
            last_surface_shader_misses: None,
            timing,
            pick: None,
        })
    }

    pub(super) fn ensure_shadow_atlas(&mut self, desired_dims: [u32; 2]) -> bool {
        if self.shadow_atlas_dims == desired_dims {
            return false;
        }
        self.shadow_view = make_shadow_atlas_view(&self.device, desired_dims);
        self.shadow_atlas_dims = desired_dims;
        true
    }

    pub(super) fn rebuild_shadow_bind_groups(
        &mut self,
        sun_filter_tex: Option<u64>,
        surface_field_tex: Option<u64>,
    ) {
        let point_view = self
            .point_shadow_atlas
            .as_ref()
            .map_or(&self.point_shadow_fallback_view, |a| &a.view);
        let refl_view = self
            .planar_reflection
            .as_ref()
            .map_or(&self.planar_refl_fallback_view, |r| &r.color_view);
        let probe_view = self
            .reflection_probe_cache
            .as_ref()
            .map_or(&self.reflection_probe_fallback_view, |c| &c.view);
        let (sun_filter_view, sun_filter_upload_id) = self.textures.view_and_id(sun_filter_tex);
        let (surface_field_view, surface_field_upload_id) =
            self.textures.view_and_id_or_black(surface_field_tex);
        self.shadow_bind_group = create_shadow_bind_group(
            &self.device,
            &self.shadow_bgl,
            &self.shadow_view,
            &self.shadow_sampler,
            &self.pbr_lut_view,
            point_view,
            &self.point_shadow_uniform_buf,
            refl_view,
            surface_field_view,
            &self.area_light_uniform_buf,
            probe_view,
            &self.planar_refl_fallback_view,
            &self.point_shadow_fallback_view,
            sun_filter_view,
        );
        self.refraction_shadow_bind_group = self.hdr.as_ref().and_then(|hdr| {
            let (Some(refr_color), Some(refr_depth)) = (
                hdr.refraction_color_view.as_ref(),
                hdr.refraction_depth_view.as_ref(),
            ) else {
                return None;
            };
            Some(create_shadow_bind_group(
                &self.device,
                &self.shadow_bgl,
                &self.shadow_view,
                &self.shadow_sampler,
                &self.pbr_lut_view,
                point_view,
                &self.point_shadow_uniform_buf,
                refl_view,
                surface_field_view,
                &self.area_light_uniform_buf,
                probe_view,
                refr_color,
                refr_depth,
                sun_filter_view,
            ))
        });
        if let Some(refl) = self.planar_reflection.as_mut() {
            // Pass 0r ALWAYS binds @binding(5) and @binding(9..10) to 1x1 fallback textures to
            // prevent read/write hazards, while binding the read-only surface field at @binding(6),
            // reflection probe at @binding(8), and directional sun light filter at @binding(11).
            refl.reflection_pass_shadow_bg = create_shadow_bind_group(
                &self.device,
                &self.shadow_bgl,
                &self.shadow_view,
                &self.shadow_sampler,
                &self.pbr_lut_view,
                point_view,
                &self.point_shadow_uniform_buf,
                &self.planar_refl_fallback_view,
                surface_field_view,
                &self.area_light_uniform_buf,
                probe_view,
                &self.planar_refl_fallback_view,
                &self.point_shadow_fallback_view,
                sun_filter_view,
            );
        }
        self.bound_sun_filter_upload_id = sun_filter_upload_id;
        self.bound_surface_field_upload_id = surface_field_upload_id;
        if let Some(hdr) = self.hdr.as_mut() {
            hdr.rebuild_sun_shadow_bg(&self.device, &self.shadow_view, &self.shadow_sampler);
        }
    }
}
