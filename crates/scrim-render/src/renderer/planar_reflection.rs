//! Lazily initialized horizontal planar reflection (`y = plane_y`) math and GPU state.
//!
//! Renders a per-camera mirrored linear HDR (`Rgba16Float`) reflection pass using
//! `FrontFace::Cw` pipelines (compensating for `det(M_refl) = -1`), receiver exclusion,
//! frustum + clip-plane culling, and `@group(1) @binding(5)` non-filterable `textureLoad`
//! sampling with zero MRT, zero extra samplers, and zero raised WebGPU limits.

use super::*;
use crate::ir::PlanarReflectionConfig;
use crate::mesh::{Aabb, Vertex};
use scrim_core::glam::{Mat4, Vec3, Vec4};

/// Per-view mirrored camera uniforms and culling data for one planar reflection pass.
pub(super) struct MirroredCameraPlan {
    pub(super) uniforms: FrameUniformsGpu,
    pub(super) view_proj: Mat4,
    pub(super) eye: Vec3,
    pub(super) clip_side: f32,
}

/// Computes deterministic reflection target dimensions `(width, height)` clamped to `1..=max_tex`.
pub(super) fn reflection_target_dims(
    view_w: u32,
    view_h: u32,
    resolution_scale: f32,
    max_tex: u32,
) -> (u32, u32) {
    let cap = max_tex.max(1);
    let scale = f64::from(resolution_scale);
    let w = ((f64::from(view_w) * scale) + 0.5) as u32;
    let h = ((f64::from(view_h) * scale) + 0.5) as u32;
    (w.clamp(1, cap), h.clamp(1, cap))
}

/// Computes effective mip level count (`1..=1 + MAX_PLANAR_REFLECTION_FILTER_MIPS`) clamped
/// to the WebGPU mip chain length (`floor(log2(max(width, height))) + 1`) so tiny targets
/// never exceed valid texture mip bounds.
pub(super) fn effective_mip_levels(width: u32, height: u32, filter_mips: u32) -> u32 {
    let max_dim = width.max(height).max(1);
    let max_levels = (u32::BITS - max_dim.leading_zeros()).max(1);
    (1 + filter_mips.min(crate::ir::MAX_PLANAR_REFLECTION_FILTER_MIPS)).min(max_levels)
}

/// Computes the effective number of generated filter mips below mip 0 (`0..=5`).
pub(super) fn effective_filter_mips(width: u32, height: u32, filter_mips: u32) -> u32 {
    effective_mip_levels(width, height, filter_mips).saturating_sub(1)
}

/// Reflection matrix across the horizontal plane `y = plane_y` (`det = -1`).
pub(super) fn reflection_matrix(plane_y: f32) -> Mat4 {
    Mat4::from_cols(
        Vec4::new(1.0, 0.0, 0.0, 0.0),
        Vec4::new(0.0, -1.0, 0.0, 0.0),
        Vec4::new(0.0, 0.0, 1.0, 0.0),
        Vec4::new(0.0, 2.0 * plane_y, 0.0, 1.0),
    )
}

/// Validates camera-to-plane reflection geometry, returning `Ok((clip_side, refl_eye, refl_vp))`
/// or `Err(reason)` matching Pass 0r execution 1:1.
pub(super) fn validate_mirrored_camera(
    camera: &Camera,
    plane_y: f32,
    main_view_proj: Mat4,
) -> Result<(f32, Vec3, Mat4), &'static str> {
    let eye_offset = camera.eye.y - plane_y;
    if !eye_offset.is_finite() {
        return Err("camera-to-plane offset overflowed or is non-finite");
    }
    if eye_offset.abs() < 1e-4 {
        return Err("camera eye lies on the reflection plane");
    }
    let clip_side = if eye_offset > 0.0 { 1.0 } else { -1.0 };
    let refl_eye = Vec3::new(camera.eye.x, 2.0 * plane_y - camera.eye.y, camera.eye.z);
    if !refl_eye.x.is_finite() || !refl_eye.y.is_finite() || !refl_eye.z.is_finite() {
        return Err("mirrored camera eye overflowed to non-finite coordinates");
    }
    let view_proj = main_view_proj * reflection_matrix(plane_y);
    if !view_proj.to_cols_array().iter().all(|v| v.is_finite()) {
        return Err("mirrored reflection projection matrix overflowed to non-finite values");
    }
    Ok((clip_side, refl_eye, view_proj))
}

/// Builds mirrored camera uniforms and WebGPU projection matrix `main_view_proj * M_refl`.
///
/// Returns `None` if [`validate_mirrored_camera`] rejects the camera-plane geometry so
/// callers skip Pass 0r cleanly.
pub(super) fn build_mirrored_camera_plan(
    main_uniforms: &FrameUniformsGpu,
    camera: &Camera,
    cfg: PlanarReflectionConfig,
    main_view_proj: Mat4,
) -> Option<MirroredCameraPlan> {
    let (clip_side, refl_eye, view_proj) =
        validate_mirrored_camera(camera, cfg.plane_y, main_view_proj).ok()?;

    let mut uniforms = *main_uniforms;
    uniforms.view_proj = view_proj.to_cols_array_2d();
    uniforms.camera_pos = [
        refl_eye.x,
        refl_eye.y,
        refl_eye.z,
        main_uniforms.camera_pos[3],
    ];
    // Skip inline fog inside Pass 0r (`cam_right.w = 1.0`) so Pass 1 / post_fx applies fog
    // once at the reflective surface without double-fogging the reflected radiance.
    uniforms.cam_right = [
        main_uniforms.cam_right[0],
        -main_uniforms.cam_right[1],
        main_uniforms.cam_right[2],
        1.0,
    ];
    // Disable reflection sampling during Pass 0r (`cam_up.w = 0.0`) so Pass 0r never reads @binding(5).
    uniforms.cam_up = [
        main_uniforms.cam_up[0],
        -main_uniforms.cam_up[1],
        main_uniforms.cam_up[2],
        0.0,
    ];
    // Always output linear HDR (`cam_fwd.w = 1.0`) into the `Rgba16Float` reflection target.
    uniforms.cam_fwd = [
        main_uniforms.cam_fwd[0],
        -main_uniforms.cam_fwd[1],
        main_uniforms.cam_fwd[2],
        1.0,
    ];
    uniforms.refl_params = [cfg.plane_y, cfg.clip_bias, clip_side, 0.0];
    // Sample Split 1 (whole-room shadow map) in Pass 0r while keeping `cascade_atlas` intact,
    // so reflected surfaces outside the main camera's near frustum stay uniformly shadowed.
    uniforms.cascade_params = [0.0; 4];
    // Disable screen-space refraction sampling during Pass 0r (`refraction_params.x = 0.0`)
    // so mirrored reflections never perform recursive scene snapshot copies or read @binding(9..10).
    uniforms.refraction_params[0] = 0.0;

    Some(MirroredCameraPlan {
        uniforms,
        view_proj,
        eye: refl_eye,
        clip_side,
    })
}

/// Returns `true` when `aabb` lies strictly on the clipped (hidden) side of `y = plane_y`.
pub(super) fn is_culled_by_clip_plane(
    aabb: Aabb,
    plane_y: f32,
    clip_bias: f32,
    clip_side: f32,
) -> bool {
    if clip_side > 0.0 {
        aabb.max.y < plane_y - clip_bias
    } else {
        aabb.min.y > plane_y + clip_bias
    }
}

/// Creates a `1×1` zeroed `Rgba8Unorm` fallback texture view bound at `@group(1) @binding(5)`
/// whenever planar reflections are inactive or during Pass 0r (avoiding read/write hazards).
///
/// Using `Rgba8Unorm` guarantees universal support across all adapters (even when `Rgba16Float`
/// is unavailable) while satisfying `TextureSampleType::Float { filterable: false }`.
pub(super) fn make_fallback_color_view(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
) -> wgpu::TextureView {
    let size = wgpu::Extent3d {
        width: 1,
        height: 1,
        depth_or_array_layers: 1,
    };
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("scrim-planar-reflection-fallback"),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    queue.write_texture(
        tex.as_image_copy(),
        &[0u8; 4],
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(4),
            rows_per_image: Some(1),
        },
        size,
    );
    tex.create_view(&wgpu::TextureViewDescriptor::default())
}

struct ReflectionTargets {
    color_tex: wgpu::Texture,
    /// Full mip-chain view (`0..mip_levels`) bound to `@group(1) @binding(5)` in Pass 1.
    color_view: wgpu::TextureView,
    /// Single-mip views (`color_mip_views[m]` covers mip `m` only) used as render attachments
    /// and mip-chain downsample sources.
    color_mip_views: Vec<wgpu::TextureView>,
    depth_tex: wgpu::Texture,
    depth_view: wgpu::TextureView,
}

fn create_reflection_targets(
    device: &wgpu::Device,
    width: u32,
    height: u32,
    mip_levels: u32,
) -> ReflectionTargets {
    let mip_levels = mip_levels.max(1);
    let size = wgpu::Extent3d {
        width,
        height,
        depth_or_array_layers: 1,
    };
    let color_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("scrim-planar-reflection-color"),
        size,
        mip_level_count: mip_levels,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba16Float,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let color_view = color_tex.create_view(&wgpu::TextureViewDescriptor {
        label: Some("scrim-planar-reflection-color-all-mips"),
        base_mip_level: 0,
        mip_level_count: Some(mip_levels),
        ..wgpu::TextureViewDescriptor::default()
    });
    let color_mip_views = (0..mip_levels)
        .map(|mip| {
            color_tex.create_view(&wgpu::TextureViewDescriptor {
                label: Some("scrim-planar-reflection-color-mip"),
                base_mip_level: mip,
                mip_level_count: Some(1),
                ..wgpu::TextureViewDescriptor::default()
            })
        })
        .collect();
    let depth_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("scrim-planar-reflection-depth"),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Depth32Float,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let depth_view = depth_tex.create_view(&wgpu::TextureViewDescriptor::default());
    ReflectionTargets {
        color_tex,
        color_view,
        color_mip_views,
        depth_tex,
        depth_view,
    }
}

/// Lazily initialized 13-tap Jimenez downsample pipeline for opt-in planar reflection filter mips.
struct PlanarBlurResources {
    bgl: wgpu::BindGroupLayout,
    sampler: Option<wgpu::Sampler>,
    pipeline: wgpu::RenderPipeline,
}

impl PlanarBlurResources {
    fn new(device: &wgpu::Device, filterable_hdr: bool) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("scrim-planar-blur-shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../planar_blur.wgsl").into()),
        });
        let (bgl, sampler, entry_point) = if filterable_hdr {
            let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("scrim-planar-blur-linear-bgl"),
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
                label: Some("scrim-planar-blur-linear-sampler"),
                address_mode_u: wgpu::AddressMode::ClampToEdge,
                address_mode_v: wgpu::AddressMode::ClampToEdge,
                address_mode_w: wgpu::AddressMode::ClampToEdge,
                mag_filter: wgpu::FilterMode::Linear,
                min_filter: wgpu::FilterMode::Linear,
                mipmap_filter: wgpu::MipmapFilterMode::Nearest,
                ..wgpu::SamplerDescriptor::default()
            });
            (bgl, Some(sampler), "fs_planar_downsample_linear")
        } else {
            let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("scrim-planar-blur-load-bgl"),
                entries: &[wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                }],
            });
            (bgl, None, "fs_planar_downsample_load")
        };

        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("scrim-planar-blur-layout"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("scrim-planar-blur-pipeline"),
            layout: Some(&pl),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_planar_blur"),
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
                module: &shader,
                entry_point: Some(entry_point),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba16Float,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });
        Self {
            bgl,
            sampler,
            pipeline,
        }
    }

    fn build_mip_bind_groups(
        &self,
        device: &wgpu::Device,
        color_mip_views: &[wgpu::TextureView],
    ) -> Vec<wgpu::BindGroup> {
        let mut bgs = Vec::with_capacity(color_mip_views.len().saturating_sub(1));
        for src_view in color_mip_views
            .iter()
            .take(color_mip_views.len().saturating_sub(1))
        {
            let bg = if let Some(sampler) = self.sampler.as_ref() {
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("scrim-planar-blur-src-bg"),
                    layout: &self.bgl,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: wgpu::BindingResource::TextureView(src_view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::Sampler(sampler),
                        },
                    ],
                })
            } else {
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("scrim-planar-blur-src-bg"),
                    layout: &self.bgl,
                    entries: &[wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(src_view),
                    }],
                })
            };
            bgs.push(bg);
        }
        bgs
    }
}

/// Outcome of [`PlanarReflectionState::ensure_size`].
#[derive(Clone, Copy, Debug)]
pub(super) struct PlanarResizeChange {
    pub(super) targets_resized: bool,
    pub(super) blur_pipeline_built: bool,
}

/// Lazily initialized GPU targets, mirrored `FrontFace::Cw` pipelines, staging buffer,
/// and optional roughness-filter mip chain for horizontal planar reflections (`Issue #66`, `#159`).
pub(super) struct PlanarReflectionState {
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) mip_levels: u32,
    _color_tex: wgpu::Texture,
    pub(super) color_view: wgpu::TextureView,
    pub(super) color_mip_views: Vec<wgpu::TextureView>,
    _depth_tex: wgpu::Texture,
    pub(super) depth_view: wgpu::TextureView,
    /// Two-slot uniform staging buffer (`slot 0 = mirrored camera`, `slot 1 = main camera`).
    pub(super) uniform_staging_buf: wgpu::Buffer,
    pub(super) sky_pipeline: wgpu::RenderPipeline,
    pub(super) opaque_pipeline: wgpu::RenderPipeline,
    pub(super) translucent_pipeline: wgpu::RenderPipeline,
    /// `@group(1)` bind group used during Pass 0r whose `@binding(5)` always points to the
    /// `1×1` fallback texture to prevent read/write texture hazards while rendering into mip 0.
    pub(super) reflection_pass_shadow_bg: wgpu::BindGroup,
    /// Lazily created blur pipeline when `mip_levels > 1` (`None` when `filter_mips == 0`).
    blur: Option<PlanarBlurResources>,
    /// Per-source-mip bind groups (`mip_src_bgs[m]` binds mip `m` to downsample into mip `m + 1`).
    mip_src_bgs: Vec<wgpu::BindGroup>,
}

impl PlanarReflectionState {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(
        device: &wgpu::Device,
        scene_shader: &wgpu::ShaderModule,
        frame_bgl: &wgpu::BindGroupLayout,
        shadow_bgl: &wgpu::BindGroupLayout,
        material_bgl: &wgpu::BindGroupLayout,
        reflection_pass_shadow_bg: wgpu::BindGroup,
        width: u32,
        height: u32,
        mip_levels: u32,
        filterable_hdr: bool,
    ) -> Self {
        let mip_levels = mip_levels.max(1);
        let targets = create_reflection_targets(device, width, height, mip_levels);
        let (blur, mip_src_bgs) = if mip_levels > 1 {
            let blur = PlanarBlurResources::new(device, filterable_hdr);
            let bgs = blur.build_mip_bind_groups(device, &targets.color_mip_views);
            (Some(blur), bgs)
        } else {
            (None, Vec::new())
        };

        let uniform_staging_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("scrim-planar-reflection-uniform-staging"),
            size: (2 * size_of::<FrameUniformsGpu>()) as u64,
            usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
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

        let sky_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("scrim-planar-refl-sky-layout"),
            bind_group_layouts: &[Some(frame_bgl)],
            immediate_size: 0,
        });
        let sky_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("scrim-planar-refl-sky-pipeline"),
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
                depth_compare: Some(wgpu::CompareFunction::Always),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: scene_shader,
                entry_point: Some("fs_sky"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba16Float,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });

        let main_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("scrim-planar-refl-main-layout"),
            bind_group_layouts: &[Some(frame_bgl), Some(shadow_bgl), Some(material_bgl)],
            immediate_size: 0,
        });
        // `det(M_refl) = -1` reverses clip-space triangle winding, so `FrontFace::Cw`
        // preserves exact back-face culling for reflected meshes.
        let opaque_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("scrim-planar-refl-opaque-pipeline"),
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
                front_face: wgpu::FrontFace::Cw,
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
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: scene_shader,
                entry_point: Some("fs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba16Float,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });

        let translucent_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("scrim-planar-refl-translucent-pipeline"),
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
                front_face: wgpu::FrontFace::Cw,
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
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: scene_shader,
                entry_point: Some("fs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba16Float,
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

        Self {
            width,
            height,
            mip_levels,
            _color_tex: targets.color_tex,
            color_view: targets.color_view,
            color_mip_views: targets.color_mip_views,
            _depth_tex: targets.depth_tex,
            depth_view: targets.depth_view,
            uniform_staging_buf,
            sky_pipeline,
            opaque_pipeline,
            translucent_pipeline,
            reflection_pass_shadow_bg,
            blur,
            mip_src_bgs,
        }
    }

    /// Resizes reflection color/depth attachments or rebuilds the mip chain if
    /// `(width, height, mip_levels)` changed. Reports whether targets were recreated
    /// (requiring shadow bind-group refresh) and whether the lazy blur pipeline was built.
    pub(super) fn ensure_size(
        &mut self,
        device: &wgpu::Device,
        width: u32,
        height: u32,
        mip_levels: u32,
        filterable_hdr: bool,
    ) -> PlanarResizeChange {
        let mip_levels = mip_levels.max(1);
        if self.width == width && self.height == height && self.mip_levels == mip_levels {
            return PlanarResizeChange {
                targets_resized: false,
                blur_pipeline_built: false,
            };
        }
        let targets = create_reflection_targets(device, width, height, mip_levels);
        self.width = width;
        self.height = height;
        self.mip_levels = mip_levels;
        self._color_tex = targets.color_tex;
        self.color_view = targets.color_view;
        self.color_mip_views = targets.color_mip_views;
        self._depth_tex = targets.depth_tex;
        self.depth_view = targets.depth_view;
        let mut blur_pipeline_built = false;
        if mip_levels > 1 {
            if self.blur.is_none() {
                self.blur = Some(PlanarBlurResources::new(device, filterable_hdr));
                blur_pipeline_built = true;
            }
            let blur = self.blur.as_ref().expect("just initialized blur");
            self.mip_src_bgs = blur.build_mip_bind_groups(device, &self.color_mip_views);
        } else {
            self.mip_src_bgs.clear();
        }
        PlanarResizeChange {
            targets_resized: true,
            blur_pipeline_built,
        }
    }

    /// Encodes progressive 13-tap Jimenez downsample passes for mips `1..mip_levels`
    /// immediately after Pass 0r finishes rendering mip 0. No-op when `mip_levels <= 1`.
    pub(super) fn encode_filter_mips(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        gpu_rec: &mut Option<timing::ActiveSubmitTiming>,
        view: usize,
        label_passes: bool,
    ) {
        if self.mip_levels <= 1 {
            return;
        }
        let Some(blur) = self.blur.as_ref() else {
            return;
        };
        for mip in 1..self.mip_levels as usize {
            let timestamp_writes = gpu_rec
                .as_mut()
                .and_then(|t| t.next_pass_writes(format!("planar_reflection_mip_{mip}"), view));
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: label_passes.then_some("scrim-planar-reflection-mip-blur"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.color_mip_views[mip],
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
            pass.set_pipeline(&blur.pipeline);
            pass.set_bind_group(0, &self.mip_src_bgs[mip - 1], &[]);
            pass.draw(0..3, 0..1);
        }
    }
}
