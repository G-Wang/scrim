//! Lazily initialized horizontal planar reflection (`y = plane_y`) math and GPU state.
//!
//! Renders a per-camera mirrored linear HDR (`Rgba16Float`) reflection pass using
//! `FrontFace::Cw` pipelines (compensating for `det(M_refl) = -1`), receiver exclusion,
//! frustum + clip-plane culling, and `@group(1) @binding(5)` non-filterable `textureLoad`
//! sampling with zero MRT, zero extra samplers, and zero raised WebGPU limits.

use super::*;
use crate::ir::PlanarReflectionConfig;
use crate::mesh::Aabb;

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

fn create_reflection_targets(
    device: &wgpu::Device,
    width: u32,
    height: u32,
) -> (
    wgpu::Texture,
    wgpu::TextureView,
    wgpu::Texture,
    wgpu::TextureView,
) {
    let size = wgpu::Extent3d {
        width,
        height,
        depth_or_array_layers: 1,
    };
    let color_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("scrim-planar-reflection-color"),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba16Float,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let color_view = color_tex.create_view(&wgpu::TextureViewDescriptor::default());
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
    (color_tex, color_view, depth_tex, depth_view)
}

/// Lazily initialized GPU targets, mirrored `FrontFace::Cw` pipelines, and staging buffer
/// for horizontal planar reflections (`Issue #66`).
pub(super) struct PlanarReflectionState {
    pub(super) width: u32,
    pub(super) height: u32,
    _color_tex: wgpu::Texture,
    pub(super) color_view: wgpu::TextureView,
    _depth_tex: wgpu::Texture,
    pub(super) depth_view: wgpu::TextureView,
    /// Two-slot uniform staging buffer (`slot 0 = mirrored camera`, `slot 1 = main camera`).
    pub(super) uniform_staging_buf: wgpu::Buffer,
    pub(super) sky_pipeline: wgpu::RenderPipeline,
    pub(super) opaque_pipeline: wgpu::RenderPipeline,
    pub(super) translucent_pipeline: wgpu::RenderPipeline,
    /// `@group(1)` bind group used during Pass 0r whose `@binding(5)` always points to the
    /// `1×1` fallback texture to prevent read/write texture hazards while rendering into `color_view`.
    pub(super) reflection_pass_shadow_bg: wgpu::BindGroup,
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
    ) -> Self {
        let (_color_tex, color_view, _depth_tex, depth_view) =
            create_reflection_targets(device, width, height);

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
                buffers: &[Some(vertex_layout.clone())],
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
                buffers: &[Some(vertex_layout)],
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
            _color_tex,
            color_view,
            _depth_tex,
            depth_view,
            uniform_staging_buf,
            sky_pipeline,
            opaque_pipeline,
            translucent_pipeline,
            reflection_pass_shadow_bg,
        }
    }

    /// Resizes reflection color/depth attachments if `(width, height)` changed.
    /// Returns `true` when targets were recreated (requiring shadow bind group refresh).
    pub(super) fn ensure_size(&mut self, device: &wgpu::Device, width: u32, height: u32) -> bool {
        if self.width == width && self.height == height {
            return false;
        }
        let (color_tex, color_view, depth_tex, depth_view) =
            create_reflection_targets(device, width, height);
        self.width = width;
        self.height = height;
        self._color_tex = color_tex;
        self.color_view = color_view;
        self._depth_tex = depth_tex;
        self.depth_view = depth_view;
        true
    }
}
