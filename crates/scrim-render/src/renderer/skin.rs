//! Lazily initialized GPU linear-blend skinning pipelines and dynamic-UBO palette uploader.
//!
//! Uses a single 16 KiB dynamic uniform binding (`256 × 64 B`, exact fit for WebGPU
//! `downlevel_defaults()` with zero raised `required_limits`), packed once per
//! `draw_views` call and shared across shadow, opaque, translucent, HDR, and
//! `MultiviewCapture` passes.

use crate::ir::{Frame, Instance, render_err};
use crate::mesh::{MAX_SKIN_BONES, SkinInfluence, Vertex};
use scrim_core::Error;
use std::collections::{BTreeMap, BTreeSet};
use std::mem::size_of;
use std::num::NonZeroU64;

/// Size in bytes of one bound skin matrix palette window (`256 * mat4x4<f32>` = 16 KiB).
pub(super) const SKIN_UBO_BYTES: u64 = (MAX_SKIN_BONES as u64) * 64;
const _: () = assert!(SKIN_UBO_BYTES == 16_384);

const BASE_ATTRS: [wgpu::VertexAttribute; 3] = wgpu::vertex_attr_array![
    0 => Float32x3,
    1 => Float32x3,
    2 => Float32x2,
];

const SKIN_ATTRS: [wgpu::VertexAttribute; 2] = wgpu::vertex_attr_array![
    3 => Uint16x4,
    4 => Float32x4,
];

const LIGHTMAP_UV_ATTRS: [wgpu::VertexAttribute; 1] = wgpu::vertex_attr_array![
    5 => Float32x2,
];

pub(super) fn vertex_layout_base() -> wgpu::VertexBufferLayout<'static> {
    wgpu::VertexBufferLayout {
        array_stride: size_of::<Vertex>() as wgpu::BufferAddress,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &BASE_ATTRS,
    }
}

pub(super) fn vertex_layout_skin() -> wgpu::VertexBufferLayout<'static> {
    wgpu::VertexBufferLayout {
        array_stride: size_of::<SkinInfluence>() as wgpu::BufferAddress,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &SKIN_ATTRS,
    }
}

pub(super) fn vertex_layout_lightmap_uv() -> wgpu::VertexBufferLayout<'static> {
    wgpu::VertexBufferLayout {
        array_stride: size_of::<[f32; 2]>() as wgpu::BufferAddress,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &LIGHTMAP_UV_ATTRS,
    }
}

pub(super) fn create_skin_bgl(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("scrim-skin-bgl"),
        entries: &[wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::VERTEX,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: true,
                min_binding_size: NonZeroU64::new(SKIN_UBO_BYTES),
            },
            count: None,
        }],
    })
}

/// Lazily initialized skinned rendering pipelines (zero startup cost for static scenes).
pub(super) struct SkinState {
    pub(super) bgl: wgpu::BindGroupLayout,
    pub(super) shadow_pipeline: wgpu::RenderPipeline,
    pub(super) shadow_mask_pipeline: wgpu::RenderPipeline,
    pub(super) opaque_pipeline: wgpu::RenderPipeline,
    pub(super) translucent_pipeline: wgpu::RenderPipeline,
    pub(super) transparent_translucent_pipeline: Option<wgpu::RenderPipeline>,
    pub(super) hdr_opaque_pipeline: Option<wgpu::RenderPipeline>,
    pub(super) hdr_translucent_pipeline: Option<wgpu::RenderPipeline>,
    pub(super) refl_hdr_opaque_pipeline: Option<wgpu::RenderPipeline>,
    pub(super) refl_hdr_translucent_pipeline: Option<wgpu::RenderPipeline>,
    pub(super) msaa_opaque_pipeline: Option<wgpu::RenderPipeline>,
    pub(super) msaa_translucent_pipeline: Option<wgpu::RenderPipeline>,
    pub(super) msaa_transparent_translucent_pipeline: Option<wgpu::RenderPipeline>,
    pub(super) msaa_hdr_opaque_pipeline: Option<wgpu::RenderPipeline>,
    pub(super) msaa_hdr_translucent_pipeline: Option<wgpu::RenderPipeline>,
}

impl SkinState {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(
        device: &wgpu::Device,
        bgl: wgpu::BindGroupLayout,
        scene_shader: &wgpu::ShaderModule,
        shadow_mask_shader: &wgpu::ShaderModule,
        frame_bgl: &wgpu::BindGroupLayout,
        shadow_bgl: &wgpu::BindGroupLayout,
        material_bgl: &wgpu::BindGroupLayout,
        target_format: wgpu::TextureFormat,
    ) -> Self {
        let shadow_skin_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("scrim-shadow-skin-shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shadow_skin.wgsl").into()),
        });

        let buffers = [Some(vertex_layout_base()), Some(vertex_layout_skin())];

        let shadow_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("scrim-shadow-skin-layout"),
            bind_group_layouts: &[Some(frame_bgl), Some(&bgl)],
            immediate_size: 0,
        });
        let shadow_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("scrim-shadow-skin-pipeline"),
            layout: Some(&shadow_pl),
            vertex: wgpu::VertexState {
                module: &shadow_skin_shader,
                entry_point: Some("vs_shadow_skin"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &buffers,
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

        let shadow_mask_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("scrim-shadow-mask-skin-layout"),
            bind_group_layouts: &[Some(frame_bgl), Some(material_bgl), Some(&bgl)],
            immediate_size: 0,
        });
        let shadow_mask_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("scrim-shadow-mask-skin-pipeline"),
            layout: Some(&shadow_mask_pl),
            vertex: wgpu::VertexState {
                module: shadow_mask_shader,
                entry_point: Some("vs_shadow_mask_skin"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &buffers,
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
                module: shadow_mask_shader,
                entry_point: Some("fs_shadow_mask"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[],
            }),
            multiview_mask: None,
            cache: None,
        });

        let (opaque_pipeline, translucent_pipeline) = create_main_skin_pipelines(
            device,
            scene_shader,
            frame_bgl,
            shadow_bgl,
            material_bgl,
            &bgl,
            target_format,
            wgpu::FrontFace::Ccw,
            "scrim-skin",
            1,
        );

        Self {
            bgl,
            shadow_pipeline,
            shadow_mask_pipeline,
            opaque_pipeline,
            translucent_pipeline,
            transparent_translucent_pipeline: None,
            hdr_opaque_pipeline: None,
            hdr_translucent_pipeline: None,
            refl_hdr_opaque_pipeline: None,
            refl_hdr_translucent_pipeline: None,
            msaa_opaque_pipeline: None,
            msaa_translucent_pipeline: None,
            msaa_transparent_translucent_pipeline: None,
            msaa_hdr_opaque_pipeline: None,
            msaa_hdr_translucent_pipeline: None,
        }
    }

    pub(super) fn ensure_transparent_translucent_pipeline(
        &mut self,
        device: &wgpu::Device,
        scene_shader: &wgpu::ShaderModule,
        frame_bgl: &wgpu::BindGroupLayout,
        shadow_bgl: &wgpu::BindGroupLayout,
        material_bgl: &wgpu::BindGroupLayout,
        target_format: wgpu::TextureFormat,
    ) -> bool {
        if self.transparent_translucent_pipeline.is_some() {
            return false;
        }
        let main_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("scrim-skin-transparent-main-layout"),
            bind_group_layouts: &[
                Some(frame_bgl),
                Some(shadow_bgl),
                Some(material_bgl),
                Some(&self.bgl),
            ],
            immediate_size: 0,
        });
        self.transparent_translucent_pipeline = Some(create_skin_translucent_pipeline(
            device,
            &main_pl,
            scene_shader,
            target_format,
            wgpu::FrontFace::Ccw,
            "scrim-skin-transparent",
            true,
            1,
        ));
        true
    }

    pub(super) fn ensure_hdr_pipelines(
        &mut self,
        device: &wgpu::Device,
        scene_shader: &wgpu::ShaderModule,
        frame_bgl: &wgpu::BindGroupLayout,
        shadow_bgl: &wgpu::BindGroupLayout,
        material_bgl: &wgpu::BindGroupLayout,
    ) -> bool {
        if self.hdr_opaque_pipeline.is_some() {
            return false;
        }
        let (opaque, translucent) = create_main_skin_pipelines(
            device,
            scene_shader,
            frame_bgl,
            shadow_bgl,
            material_bgl,
            &self.bgl,
            wgpu::TextureFormat::Rgba16Float,
            wgpu::FrontFace::Ccw,
            "scrim-hdr-skin",
            1,
        );
        self.hdr_opaque_pipeline = Some(opaque);
        self.hdr_translucent_pipeline = Some(translucent);
        true
    }

    pub(super) fn ensure_reflection_pipelines(
        &mut self,
        device: &wgpu::Device,
        scene_shader: &wgpu::ShaderModule,
        frame_bgl: &wgpu::BindGroupLayout,
        shadow_bgl: &wgpu::BindGroupLayout,
        material_bgl: &wgpu::BindGroupLayout,
    ) -> bool {
        if self.refl_hdr_opaque_pipeline.is_some() {
            return false;
        }
        let (opaque, translucent) = create_main_skin_pipelines(
            device,
            scene_shader,
            frame_bgl,
            shadow_bgl,
            material_bgl,
            &self.bgl,
            wgpu::TextureFormat::Rgba16Float,
            wgpu::FrontFace::Cw,
            "scrim-refl-skin",
            1,
        );
        self.refl_hdr_opaque_pipeline = Some(opaque);
        self.refl_hdr_translucent_pipeline = Some(translucent);
        true
    }

    pub(super) fn ensure_msaa_sdr_pipelines(
        &mut self,
        device: &wgpu::Device,
        scene_shader: &wgpu::ShaderModule,
        frame_bgl: &wgpu::BindGroupLayout,
        shadow_bgl: &wgpu::BindGroupLayout,
        material_bgl: &wgpu::BindGroupLayout,
        target_format: wgpu::TextureFormat,
    ) -> bool {
        if self.msaa_opaque_pipeline.is_some() {
            return false;
        }
        let (opaque, translucent) = create_main_skin_pipelines(
            device,
            scene_shader,
            frame_bgl,
            shadow_bgl,
            material_bgl,
            &self.bgl,
            target_format,
            wgpu::FrontFace::Ccw,
            "scrim-msaa4-skin",
            4,
        );
        self.msaa_opaque_pipeline = Some(opaque);
        self.msaa_translucent_pipeline = Some(translucent);
        true
    }

    pub(super) fn ensure_msaa_transparent_translucent_pipeline(
        &mut self,
        device: &wgpu::Device,
        scene_shader: &wgpu::ShaderModule,
        frame_bgl: &wgpu::BindGroupLayout,
        shadow_bgl: &wgpu::BindGroupLayout,
        material_bgl: &wgpu::BindGroupLayout,
        target_format: wgpu::TextureFormat,
    ) -> bool {
        if self.msaa_transparent_translucent_pipeline.is_some() {
            return false;
        }
        let main_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("scrim-msaa4-skin-transparent-main-layout"),
            bind_group_layouts: &[
                Some(frame_bgl),
                Some(shadow_bgl),
                Some(material_bgl),
                Some(&self.bgl),
            ],
            immediate_size: 0,
        });
        self.msaa_transparent_translucent_pipeline = Some(create_skin_translucent_pipeline(
            device,
            &main_pl,
            scene_shader,
            target_format,
            wgpu::FrontFace::Ccw,
            "scrim-msaa4-skin-transparent",
            true,
            4,
        ));
        true
    }

    pub(super) fn ensure_msaa_hdr_pipelines(
        &mut self,
        device: &wgpu::Device,
        scene_shader: &wgpu::ShaderModule,
        frame_bgl: &wgpu::BindGroupLayout,
        shadow_bgl: &wgpu::BindGroupLayout,
        material_bgl: &wgpu::BindGroupLayout,
    ) -> bool {
        if self.msaa_hdr_opaque_pipeline.is_some() {
            return false;
        }
        let (opaque, translucent) = create_main_skin_pipelines(
            device,
            scene_shader,
            frame_bgl,
            shadow_bgl,
            material_bgl,
            &self.bgl,
            wgpu::TextureFormat::Rgba16Float,
            wgpu::FrontFace::Ccw,
            "scrim-msaa4-hdr-skin",
            4,
        );
        self.msaa_hdr_opaque_pipeline = Some(opaque);
        self.msaa_hdr_translucent_pipeline = Some(translucent);
        true
    }
}

#[allow(clippy::too_many_arguments)]
fn create_main_skin_pipelines(
    device: &wgpu::Device,
    scene_shader: &wgpu::ShaderModule,
    frame_bgl: &wgpu::BindGroupLayout,
    shadow_bgl: &wgpu::BindGroupLayout,
    material_bgl: &wgpu::BindGroupLayout,
    skin_bgl: &wgpu::BindGroupLayout,
    format: wgpu::TextureFormat,
    front_face: wgpu::FrontFace,
    prefix: &str,
    sample_count: u32,
) -> (wgpu::RenderPipeline, wgpu::RenderPipeline) {
    let buffers = [
        Some(vertex_layout_base()),
        Some(vertex_layout_skin()),
        Some(vertex_layout_lightmap_uv()),
    ];
    let main_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(&format!("{prefix}-main-layout")),
        bind_group_layouts: &[
            Some(frame_bgl),
            Some(shadow_bgl),
            Some(material_bgl),
            Some(skin_bgl),
        ],
        immediate_size: 0,
    });
    let opaque = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(&format!("{prefix}-opaque-pipeline")),
        layout: Some(&main_pl),
        vertex: wgpu::VertexState {
            module: scene_shader,
            entry_point: Some("vs_main_skin"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: &buffers,
        },
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            strip_index_format: None,
            front_face,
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
        multisample: super::msaa::multisample_state(sample_count),
        fragment: Some(wgpu::FragmentState {
            module: scene_shader,
            entry_point: Some("fs_main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format,
                blend: Some(wgpu::BlendState::REPLACE),
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        multiview_mask: None,
        cache: None,
    });

    let translucent = create_skin_translucent_pipeline(
        device,
        &main_pl,
        scene_shader,
        format,
        front_face,
        prefix,
        false,
        sample_count,
    );

    (opaque, translucent)
}

#[allow(clippy::too_many_arguments)]
fn create_skin_translucent_pipeline(
    device: &wgpu::Device,
    main_pl: &wgpu::PipelineLayout,
    scene_shader: &wgpu::ShaderModule,
    format: wgpu::TextureFormat,
    front_face: wgpu::FrontFace,
    prefix: &str,
    transparent_background: bool,
    sample_count: u32,
) -> wgpu::RenderPipeline {
    let buffers = [
        Some(vertex_layout_base()),
        Some(vertex_layout_skin()),
        Some(vertex_layout_lightmap_uv()),
    ];
    let alpha_blend = if transparent_background {
        wgpu::BlendComponent {
            src_factor: wgpu::BlendFactor::One,
            dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
            operation: wgpu::BlendOperation::Add,
        }
    } else {
        wgpu::BlendComponent {
            src_factor: wgpu::BlendFactor::Zero,
            dst_factor: wgpu::BlendFactor::One,
            operation: wgpu::BlendOperation::Add,
        }
    };
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(&format!("{prefix}-translucent-pipeline")),
        layout: Some(main_pl),
        vertex: wgpu::VertexState {
            module: scene_shader,
            entry_point: Some("vs_main_skin"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: &buffers,
        },
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            strip_index_format: None,
            front_face,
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
        multisample: super::msaa::multisample_state(sample_count),
        fragment: Some(wgpu::FragmentState {
            module: scene_shader,
            entry_point: Some("fs_main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format,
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

/// Validated, pre-aligned dynamic UBO packing plan computed before mutating renderer state.
pub(super) struct SkinUploadPlan {
    pub(super) offsets: BTreeMap<u64, u32>,
    pub(super) total_bytes: u64,
    pub(super) staging_len: usize,
}

impl SkinUploadPlan {
    /// Plans dynamic uniform offsets for all distinct skin palettes referenced by `instances`,
    /// validating against device limits up front.
    pub(super) fn build(
        device: &wgpu::Device,
        frame: &Frame,
        instances: &[Instance],
    ) -> Result<Option<Self>, Error> {
        let referenced: BTreeSet<u64> = instances
            .iter()
            .filter_map(|inst| inst.skin_palette)
            .collect();
        Self::build_for_palettes(device, frame, referenced)
    }

    /// Plans dynamic uniform offsets for an explicit set of referenced skin palette keys,
    /// validating against device limits up front.
    pub(super) fn build_for_palettes(
        device: &wgpu::Device,
        frame: &Frame,
        referenced: BTreeSet<u64>,
    ) -> Result<Option<Self>, Error> {
        if referenced.is_empty() {
            return Ok(None);
        }
        let limits = device.limits();
        if limits.max_uniform_buffer_binding_size < SKIN_UBO_BYTES {
            return Err(render_err(format!(
                "GPU skinning requires max_uniform_buffer_binding_size >= {SKIN_UBO_BYTES}, device reports {}",
                limits.max_uniform_buffer_binding_size
            )));
        }
        if limits.max_bind_groups < 4 {
            return Err(render_err(format!(
                "GPU skinning requires max_bind_groups >= 4, device reports {}",
                limits.max_bind_groups
            )));
        }
        if limits.max_dynamic_uniform_buffers_per_pipeline_layout < 1 {
            return Err(render_err(format!(
                "GPU skinning requires max_dynamic_uniform_buffers_per_pipeline_layout >= 1, device reports {}",
                limits.max_dynamic_uniform_buffers_per_pipeline_layout
            )));
        }
        if limits.max_uniform_buffers_per_shader_stage < 2 {
            return Err(render_err(format!(
                "GPU skinning requires max_uniform_buffers_per_shader_stage >= 2, device reports {}",
                limits.max_uniform_buffers_per_shader_stage
            )));
        }
        if limits.max_vertex_buffers < 2 {
            return Err(render_err(format!(
                "GPU skinning requires max_vertex_buffers >= 2, device reports {}",
                limits.max_vertex_buffers
            )));
        }
        if limits.max_vertex_attributes < 5 {
            return Err(render_err(format!(
                "GPU skinning requires max_vertex_attributes >= 5, device reports {}",
                limits.max_vertex_attributes
            )));
        }
        let align = u64::from(limits.min_uniform_buffer_offset_alignment.max(1));
        let mut offsets = BTreeMap::new();
        let mut cursor = 0u64;
        let mut last_offset = 0u64;
        for key in referenced {
            let pal = frame
                .skin_palettes
                .get(&key)
                .ok_or_else(|| render_err(format!("referenced skin_palette key {key} missing")))?;
            let off_u32 = u32::try_from(cursor).map_err(|_| {
                render_err(format!("skin palette offset {cursor} exceeds u32::MAX"))
            })?;
            offsets.insert(key, off_u32);
            last_offset = cursor;
            let raw_bytes = pal.byte_size() as u64;
            let padded = align_up(raw_bytes, align)
                .ok_or_else(|| render_err("skin palette dynamic uniform alignment overflow"))?;
            cursor = cursor
                .checked_add(padded)
                .ok_or_else(|| render_err("skin palette buffer size overflow"))?;
        }
        // WebGPU validates `dynamic_offset + binding_size (16 KiB) <= buffer.size` for every draw.
        let total_bytes = last_offset
            .checked_add(SKIN_UBO_BYTES)
            .ok_or_else(|| render_err("skin palette buffer size overflow"))?;
        if total_bytes > limits.max_buffer_size {
            return Err(render_err(format!(
                "packed skin palette buffer ({total_bytes} bytes) exceeds device max_buffer_size={}",
                limits.max_buffer_size
            )));
        }
        let staging_len = usize::try_from(total_bytes).map_err(|_| {
            render_err(format!(
                "packed skin palette buffer ({total_bytes} bytes) exceeds host address space"
            ))
        })?;
        Ok(Some(Self {
            offsets,
            total_bytes,
            staging_len,
        }))
    }

    pub(super) fn upload(
        self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        bgl: &wgpu::BindGroupLayout,
        frame: &Frame,
    ) -> SkinFrameUpload {
        let mut staging = vec![0u8; self.staging_len];
        for (&key, &offset) in &self.offsets {
            let pal = &frame.skin_palettes[&key];
            let raw: &[u8] = bytemuck::cast_slice(pal.matrices());
            let start = offset as usize;
            staging[start..start + raw.len()].copy_from_slice(raw);
        }
        let buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("scrim-skin-palettes-ubo"),
            size: self.total_bytes,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&buf, 0, &staging);
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("scrim-skin-palettes-bg"),
            layout: bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &buf,
                    offset: 0,
                    size: NonZeroU64::new(SKIN_UBO_BYTES),
                }),
            }],
        });
        SkinFrameUpload {
            bind_group,
            offsets: self.offsets,
        }
    }
}

pub(super) struct SkinFrameUpload {
    pub(super) bind_group: wgpu::BindGroup,
    pub(super) offsets: BTreeMap<u64, u32>,
}

fn align_up(value: u64, align: u64) -> Option<u64> {
    let rem = value % align;
    if rem == 0 {
        Some(value)
    } else {
        value.checked_add(align - rem)
    }
}
