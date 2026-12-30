//! Optional final occlusion cue. Borrow the main pass's instance, material
//! and skin bindings. No color copies or additional adapter features.
use super::{Camera, RenderConfig, Renderer, post_fx::make_sampleable_depth, skin};
use crate::OccludedHighlightConfig;

pub(super) struct Highlight {
    pub selected: wgpu::TextureView,
    /// Retained while `msaa_samples == 4` even when `occluded_highlight` flips `Some -> None`
    /// (matching `selected`) until `msaa_samples` reverts to `1` and calls
    /// [`Self::release_msaa_targets`].
    pub selected_msaa: Option<(u32, u32, wgpu::TextureView)>,
    pub selected_msaa_resolve_bg: Option<wgpu::BindGroup>,
    pub rigid: wgpu::RenderPipeline,
    pub skinned: Option<wgpu::RenderPipeline>,
    pub rigid_msaa: Option<wgpu::RenderPipeline>,
    pub skinned_msaa: Option<wgpu::RenderPipeline>,
    composite: wgpu::RenderPipeline,
    params: wgpu::Buffer,
}

impl Renderer {
    fn silhouette_pipeline(
        &self,
        skin_layout: Option<&wgpu::BindGroupLayout>,
        sample_count: u32,
    ) -> wgpu::RenderPipeline {
        let mut groups = vec![
            Some(&self.frame_bgl),
            Some(&self.shadow_bgl),
            Some(&self.textures.layout),
        ];
        let mut buffers = vec![Some(skin::vertex_layout_base())];
        let vertex = if let Some(layout) = skin_layout {
            groups.push(Some(layout));
            buffers.push(Some(skin::vertex_layout_skin()));
            "vs_main_skin"
        } else {
            "vs_main"
        };
        buffers.push(Some(skin::vertex_layout_lightmap_uv()));
        let (layout_label, pipeline_label) = if sample_count == 4 {
            (
                "scrim-highlight-depth-msaa4-layout",
                "scrim-highlight-depth-msaa4",
            )
        } else {
            ("scrim-highlight-depth-layout", "scrim-highlight-depth")
        };
        let layout = self
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(layout_label),
                bind_group_layouts: &groups,
                immediate_size: 0,
            });
        self.device
            .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(pipeline_label),
                layout: Some(&layout),
                vertex: wgpu::VertexState {
                    module: &self.scene_shader,
                    entry_point: Some(vertex),
                    compilation_options: Default::default(),
                    buffers: &buffers,
                },
                primitive: wgpu::PrimitiveState {
                    cull_mode: Some(wgpu::Face::Back),
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: wgpu::TextureFormat::Depth32Float,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(wgpu::CompareFunction::Less),
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: super::msaa::multisample_state(sample_count),
                fragment: Some(wgpu::FragmentState {
                    module: &self.scene_shader,
                    entry_point: Some("fs_selected_depth"),
                    compilation_options: Default::default(),
                    targets: &[],
                }),
                multiview_mask: None,
                cache: None,
            })
    }

    pub(super) fn prepare_highlight(
        &mut self,
        cfg: RenderConfig,
        skin: bool,
        msaa_active: bool,
    ) -> (usize, usize) {
        let mut pipelines_built = 0usize;
        let mut targets_resized = 0usize;
        if self.highlight.is_none() {
            let shader = self
                .device
                .create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("scrim-highlight"),
                    source: wgpu::ShaderSource::Wgsl(include_str!("../highlight.wgsl").into()),
                });
            let composite = self
                .device
                .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some("scrim-highlight-composite"),
                    layout: None,
                    vertex: wgpu::VertexState {
                        module: &shader,
                        entry_point: Some("vs_fullscreen"),
                        compilation_options: Default::default(),
                        buffers: &[],
                    },
                    primitive: Default::default(),
                    depth_stencil: None,
                    multisample: Default::default(),
                    fragment: Some(wgpu::FragmentState {
                        module: &shader,
                        entry_point: Some("fs_cue"),
                        compilation_options: Default::default(),
                        targets: &[Some(wgpu::ColorTargetState {
                            format: self.target_format,
                            blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                            write_mask: wgpu::ColorWrites::COLOR,
                        })],
                    }),
                    multiview_mask: None,
                    cache: None,
                });
            self.highlight = Some(Highlight {
                selected: make_sampleable_depth(&self.device, cfg.width, cfg.height),
                selected_msaa: None,
                selected_msaa_resolve_bg: None,
                rigid: self.silhouette_pipeline(None, 1),
                skinned: None,
                rigid_msaa: None,
                skinned_msaa: None,
                composite,
                params: self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("scrim-highlight-params"),
                    size: 32,
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }),
            });
            pipelines_built += 1;
            targets_resized += 1;
        }
        let skinned = if !msaa_active
            && skin
            && let Some(skin_state) = self.skin.as_ref()
            && self.highlight.as_ref().is_some_and(|h| h.skinned.is_none())
        {
            Some(self.silhouette_pipeline(Some(&skin_state.bgl), 1))
        } else {
            None
        };
        let rigid_msaa = if msaa_active
            && self
                .highlight
                .as_ref()
                .is_some_and(|h| h.rigid_msaa.is_none())
        {
            Some(self.silhouette_pipeline(None, 4))
        } else {
            None
        };
        let skinned_msaa = if msaa_active
            && skin
            && let Some(skin_state) = self.skin.as_ref()
            && self
                .highlight
                .as_ref()
                .is_some_and(|h| h.skinned_msaa.is_none())
        {
            Some(self.silhouette_pipeline(Some(&skin_state.bgl), 4))
        } else {
            None
        };
        let need_msaa_target = msaa_active
            && self.highlight.as_ref().is_some_and(|h| {
                h.selected_msaa_resolve_bg.is_none()
                    || !h
                        .selected_msaa
                        .as_ref()
                        .is_some_and(|(w, ht, _)| *w == cfg.width && *ht == cfg.height)
            });
        let new_msaa_target = if need_msaa_target {
            let view = super::msaa::make_msaa4_depth_view(
                &self.device,
                "scrim-highlight-selected-msaa4",
                cfg.width,
                cfg.height,
            );
            let bg = self
                .msaa
                .as_ref()
                .expect("msaa state initialized before highlight")
                .create_depth_resolve_bg(&self.device, "scrim-highlight-depth-resolve-bg", &view);
            Some(((cfg.width, cfg.height, view), bg))
        } else {
            None
        };
        if let Some(h) = self.highlight.as_mut() {
            if let Some(pipe) = skinned {
                h.skinned = Some(pipe);
                pipelines_built += 1;
            }
            if let Some(pipe) = rigid_msaa {
                h.rigid_msaa = Some(pipe);
                pipelines_built += 1;
            }
            if let Some(pipe) = skinned_msaa {
                h.skinned_msaa = Some(pipe);
                pipelines_built += 1;
            }
            if (h.selected.texture().width(), h.selected.texture().height())
                != (cfg.width, cfg.height)
            {
                h.selected = make_sampleable_depth(&self.device, cfg.width, cfg.height);
                targets_resized += 1;
            }
            if msaa_active {
                if let Some((target, bg)) = new_msaa_target {
                    h.selected_msaa = Some(target);
                    h.selected_msaa_resolve_bg = Some(bg);
                    targets_resized += 1;
                }
            } else {
                h.release_msaa_targets();
            }
        }
        (pipelines_built, targets_resized)
    }
}

impl Highlight {
    pub(super) fn release_msaa_targets(&mut self) -> bool {
        let had_any = self.selected_msaa.is_some() || self.selected_msaa_resolve_bg.is_some();
        self.selected_msaa = None;
        self.selected_msaa_resolve_bg = None;
        had_any
    }

    #[cfg(test)]
    pub(super) fn has_msaa_targets(&self) -> bool {
        self.selected_msaa.is_some() || self.selected_msaa_resolve_bg.is_some()
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn composite(
        &self,
        renderer: &Renderer,
        encoder: &mut wgpu::CommandEncoder,
        scene: &wgpu::TextureView,
        target: &wgpu::TextureView,
        camera: &Camera,
        cue: &OccludedHighlightConfig,
        timestamp_writes: Option<wgpu::RenderPassTimestampWrites<'_>>,
    ) {
        let [r, g, b] = cue.color;
        let params = [
            r,
            g,
            b,
            cue.opacity,
            camera.near,
            camera.far,
            cue.depth_threshold,
            f32::from(renderer.target_format.has_srgb_suffix()),
        ];
        renderer
            .queue
            .write_buffer(&self.params, 0, bytemuck::cast_slice(&params));
        let bg = renderer
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("scrim-highlight"),
                layout: &self.composite.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.params.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(scene),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(&self.selected),
                    },
                ],
            });
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: renderer.label_passes.then_some("scrim-highlight-composite"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: target,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                },
            })],
            timestamp_writes,
            ..Default::default()
        });
        pass.set_pipeline(&self.composite);
        pass.set_bind_group(0, &bg, &[]);
        pass.draw(0..3, 0..1);
    }
}
