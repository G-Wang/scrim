//! Optional depth priming within the existing HDR geometry passes.
//! The primed depth is an upper bound, never the final surface depth.
//! See proofs/Headroom.lean for the strict Less and tie argument.
use super::{DrawItem, GpuMesh, Renderer, RunEmitter, skin};
use crate::mesh::Aabb;
use std::collections::BTreeMap;

#[cfg(test)]
mod tests;

#[derive(Default)]
pub(super) struct Priming {
    pub(super) enabled: bool,
    pub(super) main: Option<wgpu::RenderPipeline>,
    pub(super) mirror: Option<wgpu::RenderPipeline>,
}

/// Maximal contiguous color batch, starting at a visible opaque instance.
/// An alpha cutoff is not part of the texture key, so check the whole run
/// before priming. Reuse the same boundaries to avoid fragmenting batches.
pub(super) fn opaque_end(items: &[DrawItem], visible: &[bool], start: usize) -> usize {
    let first = &items[start];
    let mut j = start + 1;
    while let Some(next) = items.get(j) {
        if !visible[next.idx as usize]
            || next.translucent
            || next.idx != first.idx + (j - start) as u32
            || next.is_custom != first.is_custom
            || next.key != first.key
            || next.skin_palette != first.skin_palette
            || next.surface_shader != first.surface_shader
            || next.mat_key != first.mat_key
        {
            break;
        }
        j += 1;
    }
    j
}

#[derive(Clone, Copy)]
pub(super) struct Mirror {
    pub plane_y: f32,
    pub side: f32,
    pub bias: f32,
}

impl Mirror {
    // Interpolated heights alone can hide cancellation between opposite
    // sides of a very large triangle. Require the whole box to clear the
    // plane too. The fragment shader separately checks transform scale.
    fn retained(self, b: Aabb) -> bool {
        let y = if self.side > 0.0 { b.min.y } else { b.max.y };
        let distance = (y - self.plane_y) * self.side + self.bias;
        let scale = b.min.y.abs() + b.max.y.abs() + self.plane_y.abs();
        distance.is_finite() && distance > 0.0001 + 0.000008 * scale
    }
}

// Unknown world bounds stay visible for diagnostics, but cannot serve as
// evidence of an occluder. Skin and translucency are constant over a run.
fn eligible(batch: &[DrawItem], bounds: &[Option<Aabb>], mirror: Option<Mirror>) -> bool {
    batch.iter().all(|item| {
        !item.translucent
            && item.skin_palette.is_none()
            && !item.alpha_masked
            && bounds[item.idx as usize].is_some_and(|b| mirror.is_none_or(|m| m.retained(b)))
    })
}

impl Renderer {
    /// Whether guarded depth priming is enabled. Defaults to false on all adapters.
    /// Eligible HDR geometry and the camera determine whether a draw is issued.
    pub fn depth_priming_enabled(&self) -> bool {
        self.priming.enabled
    }

    /// Toggle guarded depth priming for HDR camera and planar reflection
    /// passes. Both desktop runners and standalone renderers start with it
    /// disabled. Excludes skinned, translucent and cutout
    /// batches, plus billboards with a custom surface shader.
    ///
    /// Try this for expensive fragment shading with substantial overdraw. It
    /// submits additional geometry and can slow down sparse or vertex-heavy
    /// scenes. Derivative-dependent shading may vary on Metal. Simulation and
    /// frame IR are unchanged. Set this before [`Self::warm_passes`] to
    /// prepare the pipelines outside the first frame. Disable for reference
    /// captures or if profiling shows a regression. Pass 1 depth priming is
    /// automatically skipped while `msaa_samples == 4` is active (because
    /// pixel-center `@builtin(frag_depth)` cannot safely upper-bound sloped
    /// per-subsample depths), while `1×` Pass 0r planar reflection priming
    /// still runs.
    pub fn set_depth_priming_enabled(&mut self, enabled: bool) {
        self.priming.enabled = enabled;
    }

    pub(super) fn depth_bound_pipeline(&self, mirrored: bool) -> wgpu::RenderPipeline {
        let layout = self
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("scrim-depth-bound-layout"),
                bind_group_layouts: &[Some(&self.frame_bgl)],
                immediate_size: 0,
            });
        self.device
            .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(if mirrored {
                    "scrim-depth-bound-mirror"
                } else {
                    "scrim-depth-bound"
                }),
                layout: Some(&layout),
                vertex: wgpu::VertexState {
                    // Identical @invariant positions, culling and depth convention.
                    module: &self.scene_shader,
                    entry_point: Some("vs_main"),
                    compilation_options: Default::default(),
                    buffers: &[
                        Some(skin::vertex_layout_base()),
                        Some(skin::vertex_layout_lightmap_uv()),
                    ],
                },
                primitive: wgpu::PrimitiveState {
                    front_face: if mirrored {
                        wgpu::FrontFace::Cw
                    } else {
                        wgpu::FrontFace::Ccw
                    },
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
                multisample: Default::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &self.scene_shader,
                    entry_point: Some("scrim_hook_fs_bound"),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: wgpu::TextureFormat::Rgba16Float,
                        blend: None,
                        write_mask: wgpu::ColorWrites::empty(),
                    })],
                }),
                multiview_mask: None,
                cache: None,
            })
    }

    pub(super) fn prime_depth(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        items: &[DrawItem],
        visible: &[bool],
        pending: &BTreeMap<String, GpuMesh>,
        bounds: &[Option<Aabb>],
        mirror: Option<Mirror>,
    ) -> usize {
        let mirrored = mirror.is_some();
        if !self.priming.enabled {
            return 0;
        }
        let mut emitter = None;
        let mut i = 0;
        while let Some(first) = items.get(i) {
            if !visible[first.idx as usize] || first.translucent {
                i += 1;
                continue;
            }
            let end = opaque_end(items, visible, i);
            let batch = &items[i..end];
            i = end;
            // A spliced shader can shadow a builtin used to orient a
            // billboard (e.g. inverseSqrt), changing vertex coverage.
            // Mesh kind and shader are constant within each color run.
            // Use the exact billboard flag uploaded before these passes.
            if (first.surface_shader.is_some()
                && self.inst_shadow[first.idx as usize].billboard[0] > 0.5)
                || !eligible(batch, bounds, mirror)
            {
                continue;
            }
            let Some(mesh) = self.lookup_mesh(first, pending) else {
                continue;
            };
            let bound = emitter.get_or_insert_with(|| {
                let cache = if mirrored {
                    &self.priming.mirror
                } else {
                    &self.priming.main
                };
                let pipeline = cache.as_ref().expect("HDR priming pipeline prepared");
                RunEmitter::new(
                    pipeline,
                    None,
                    None,
                    &self.frame_bg,
                    None,
                    &self.textures,
                    None,
                    None,
                    0,
                    true,
                )
            });
            bound.emit(
                pass,
                mesh,
                None,
                None,
                first.mat_key,
                first.idx,
                items[end - 1].idx + 1,
            );
        }
        emitter.map_or(0, |bound| bound.draws)
    }
}
