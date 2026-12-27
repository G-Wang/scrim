//! Zero-`wgpu` renderer backend seam reserving slots for optional native
//! Metal / Vulkan backends without coupling game or simulation crates to `wgpu`.
//!
//! Because [`Frame`], [`PreparedFrame`], and [`RenderedImage`] are pure data types
//! compiled even under `--no-default-features`, any future opt-in native backend
//! crate (for example, raw Metal or raw Vulkan) can implement [`FrameRenderer`]
//! against the exact same Render IR and visual QA harness while keeping the default
//! Scrim workspace `#![forbid(unsafe_code)]`.

use crate::image::RenderedImage;
use crate::ir::{Frame, PreparedFrame};
use scrim_core::Error;
use serde::{Deserialize, Serialize};

/// Identifies the concrete backend executing [`FrameRenderer`] submissions.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RendererBackendKind {
    /// Default portable `wgpu` backend (`#![forbid(unsafe_code)]`).
    Wgpu,
    /// Reserved slot for a future opt-in native Metal backend crate.
    NativeMetal,
    /// Reserved slot for a future opt-in native Vulkan backend crate.
    NativeVulkan,
}

/// Backend-agnostic, zero-`wgpu` frame rendering interface.
///
/// Implementations consume the exact same validated [`Frame`] / [`PreparedFrame`]
/// IR and return tightly-packed RGBA8 [`RenderedImage`] outputs without mutating
/// simulation state or perturbing `ir_hash()`.
pub trait FrameRenderer {
    /// Backend family executing this renderer.
    fn backend_kind(&self) -> RendererBackendKind;

    /// Offscreen capture target dimensions `(width, height)` in pixels.
    fn target_dimensions(&self) -> (u32, u32);

    /// Validates and renders `frame` at [`Self::target_dimensions`].
    fn render(&mut self, frame: &Frame) -> Result<RenderedImage, Error> {
        self.render_prepared(&PreparedFrame::prepare(frame)?)
    }

    /// Renders a previously validated [`PreparedFrame`] without re-walking posed bounds.
    fn render_prepared(&mut self, prepared: &PreparedFrame<'_>) -> Result<RenderedImage, Error>;
}

#[cfg(feature = "gpu")]
impl FrameRenderer for crate::renderer::Renderer {
    #[inline]
    fn backend_kind(&self) -> RendererBackendKind {
        RendererBackendKind::Wgpu
    }

    #[inline]
    fn target_dimensions(&self) -> (u32, u32) {
        let cfg = self.config();
        (cfg.width, cfg.height)
    }

    #[inline]
    fn render(&mut self, frame: &Frame) -> Result<RenderedImage, Error> {
        crate::renderer::Renderer::render(self, frame)
    }

    #[inline]
    fn render_prepared(&mut self, prepared: &PreparedFrame<'_>) -> Result<RenderedImage, Error> {
        crate::renderer::Renderer::render_prepared(self, prepared)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct StubNativeBackend {
        kind: RendererBackendKind,
        dims: (u32, u32),
        calls: usize,
    }

    impl FrameRenderer for StubNativeBackend {
        fn backend_kind(&self) -> RendererBackendKind {
            self.kind
        }

        fn target_dimensions(&self) -> (u32, u32) {
            self.dims
        }

        fn render_prepared(
            &mut self,
            prepared: &PreparedFrame<'_>,
        ) -> Result<RenderedImage, Error> {
            self.calls += 1;
            let _ = prepared.ir_hash();
            let (w, h) = self.dims;
            RenderedImage::new(w, h, vec![0u8; (w * h * 4) as usize])
        }
    }

    fn render_via_dyn(r: &mut dyn FrameRenderer, frame: &Frame) -> Result<RenderedImage, Error> {
        r.render(frame)
    }

    #[test]
    fn frame_renderer_seam_is_object_safe_and_validates_without_wgpu() {
        let mut stub = StubNativeBackend {
            kind: RendererBackendKind::NativeMetal,
            dims: (16, 12),
            calls: 0,
        };
        assert_eq!(stub.backend_kind(), RendererBackendKind::NativeMetal);
        assert_eq!(stub.target_dimensions(), (16, 12));

        let ok = render_via_dyn(&mut stub, &Frame::default()).unwrap();
        assert_eq!((ok.width(), ok.height()), (16, 12));
        assert_eq!(stub.calls, 1);

        // Default `FrameRenderer::render` validates before calling `render_prepared`.
        let mut bad = Frame::default();
        bad.camera.fov_y_deg = 0.0;
        let err = render_via_dyn(&mut stub, &bad).unwrap_err();
        assert_eq!(err.code, "E-RENDER");
        assert_eq!(stub.calls, 1);

        // Reserved enum variants order deterministically in BTreeSet and round-trip via serde.
        let ordered: std::collections::BTreeSet<RendererBackendKind> = [
            RendererBackendKind::NativeVulkan,
            RendererBackendKind::Wgpu,
            RendererBackendKind::NativeMetal,
            RendererBackendKind::Wgpu,
        ]
        .into_iter()
        .collect();
        assert_eq!(
            ordered.into_iter().collect::<Vec<_>>(),
            vec![
                RendererBackendKind::Wgpu,
                RendererBackendKind::NativeMetal,
                RendererBackendKind::NativeVulkan,
            ]
        );

        for (kind, expected_json) in [
            (RendererBackendKind::Wgpu, "\"wgpu\""),
            (RendererBackendKind::NativeMetal, "\"native_metal\""),
            (RendererBackendKind::NativeVulkan, "\"native_vulkan\""),
        ] {
            let json = serde_json::to_string(&kind).unwrap();
            assert_eq!(json, expected_json);
            let back: RendererBackendKind = serde_json::from_str(&json).unwrap();
            assert_eq!(back, kind);
        }
    }

    #[cfg(feature = "gpu")]
    #[test]
    fn wgpu_renderer_implements_frame_renderer_trait_with_byte_exact_parity() {
        use crate::renderer::{BackendPref, RenderConfig, Renderer};

        let mut renderer = Renderer::new(RenderConfig {
            width: 32,
            height: 24,
            shadow_size: 256,
            backend: if cfg!(target_os = "macos") {
                BackendPref::Auto
            } else {
                BackendPref::Software
            },
        })
        .unwrap();

        let frame = Frame::default();
        let direct = renderer.render(&frame).unwrap();
        let dyn_backend: &mut dyn FrameRenderer = &mut renderer;
        assert_eq!(dyn_backend.backend_kind(), RendererBackendKind::Wgpu);
        assert_eq!(dyn_backend.target_dimensions(), (32, 24));
        let via_trait = dyn_backend.render(&frame).unwrap();
        assert_eq!(via_trait.rgba(), direct.rgba());

        let prepared = PreparedFrame::prepare(&frame).unwrap();
        let via_prepared = dyn_backend.render_prepared(&prepared).unwrap();
        assert_eq!(via_prepared.rgba(), direct.rgba());
    }
}
