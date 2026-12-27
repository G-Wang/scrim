//! GPU-ready, batch-merged deterministic UI display list (`UiDisplayList`).
//!
//! All quads are emitted in strict back-to-front painter's order with exact
//! scissor rectangles and [`TextureRef`] keys so both the built-in software
//! rasterizer (`raster.rs`) and future GPU backends consume identical draw calls.

use scrim_core::Error;

use crate::tree::{NodeId, UiRect};
use crate::{canon_f32, ui_err};

/// Maximum quads permitted in a single [`UiDisplayList`].
pub const MAX_DISPLAY_QUADS: usize = 65_536;
/// Maximum draw batches permitted in a single [`UiDisplayList`].
pub const MAX_DISPLAY_BATCHES: usize = 8_192;

/// Texture resource referenced by a [`UiBatch`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub enum TextureRef {
    #[default]
    None,
    FontAtlas,
    Image(u32),
    Canvas(u32),
}

/// Primitive shader/rasterizer mode for a [`UiQuad`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum QuadKind {
    #[default]
    Rect,
    Glyph,
    Image,
    Canvas,
    RadialRing,
}

/// Plain-old-data UI quad consumed by both software and GPU renderers.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct UiQuad {
    pub rect: UiRect,
    /// `[u0, v0, u1, v1]` normalized UV bounds (for `Glyph`, `Image`, `Canvas`).
    /// For `Glyph` quads, `param0` also stores the ASCII glyph index (`0..95`) so
    /// software rasterization can sample exact integer 5×7 pixels directly.
    pub uv: [f32; 4],
    pub fill: [u8; 4],
    pub border: [u8; 4],
    pub border_width: f32,
    pub corner_radius: f32,
    /// Kind-specific scalar 0 (`Glyph`: glyph index as f32; `RadialRing`: `start_angle_rad`).
    pub param0: f32,
    /// Kind-specific scalar 1 (`Glyph`: integer scale as f32; `RadialRing`: filled `sweep_rad`).
    pub param1: f32,
    /// Kind-specific scalar 2 (`RadialRing`: `thickness_px`).
    pub param2: f32,
    pub kind: QuadKind,
    pub node: NodeId,
}

/// Merged contiguous slice of [`UiQuad`]s sharing one `(scissor, texture)` state.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct UiBatch {
    pub scissor: UiRect,
    pub texture: TextureRef,
    pub quad_start: u32,
    pub quad_count: u32,
}

/// Complete deterministic display list produced by `UiEngine::update()`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct UiDisplayList {
    pub viewport_w: f32,
    pub viewport_h: f32,
    pub quads: Vec<UiQuad>,
    pub batches: Vec<UiBatch>,
    /// Canvas IDs whose `gen` advanced since the previous paint (for GPU texture upload).
    pub canvas_dirty: Vec<u32>,
}

impl UiDisplayList {
    pub fn with_preallocated_capacity() -> Self {
        Self {
            viewport_w: 0.0,
            viewport_h: 0.0,
            quads: Vec::with_capacity(512),
            batches: Vec::with_capacity(64),
            canvas_dirty: Vec::with_capacity(16),
        }
    }

    /// Clears quads, batches, and dirty canvas list without freeing capacity.
    #[inline]
    pub fn clear(&mut self, viewport_w: f32, viewport_h: f32) {
        self.viewport_w = canon_f32(viewport_w);
        self.viewport_h = canon_f32(viewport_h);
        self.quads.clear();
        self.batches.clear();
        self.canvas_dirty.clear();
    }

    /// Appends a quad and merges it into the trailing batch when `(scissor, texture)` matches.
    pub fn push_quad(
        &mut self,
        scissor: UiRect,
        texture: TextureRef,
        mut quad: UiQuad,
    ) -> Result<(), Error> {
        if self.quads.len() >= MAX_DISPLAY_QUADS {
            return Err(ui_err(format!(
                "UI display list exceeded MAX_DISPLAY_QUADS ({MAX_DISPLAY_QUADS})"
            )));
        }
        quad.border_width = canon_f32(quad.border_width);
        quad.corner_radius = canon_f32(quad.corner_radius);
        quad.param0 = canon_f32(quad.param0);
        quad.param1 = canon_f32(quad.param1);
        quad.param2 = canon_f32(quad.param2);
        for u in &mut quad.uv {
            *u = canon_f32(*u);
        }

        let idx = self.quads.len() as u32;
        self.quads.push(quad);

        if let Some(last) = self.batches.last_mut()
            && last.texture == texture
            && rect_bit_eq(last.scissor, scissor)
        {
            last.quad_count += 1;
            return Ok(());
        }

        if self.batches.len() >= MAX_DISPLAY_BATCHES {
            return Err(ui_err(format!(
                "UI display list exceeded MAX_DISPLAY_BATCHES ({MAX_DISPLAY_BATCHES})"
            )));
        }
        self.batches.push(UiBatch {
            scissor,
            texture,
            quad_start: idx,
            quad_count: 1,
        });
        Ok(())
    }
}

#[inline]
fn rect_bit_eq(a: UiRect, b: UiRect) -> bool {
    a.x.to_bits() == b.x.to_bits()
        && a.y.to_bits() == b.y.to_bits()
        && a.w.to_bits() == b.w.to_bits()
        && a.h.to_bits() == b.h.to_bits()
}
