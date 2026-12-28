use super::*;
use crate::{
    ContactTile, Instance, RenderConfig, RenderedImage, Renderer, ViewRenderStats, contact_sheet,
};
use serde::Serialize;

/// Metadata for one image in a capture. Pixel hashes belong to the rendering
/// backend. Use the IR hashes to check camera and extraction parity across hosts.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct ViewMetadata {
    pub tick: u64,
    pub elapsed_s: f64,
    pub view_name: String,
    pub source_ir_hash: String,
    pub view_ir_hash: String,
    /// Sorted distinct IDs, including when the context remains visible.
    pub matched_ids: Vec<u64>,
    pub selection_world_aabb: Aabb,
    pub camera: Camera,
    pub pixel_hash: String,
    /// Per-view geometry and shadow draw counts for this rendered view.
    pub render_stats: ViewRenderStats,
}

/// Images and metadata share sample-major, then view-major order.
#[derive(Debug)]
pub struct MultiviewOutput {
    pub images: Vec<RenderedImage>,
    pub metadata: Vec<ViewMetadata>,
    pub sheet: RenderedImage,
}

/// A bounded capture session. Holds only configuration, metadata and pixels
/// between calls. Simulation and frame extraction remain with the caller.
#[derive(Debug)]
pub struct MultiviewCapture {
    cfg: MultiviewConfig,
    images: Vec<RenderedImage>,
    metadata: Vec<ViewMetadata>,
}

impl MultiviewCapture {
    /// Preflight all limits without acquiring a device.
    pub fn new(cfg: MultiviewConfig) -> Result<Self, Error> {
        cfg.validate()?;
        RenderConfig {
            width: cfg.width,
            height: cfg.height,
            ..Default::default()
        }
        .validate()?;
        Ok(Self {
            cfg,
            images: Vec::new(),
            metadata: Vec::new(),
        })
    }

    /// Render all views from a shared frame. Each sample does one validation,
    /// scene upload and shadow pass. Ticks and elapsed times may repeat but
    /// must not decrease. The renderer's dimensions must match the config.
    /// On error no part of this sample is committed. The caller can retry.
    pub fn capture_frame(&mut self, renderer: &mut Renderer, frame: &Frame) -> Result<(), Error> {
        let r = renderer.config();
        if (r.width, r.height) != (self.cfg.width, self.cfg.height) {
            return Err(render_err(format!(
                "multiview needs a {}x{} renderer, received {}x{}",
                self.cfg.width, self.cfg.height, r.width, r.height
            )));
        }
        self.capture_with_stats(frame, |prepared, instances, cameras| {
            let images = renderer.render_views_prepared(prepared, instances, cameras)?;
            let stats = renderer
                .last_render_stats()
                .ok_or_else(|| render_err("renderer did not record render stats"))?
                .per_view
                .clone();
            Ok((images, stats))
        })
    }

    #[cfg(test)]
    fn capture(
        &mut self,
        frame: &Frame,
        draw: impl FnOnce(
            &PreparedFrame<'_>,
            &[Instance],
            &[Camera],
        ) -> Result<Vec<RenderedImage>, Error>,
    ) -> Result<(), Error> {
        self.capture_with_stats(frame, |prepared, instances, cameras| {
            let images = draw(prepared, instances, cameras)?;
            let stats = vec![ViewRenderStats::default(); images.len()];
            Ok((images, stats))
        })
    }

    fn capture_with_stats(
        &mut self,
        frame: &Frame,
        draw: impl FnOnce(
            &PreparedFrame<'_>,
            &[Instance],
            &[Camera],
        ) -> Result<(Vec<RenderedImage>, Vec<ViewRenderStats>), Error>,
    ) -> Result<(), Error> {
        if self.images.len() / self.cfg.views.len() >= self.cfg.max_ticks {
            return Err(render_err(format!(
                "multiview max_ticks={} reached",
                self.cfg.max_ticks
            )));
        }
        if let Some(last) = self.metadata.last()
            && frame.tick < last.tick
        {
            return Err(render_err(format!(
                "multiview tick {} precedes {}",
                frame.tick, last.tick
            )));
        }
        if let Some(last) = self.metadata.last()
            && frame.elapsed_s < last.elapsed_s
        {
            return Err(render_err(format!(
                "multiview elapsed_s {} precedes {}",
                frame.elapsed_s, last.elapsed_s
            )));
        }
        let prepared = PreparedFrame::prepare(frame)?;
        let source = prepared.ir_hash();
        let selection = self.cfg.resolve_prepared(&prepared)?;
        let filtered = self.cfg.isolate.then(|| {
            frame
                .instances
                .iter()
                .filter(|i| selection.matched_ids.binary_search(&i.id).is_ok())
                .cloned()
                .collect::<Vec<_>>()
        });
        let instances = filtered.as_deref().unwrap_or(&frame.instances);
        let (images, per_view_stats) = draw(&prepared, instances, &selection.cameras)
            .map_err(|e| render_err(format!("multiview tick {}: {}", frame.tick, e.message)))?;
        if images.len() != selection.cameras.len() {
            return Err(render_err(format!(
                "expected {} camera images at tick {}, received {}",
                selection.cameras.len(),
                frame.tick,
                images.len()
            )));
        }
        if per_view_stats.len() != selection.cameras.len() {
            return Err(render_err(format!(
                "expected {} camera render stats at tick {}, received {}",
                selection.cameras.len(),
                frame.tick,
                per_view_stats.len()
            )));
        }
        for (((view, camera), image), render_stats) in self
            .cfg
            .views
            .iter()
            .zip(selection.cameras)
            .zip(images)
            .zip(per_view_stats)
        {
            let view_ir_hash = frame.ir_hash_with(&camera, instances);
            let meta = ViewMetadata {
                tick: frame.tick,
                elapsed_s: frame.elapsed_s,
                view_name: view.name.clone(),
                source_ir_hash: source.clone(),
                view_ir_hash,
                matched_ids: selection.matched_ids.clone(),
                selection_world_aabb: selection.selection_world_aabb,
                camera,
                pixel_hash: image.metrics().pixel_hash,
                render_stats,
            };
            self.images.push(image);
            self.metadata.push(meta);
        }
        Ok(())
    }

    /// Finish after any positive number of samples up to the configured limit.
    /// Each caption starts with the 1-based tile number. Very narrow tiles
    /// (width <= 19) may truncate even the number. The sheet uses a 5x7 ASCII
    /// font with case folding. Metadata always retains the exact name and tick.
    pub fn finish(self) -> Result<MultiviewOutput, Error> {
        if self.images.is_empty() {
            return Err(render_err("multiview has no captured frames"));
        }
        let tiles = self
            .images
            .iter()
            .zip(&self.metadata)
            .enumerate()
            .map(|(i, (image, m))| ContactTile {
                label: format!("{:02} T={} {}", i + 1, m.tick, m.view_name),
                image,
            })
            .collect::<Vec<_>>();
        let sheet = contact_sheet(&tiles, self.cfg.cols, self.cfg.pad)?;
        Ok(MultiviewOutput {
            images: self.images,
            metadata: self.metadata,
            sheet,
        })
    }
}

#[cfg(test)]
mod tests;
