use super::*;
use crate::{ContactTile, Instance, RenderConfig, RenderedImage, Renderer, contact_sheet};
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

    /// Render all configured views of one frame. A repeated tick is valid.
    /// The renderer's dimensions must match the config. On any error the
    /// caller gets the untouched frame back and may retry the same sample.
    pub fn capture_frame(
        &mut self,
        renderer: &mut Renderer,
        frame: &mut Frame,
    ) -> Result<(), Error> {
        let r = renderer.config();
        if (r.width, r.height) != (self.cfg.width, self.cfg.height) {
            return Err(render_err(format!(
                "multiview needs a {}x{} renderer, received {}x{}",
                self.cfg.width, self.cfg.height, r.width, r.height
            )));
        }
        self.capture(frame, |view| renderer.render(view))
    }

    fn capture(
        &mut self,
        frame: &mut Frame,
        mut draw: impl FnMut(&Frame) -> Result<RenderedImage, Error>,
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
        let source = frame.ir_hash()?;
        let selection = self.cfg.resolve_validated(frame)?;
        let filtered = self.cfg.isolate.then(|| {
            frame
                .instances
                .iter()
                .filter(|i| selection.matched_ids.binary_search(&i.id).is_ok())
                .cloned()
                .collect()
        });
        let restore = Restore::new(frame, filtered);
        let mut pending = Vec::with_capacity(self.cfg.views.len());
        for (view, camera) in self.cfg.views.iter().zip(selection.cameras) {
            restore.frame.camera = camera;
            let view_ir_hash = restore.frame.ir_hash()?;
            let image = draw(restore.frame).map_err(|e| {
                render_err(format!(
                    "multiview {:?}, tick {}: {}",
                    view.name, restore.frame.tick, e.message
                ))
            })?;
            let meta = ViewMetadata {
                tick: restore.frame.tick,
                elapsed_s: restore.frame.elapsed_s,
                view_name: view.name.clone(),
                source_ir_hash: source.clone(),
                view_ir_hash,
                matched_ids: selection.matched_ids.clone(),
                selection_world_aabb: selection.selection_world_aabb,
                camera: restore.frame.camera.clone(),
                pixel_hash: image.metrics().pixel_hash,
            };
            pending.push((image, meta));
        }
        drop(restore);
        for (image, meta) in pending {
            self.images.push(image);
            self.metadata.push(meta);
        }
        Ok(())
    }

    /// Finish after any positive number of samples up to the configured limit.
    /// Each caption starts with the 1-based tile number. Very narrow tiles
    /// truncate labels. The full name and tick are always in the metadata.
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

// The original instance vector retains its allocation and ordering. The only
// copied draws are the selected instances once per isolated sample. Mesh and
// texture registries stay in place for every view, including failure paths.
struct Restore<'a> {
    frame: &'a mut Frame,
    camera: Camera,
    instances: Option<Vec<Instance>>,
}

impl<'a> Restore<'a> {
    fn new(frame: &'a mut Frame, filtered: Option<Vec<Instance>>) -> Self {
        let camera = std::mem::take(&mut frame.camera);
        let instances = filtered.map(|v| std::mem::replace(&mut frame.instances, v));
        Self {
            frame,
            camera,
            instances,
        }
    }
}

impl Drop for Restore<'_> {
    fn drop(&mut self) {
        self.frame.camera = std::mem::take(&mut self.camera);
        if let Some(original) = self.instances.take() {
            self.frame.instances = original;
        }
    }
}

#[cfg(test)]
mod tests;
