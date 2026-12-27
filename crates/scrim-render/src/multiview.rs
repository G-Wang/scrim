//! Inspect a sequence from multiple views with one caller extraction per tick.
//!
//! [`MultiviewConfig::resolve`] works without a GPU. With the `gpu` feature,
//! feed frames to `MultiviewCapture::capture_frame` in nondecreasing tick order.
//! The caller owns simulation time, replay and which instances to inspect.
//!
//! ```
//! use scrim_render::{Camera, InstanceSelection, MultiviewConfig, ViewSpec, ViewCamera};
//! let cfg = MultiviewConfig {
//!     selection: InstanceSelection::IdRange(100..=199),
//!     isolate: true,
//!     views: vec![ViewSpec { name: "world".into(), camera: ViewCamera::Absolute(Camera::default()) }],
//!     width: 640, height: 360, cols: 1, pad: 2, max_ticks: 4,
//! };
//! cfg.validate()?;
//! # Ok::<(), scrim_core::Error>(())
//! ```
//!
//! ```no_run
//! # #[cfg(feature="gpu")]
//! # fn record(cfg: scrim_render::MultiviewConfig, renderer: &mut scrim_render::Renderer,
//! #   frames: &mut [scrim_render::Frame]) -> Result<(), scrim_core::Error> {
//! let mut capture = scrim_render::MultiviewCapture::new(cfg)?;
//! for frame in frames {
//!     capture.capture_frame(renderer, frame)?;
//! }
//! let out = capture.finish()?;
//! out.sheet.write_png(std::path::Path::new("views.png"))?;
//! # Ok(()) }
//! ```
use crate::{Aabb, Camera, Frame, MAX_INSTANCES, Primitive, contact_sheet_dimensions, render_err};
use scrim_core::{Error, glam::Vec3};
use std::{
    collections::{BTreeMap, BTreeSet},
    ops::RangeInclusive,
};

/// Maximum tiles across all views and ticks of a clip or multiview capture.
pub const MAX_CLIP_FRAMES: usize = 64;
/// Maximum retained raw RGBA tile data in a single capture (256 MiB).
pub const MAX_CLIP_BUFFER_BYTES: usize = 256 * 1024 * 1024;

/// Select by stable instance ID. All instances with a matching ID are included,
/// in their original order. Labels carry no selection semantics.
#[derive(Clone, Debug)]
pub enum InstanceSelection {
    /// A non-empty set. Every requested ID must exist in each source frame.
    Ids(Vec<u64>),
    /// Inclusive interval. At least one ID in the interval must exist.
    IdRange(RangeInclusive<u64>),
}

/// Placement is resolved relative to the original frame on every capture.
#[derive(Clone, Debug)]
pub enum ViewCamera {
    Absolute(Camera),
    /// Both offsets are in world units from the selection's world AABB center.
    SelectionOffset {
        eye_offset: Vec3,
        target_offset: Vec3,
        up: Vec3,
        fov_y_deg: f32,
        near: f32,
        far: f32,
    },
}

/// A unique, nonempty display name and a camera placement.
#[derive(Clone, Debug)]
pub struct ViewSpec {
    pub name: String,
    pub camera: ViewCamera,
}

/// Bound the complete capture before drawing. Sheet order is tick-major, then
/// view order. Set `cols` to the view count for a row per sampled tick.
#[derive(Clone, Debug)]
pub struct MultiviewConfig {
    pub selection: InstanceSelection,
    /// Draw just the matching instances, with the original environment and lights.
    pub isolate: bool,
    pub views: Vec<ViewSpec>,
    /// Maximum calls that can succeed, including repeated ticks.
    pub max_ticks: usize,
    pub width: u32,
    pub height: u32,
    pub cols: u32,
    pub pad: u32,
}

/// Results for one tick in the same order as the configured views.
#[derive(Clone, Debug, PartialEq)]
pub struct ResolvedViews {
    /// Sorted distinct IDs. All matching draws contribute to the bounds.
    pub matched_ids: Vec<u64>,
    pub selection_world_aabb: Aabb,
    pub cameras: Vec<Camera>,
}

impl ViewSpec {
    fn at(&self, center: Vec3, w: u32, h: u32) -> Result<Camera, Error> {
        let c = match &self.camera {
            ViewCamera::Absolute(c) => c.clone(),
            &ViewCamera::SelectionOffset {
                eye_offset,
                target_offset,
                up,
                fov_y_deg,
                near,
                far,
            } => Camera {
                eye: center + eye_offset,
                target: center + target_offset,
                up,
                fov_y_deg,
                near,
                far,
            },
        };
        c.validate()
            .map_err(|e| render_err(format!("view {:?}: {}", self.name, e.message)))?;
        if !c.view_projection(w, h).is_finite() {
            return Err(render_err(format!(
                "view {:?} has a non-finite projection",
                self.name
            )));
        }
        Ok(c)
    }
}

impl MultiviewConfig {
    /// Check budgets, ID syntax and cameras before allocating any images.
    /// The sheet is budgeted separately at full capacity, including labels.
    /// CPU resolution can exceed the GPU tile dimensions. When drawing,
    /// `MultiviewCapture::new` also enforces the renderer dimension limit.
    pub fn validate(&self) -> Result<(), Error> {
        let n = self
            .max_ticks
            .checked_mul(self.views.len())
            .filter(|n| (1..=MAX_CLIP_FRAMES).contains(n))
            .ok_or_else(|| {
                render_err(format!(
                    "multiview needs 1..={MAX_CLIP_FRAMES} total tiles (max_ticks × views)"
                ))
            })?;
        let (w, h) = (self.width, self.height);
        let bytes = u64::from(w) * u64::from(h);
        if bytes > MAX_CLIP_BUFFER_BYTES as u64 / (4 * n as u64) {
            return Err(render_err(format!(
                "multiview {n} tiles at {w}x{h} exceed MAX_CLIP_BUFFER_BYTES ({MAX_CLIP_BUFFER_BYTES})"
            )));
        }
        contact_sheet_dimensions(n, w, h, self.cols, self.pad)?;
        match &self.selection {
            InstanceSelection::Ids(ids) if ids.is_empty() || ids.len() > MAX_INSTANCES => {
                return Err(render_err(format!(
                    "select 1..={MAX_INSTANCES} instance IDs"
                )));
            }
            InstanceSelection::IdRange(r) if r.is_empty() => {
                return Err(render_err(format!("empty instance ID range {r:?}")));
            }
            _ => {}
        }
        let mut names = BTreeSet::new();
        for view in &self.views {
            if view.name.trim().is_empty()
                || view.name.len() > 128
                || view.name.chars().any(char::is_control)
            {
                return Err(render_err(
                    "multiview names need 1..=128 bytes of display text",
                ));
            }
            if !names.insert(&view.name) {
                return Err(render_err(format!("duplicate view name {:?}", view.name)));
            }
            view.at(Vec3::ZERO, w, h)?;
        }
        Ok(())
    }

    /// Resolve every camera and union all selected bounds without changing
    /// the source. Missing IDs are sorted and reported in a single error.
    pub fn resolve(&self, frame: &Frame) -> Result<ResolvedViews, Error> {
        self.validate()?;
        frame.validate()?;
        self.resolve_validated(frame)
    }

    fn resolve_validated(&self, frame: &Frame) -> Result<ResolvedViews, Error> {
        let mut ids = BTreeSet::new();
        match &self.selection {
            InstanceSelection::Ids(wanted) => {
                let mut missing = BTreeSet::from_iter(wanted.iter().copied());
                for inst in &frame.instances {
                    if missing.remove(&inst.id) {
                        ids.insert(inst.id);
                    }
                }
                if !missing.is_empty() {
                    return Err(render_err(format!("missing instance IDs: {missing:?}")));
                }
            }
            InstanceSelection::IdRange(r) => {
                ids.extend(
                    frame
                        .instances
                        .iter()
                        .map(|i| i.id)
                        .filter(|id| r.contains(id)),
                );
                if ids.is_empty() {
                    return Err(render_err(format!("no instance IDs in {r:?}")));
                }
            }
        }
        // Scan each referenced custom vertex buffer only once, even if an
        // instance repeats the same mesh many times with different transforms.
        let mut cache = BTreeMap::new();
        let mut bounds = None::<Aabb>;
        for inst in frame.instances.iter().filter(|i| ids.contains(&i.id)) {
            let b = if let Primitive::Custom(key) = &inst.mesh {
                let local = match cache.entry(key.as_str()) {
                    std::collections::btree_map::Entry::Occupied(e) => *e.get(),
                    std::collections::btree_map::Entry::Vacant(e) => {
                        *e.insert(frame.custom_meshes[key].local_aabb()?)
                    }
                };
                let b = inst.world_aabb(local);
                if !b.min.is_finite() || !b.max.is_finite() {
                    return Err(render_err(format!(
                        "instance {} has non-finite bounds",
                        inst.id
                    )));
                }
                b
            } else {
                frame.instance_world_aabb(inst)?
            };
            bounds = Some(bounds.map_or(b, |a| a.union(b)));
        }
        let selection_world_aabb = bounds.ok_or_else(|| render_err("no matching instances"))?;
        let pivot = selection_world_aabb.min * 0.5 + selection_world_aabb.max * 0.5;
        let cameras = self
            .views
            .iter()
            .map(|v| v.at(pivot, self.width, self.height))
            .collect::<Result<_, _>>()?;
        Ok(ResolvedViews {
            matched_ids: ids.into_iter().collect(),
            selection_world_aabb,
            cameras,
        })
    }
}

#[cfg(feature = "gpu")]
mod capture;
#[cfg(feature = "gpu")]
pub use capture::{MultiviewCapture, MultiviewOutput, ViewMetadata};

#[cfg(test)]
mod tests;
