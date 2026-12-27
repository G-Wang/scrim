//! Flat, deterministic UI node tree, 12 built-in widget kinds, 4 layout modes,
//! RGBA8 image/canvas asset stores, and CSR child index storage.

use scrim_core::Error;
use scrim_math::dmath;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

use crate::{canon_f32, ui_err};

/// Maximum nodes permitted in a [`UiTree`].
pub const MAX_UI_NODES: usize = 4096;
/// Maximum ancestor depth permitted in a [`UiTree`].
pub const MAX_UI_DEPTH: usize = 64;
/// Maximum direct children on a single container node.
pub const MAX_CHILDREN_PER_NODE: usize = 512;
/// Maximum UTF-8 bytes permitted in a single node text string.
pub const MAX_TEXT_BYTES: usize = 16 * 1024;
/// Cumulative UTF-8 string byte budget across all nodes in a [`UiTree`] (`4 MiB`),
/// guaranteeing serialized `SUID` snapshots stay strictly below `MAX_SNAPSHOT_BYTES`.
pub const MAX_TREE_TEXT_BYTES: usize = 4 * 1024 * 1024;
/// Maximum options permitted in a [`WidgetKind::Choice`].
pub const MAX_CHOICE_ITEMS: usize = 64;
/// Maximum UTF-8 bytes for a node's stable `key`.
pub const MAX_KEY_BYTES: usize = 128;
/// Maximum UTF-8 bytes for a node's bound `action`.
pub const MAX_ACTION_BYTES: usize = 128;
/// Maximum width or height (pixels) for a single image or canvas asset.
pub const MAX_ASSET_DIM: u32 = 4096;
/// Maximum RGBA8 byte length for a single image or canvas asset (`8 MiB`).
pub const MAX_ASSET_BYTES: usize = 8 * 1024 * 1024;
/// Cumulative RGBA8 byte budget across all image and canvas assets (`24 MiB`).
pub const MAX_TOTAL_ASSET_BYTES: usize = 24 * 1024 * 1024;
/// Maximum grid columns on [`Layout::Grid`].
pub const MAX_GRID_COLUMNS: u16 = 64;

/// Dense 0-based handle into [`UiTree::nodes`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct NodeId(pub u32);

impl NodeId {
    #[inline]
    pub const fn index(self) -> usize {
        self.0 as usize
    }
}

/// Axis-aligned rectangle in logical UI pixels (`x, y` top-left, `w, h >= 0`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct UiRect {
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
}

impl UiRect {
    #[inline]
    pub fn new(x: f32, y: f32, w: f32, h: f32) -> Self {
        Self {
            x: canon_f32(x),
            y: canon_f32(y),
            w: canon_f32(dmath::max(0.0, w)),
            h: canon_f32(dmath::max(0.0, h)),
        }
    }

    #[inline]
    pub fn right(self) -> f32 {
        self.x + self.w
    }

    #[inline]
    pub fn bottom(self) -> f32 {
        self.y + self.h
    }

    #[inline]
    pub fn center_x(self) -> f32 {
        self.x + self.w * 0.5
    }

    #[inline]
    pub fn center_y(self) -> f32 {
        self.y + self.h * 0.5
    }

    #[inline]
    pub fn is_empty(self) -> bool {
        self.w <= 0.0 || self.h <= 0.0
    }

    #[inline]
    pub fn contains_point(self, px: f32, py: f32) -> bool {
        !self.is_empty() && px >= self.x && px < self.right() && py >= self.y && py < self.bottom()
    }

    /// Computes the intersection rectangle of `self` and `other` (empty rect if disjoint).
    #[inline]
    pub fn intersect(self, other: Self) -> Self {
        let x0 = dmath::max(self.x, other.x);
        let y0 = dmath::max(self.y, other.y);
        let x1 = dmath::min(self.right(), other.right());
        let y1 = dmath::min(self.bottom(), other.bottom());
        if x1 <= x0 || y1 <= y0 {
            Self::new(x0, y0, 0.0, 0.0)
        } else {
            Self::new(x0, y0, x1 - x0, y1 - y0)
        }
    }
}

/// Container child placement mode (4 built-in layouts).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum Layout {
    #[default]
    Column,
    Row,
    Stack,
    Grid {
        columns: u16,
    },
}

/// Single-axis sizing policy.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub enum SizeSpec {
    #[default]
    Auto,
    Fixed(f32),
    Grow(f32),
}

/// Cross-axis alignment inside a container.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum Align {
    #[default]
    Start,
    Center,
    End,
    Stretch,
}

/// Main-axis justification inside `Column`/`Row` containers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum Justify {
    #[default]
    Start,
    Center,
    End,
    SpaceBetween,
}

/// All 12 built-in deterministic widget kinds.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum WidgetKind {
    Box,
    Label {
        text: String,
        scale: u8,
        wrap: bool,
    },
    Button {
        label: String,
        scale: u8,
    },
    Choice {
        options: Vec<String>,
        selected: u32,
        scale: u8,
    },
    Chip {
        label: String,
        selected: bool,
        scale: u8,
    },
    Check {
        label: String,
        checked: bool,
        scale: u8,
    },
    Slider {
        value: f32,
        min: f32,
        max: f32,
        step: f32,
    },
    Progress {
        value: f32,
    },
    Radial {
        value: f32,
        start_angle_rad: f32,
        sweep_rad: f32,
        thickness_px: f32,
    },
    Canvas {
        id: u32,
        width: u32,
        height: u32,
    },
    Image {
        id: u32,
        width: u32,
        height: u32,
    },
    Scroll {
        content_w: f32,
        content_h: f32,
        offset_x: f32,
        offset_y: f32,
        show_bar: bool,
    },
}

impl WidgetKind {
    /// Returns `true` for interactive widget kinds (`Button`, `Choice`, `Chip`, `Check`, `Slider`).
    #[inline]
    pub const fn is_interactive(&self) -> bool {
        matches!(
            self,
            Self::Button { .. }
                | Self::Choice { .. }
                | Self::Chip { .. }
                | Self::Check { .. }
                | Self::Slider { .. }
        )
    }

    /// Returns a stable kind name string for agent JSON introspection.
    #[inline]
    pub const fn kind_name(&self) -> &'static str {
        match self {
            Self::Box => "box",
            Self::Label { .. } => "label",
            Self::Button { .. } => "button",
            Self::Choice { .. } => "choice",
            Self::Chip { .. } => "chip",
            Self::Check { .. } => "check",
            Self::Slider { .. } => "slider",
            Self::Progress { .. } => "progress",
            Self::Radial { .. } => "radial",
            Self::Canvas { .. } => "canvas",
            Self::Image { .. } => "image",
            Self::Scroll { .. } => "scroll",
        }
    }

    /// Canonicalizes any `-0.0` floats inside the widget payload.
    pub fn canonicalize(&mut self) {
        match self {
            Self::Slider {
                value,
                min,
                max,
                step,
            } => {
                *value = canon_f32(*value);
                *min = canon_f32(*min);
                *max = canon_f32(*max);
                *step = canon_f32(*step);
            }
            Self::Progress { value } => {
                *value = canon_f32(*value);
            }
            Self::Radial {
                value,
                start_angle_rad,
                sweep_rad,
                thickness_px,
            } => {
                *value = canon_f32(*value);
                *start_angle_rad = canon_f32(*start_angle_rad);
                *sweep_rad = canon_f32(*sweep_rad);
                *thickness_px = canon_f32(*thickness_px);
            }
            Self::Scroll {
                content_w,
                content_h,
                offset_x,
                offset_y,
                ..
            } => {
                *content_w = canon_f32(*content_w);
                *content_h = canon_f32(*content_h);
                *offset_x = canon_f32(*offset_x);
                *offset_y = canon_f32(*offset_y);
            }
            _ => {}
        }
    }

    /// Validates widget payload invariants.
    pub fn validate(&self) -> Result<(), Error> {
        match self {
            Self::Box => Ok(()),
            Self::Label { text, scale, .. } => {
                if text.len() > MAX_TEXT_BYTES {
                    return Err(ui_err(format!(
                        "Label text length {} exceeds MAX_TEXT_BYTES ({MAX_TEXT_BYTES})",
                        text.len()
                    )));
                }
                check_scale("Label", *scale)
            }
            Self::Button { label, scale } => {
                if label.len() > MAX_TEXT_BYTES {
                    return Err(ui_err("Button label exceeds MAX_TEXT_BYTES"));
                }
                check_scale("Button", *scale)
            }
            Self::Choice {
                options,
                selected,
                scale,
            } => {
                if options.is_empty() || options.len() > MAX_CHOICE_ITEMS {
                    return Err(ui_err(format!(
                        "Choice options count {} out of range [1..={MAX_CHOICE_ITEMS}]",
                        options.len()
                    )));
                }
                for opt in options {
                    if opt.len() > MAX_TEXT_BYTES {
                        return Err(ui_err("Choice option text exceeds MAX_TEXT_BYTES"));
                    }
                }
                if (*selected as usize) >= options.len() {
                    return Err(ui_err(format!(
                        "Choice selected index {} out of range 0..{}",
                        selected,
                        options.len()
                    )));
                }
                check_scale("Choice", *scale)
            }
            Self::Chip { label, scale, .. } => {
                if label.len() > MAX_TEXT_BYTES {
                    return Err(ui_err("Chip label exceeds MAX_TEXT_BYTES"));
                }
                check_scale("Chip", *scale)
            }
            Self::Check { label, scale, .. } => {
                if label.len() > MAX_TEXT_BYTES {
                    return Err(ui_err("Check label exceeds MAX_TEXT_BYTES"));
                }
                check_scale("Check", *scale)
            }
            Self::Slider {
                value,
                min,
                max,
                step,
            } => {
                if !value.is_finite() || !min.is_finite() || !max.is_finite() || !step.is_finite() {
                    return Err(ui_err("Slider value/min/max/step must be finite"));
                }
                if *max <= *min {
                    return Err(ui_err(format!(
                        "Slider max ({max}) must be strictly greater than min ({min})"
                    )));
                }
                let span = *max - *min;
                if !span.is_finite() || span <= 0.0 {
                    return Err(ui_err(format!("Slider span ({max} - {min}) overflows f32")));
                }
                if *step < 0.0 || *step > span {
                    return Err(ui_err(format!(
                        "Slider step ({step}) out of range [0.0..={span}]"
                    )));
                }
                if *value < *min || *value > *max {
                    return Err(ui_err(format!(
                        "Slider value ({value}) out of range [{min}..={max}]"
                    )));
                }
                Ok(())
            }
            Self::Progress { value } => {
                if !value.is_finite() || *value < 0.0 || *value > 1.0 {
                    return Err(ui_err(format!(
                        "Progress value ({value}) out of range [0.0..=1.0]"
                    )));
                }
                Ok(())
            }
            Self::Radial {
                value,
                start_angle_rad,
                sweep_rad,
                thickness_px,
            } => {
                if !value.is_finite() || *value < 0.0 || *value > 1.0 {
                    return Err(ui_err(format!(
                        "Radial value ({value}) out of range [0.0..=1.0]"
                    )));
                }
                if !start_angle_rad.is_finite()
                    || start_angle_rad.abs() > core::f32::consts::TAU * 4.0
                    || !sweep_rad.is_finite()
                {
                    return Err(ui_err(format!(
                        "Radial start_angle_rad ({start_angle_rad}) must be finite and within [-4*TAU..=4*TAU]"
                    )));
                }
                if *sweep_rad <= 0.0 || *sweep_rad > core::f32::consts::TAU + 1e-3 {
                    return Err(ui_err(format!(
                        "Radial sweep_rad ({sweep_rad}) out of range (0.0..=TAU]"
                    )));
                }
                if !thickness_px.is_finite() || *thickness_px <= 0.0 || *thickness_px > 256.0 {
                    return Err(ui_err(format!(
                        "Radial thickness_px ({thickness_px}) out of range (0.0..=256.0]"
                    )));
                }
                Ok(())
            }
            Self::Canvas { width, height, .. } => check_asset_dims("Canvas", *width, *height),
            Self::Image { width, height, .. } => check_asset_dims("Image", *width, *height),
            Self::Scroll {
                content_w,
                content_h,
                offset_x,
                offset_y,
                ..
            } => {
                for (name, v) in [
                    ("content_w", *content_w),
                    ("content_h", *content_h),
                    ("offset_x", *offset_x),
                    ("offset_y", *offset_y),
                ] {
                    if !v.is_finite() || v < 0.0 || v > 1_000_000.0 {
                        return Err(ui_err(format!(
                            "Scroll.{name} ({v}) out of range [0.0..=1_000_000.0]"
                        )));
                    }
                }
                Ok(())
            }
        }
    }
}

fn check_scale(kind: &str, scale: u8) -> Result<(), Error> {
    if scale == 0 || scale > 16 {
        return Err(ui_err(format!(
            "{kind} scale ({scale}) out of range [1..=16]"
        )));
    }
    Ok(())
}

pub(crate) fn check_asset_dims(kind: &str, width: u32, height: u32) -> Result<(), Error> {
    if width == 0 || height == 0 || width > MAX_ASSET_DIM || height > MAX_ASSET_DIM {
        return Err(ui_err(format!(
            "{kind} dimensions {width}x{height} out of range 1..={MAX_ASSET_DIM}"
        )));
    }
    let bytes = (width as usize)
        .checked_mul(height as usize)
        .and_then(|px| px.checked_mul(4))
        .ok_or_else(|| ui_err(format!("{kind} byte size overflow")))?;
    if bytes > MAX_ASSET_BYTES {
        return Err(ui_err(format!(
            "{kind} byte size {bytes} exceeds MAX_ASSET_BYTES ({MAX_ASSET_BYTES})"
        )));
    }
    Ok(())
}

/// A single UI node in the flat [`UiTree`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct UiNode {
    pub id: NodeId,
    pub parent: Option<NodeId>,
    pub key: String,
    pub action: String,
    pub layout: Layout,
    pub width: SizeSpec,
    pub height: SizeSpec,
    /// `[top, right, bottom, left]` inner padding in pixels.
    pub padding: [f32; 4],
    pub gap: f32,
    pub align: Align,
    pub justify: Justify,
    pub visible: bool,
    pub enabled: bool,
    pub focusable: bool,
    pub clip_children: bool,
    pub tab_order: i32,
    pub fg: Option<[u8; 4]>,
    pub bg: Option<[u8; 4]>,
    pub border: Option<[u8; 4]>,
    pub border_width: f32,
    pub radius: f32,
    pub kind: WidgetKind,
}

impl UiNode {
    /// Creates a node with clean defaults for the given `kind`.
    pub fn new(id: NodeId, parent: Option<NodeId>, kind: WidgetKind) -> Self {
        let focusable = kind.is_interactive();
        let clip_children = matches!(kind, WidgetKind::Scroll { .. });
        Self {
            id,
            parent,
            key: String::new(),
            action: String::new(),
            layout: Layout::Column,
            width: SizeSpec::Auto,
            height: SizeSpec::Auto,
            padding: [0.0; 4],
            gap: 0.0,
            align: Align::Start,
            justify: Justify::Start,
            visible: true,
            enabled: true,
            focusable,
            clip_children,
            tab_order: 0,
            fg: None,
            bg: None,
            border: None,
            border_width: 0.0,
            radius: 0.0,
            kind,
        }
    }

    pub fn canonicalize(&mut self) {
        self.width = canon_size_spec(self.width);
        self.height = canon_size_spec(self.height);
        for p in &mut self.padding {
            *p = canon_f32(*p);
        }
        self.gap = canon_f32(self.gap);
        self.border_width = canon_f32(self.border_width);
        self.radius = canon_f32(self.radius);
        self.kind.canonicalize();
    }

    pub fn validate(&self) -> Result<(), Error> {
        if self.key.len() > MAX_KEY_BYTES {
            return Err(ui_err(format!(
                "node {:?} key exceeds MAX_KEY_BYTES ({MAX_KEY_BYTES})",
                self.id
            )));
        }
        if self.action.len() > MAX_ACTION_BYTES {
            return Err(ui_err(format!(
                "node {:?} action exceeds MAX_ACTION_BYTES ({MAX_ACTION_BYTES})",
                self.id
            )));
        }
        if let Layout::Grid { columns } = self.layout
            && (columns == 0 || columns > MAX_GRID_COLUMNS)
        {
            return Err(ui_err(format!(
                "node {:?} Grid columns={columns} out of range 1..={MAX_GRID_COLUMNS}",
                self.id
            )));
        }
        validate_size_spec("width", self.width)?;
        validate_size_spec("height", self.height)?;
        for (i, &p) in self.padding.iter().enumerate() {
            if !p.is_finite() || p < 0.0 || p > 4096.0 {
                return Err(ui_err(format!(
                    "node {:?} padding[{i}]={p} out of range [0.0..=4096.0]",
                    self.id
                )));
            }
        }
        if !self.gap.is_finite() || self.gap < 0.0 || self.gap > 4096.0 {
            return Err(ui_err(format!(
                "node {:?} gap={} out of range [0.0..=4096.0]",
                self.id, self.gap
            )));
        }
        if !self.border_width.is_finite() || self.border_width < 0.0 || self.border_width > 64.0 {
            return Err(ui_err(format!(
                "node {:?} border_width={} out of range [0.0..=64.0]",
                self.id, self.border_width
            )));
        }
        if !self.radius.is_finite() || self.radius < 0.0 || self.radius > 4096.0 {
            return Err(ui_err(format!(
                "node {:?} radius={} out of range [0.0..=4096.0]",
                self.id, self.radius
            )));
        }
        self.kind.validate()
    }

    /// Total UTF-8 string bytes stored across this node's key, action, and widget text.
    pub fn text_bytes(&self) -> usize {
        let widget_bytes = match &self.kind {
            WidgetKind::Label { text, .. } => text.len(),
            WidgetKind::Button { label, .. }
            | WidgetKind::Chip { label, .. }
            | WidgetKind::Check { label, .. } => label.len(),
            WidgetKind::Choice { options, .. } => options.iter().map(String::len).sum(),
            _ => 0,
        };
        self.key
            .len()
            .saturating_add(self.action.len())
            .saturating_add(widget_bytes)
    }
}

fn canon_size_spec(s: SizeSpec) -> SizeSpec {
    match s {
        SizeSpec::Auto => SizeSpec::Auto,
        SizeSpec::Fixed(v) => SizeSpec::Fixed(canon_f32(v)),
        SizeSpec::Grow(w) => SizeSpec::Grow(canon_f32(w)),
    }
}

fn validate_size_spec(axis: &str, s: SizeSpec) -> Result<(), Error> {
    match s {
        SizeSpec::Auto => Ok(()),
        SizeSpec::Fixed(v) => {
            if !v.is_finite() || v < 0.0 || v > 16_384.0 {
                return Err(ui_err(format!(
                    "SizeSpec::{axis} Fixed({v}) out of range [0.0..=16384.0]"
                )));
            }
            Ok(())
        }
        SizeSpec::Grow(w) => {
            if !w.is_finite() || w <= 0.0 || w > 1000.0 {
                return Err(ui_err(format!(
                    "SizeSpec::{axis} Grow({w}) out of range (0.0..=1000.0]"
                )));
            }
            Ok(())
        }
    }
}

/// Mutable in-place RGBA8 canvas pixel buffer with monotonic generation counter.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UiCanvasBuf {
    pub width: u32,
    pub height: u32,
    pub generation: u64,
    pub rgba: Vec<u8>,
}

impl UiCanvasBuf {
    /// Allocates a zeroed RGBA8 canvas buffer after verifying asset bounds.
    pub fn new(width: u32, height: u32) -> Result<Self, Error> {
        check_asset_dims("Canvas", width, height)?;
        let len = (width as usize) * (height as usize) * 4;
        Ok(Self {
            width,
            height,
            generation: 0,
            rgba: vec![0u8; len],
        })
    }

    /// Sets pixel `(x, y)` in place (no allocation) and increments `generation` if changed.
    #[inline]
    pub fn set_pixel(&mut self, x: u32, y: u32, rgba: [u8; 4]) -> bool {
        if x >= self.width || y >= self.height {
            return false;
        }
        let off = ((y as usize) * (self.width as usize) + (x as usize)) * 4;
        let cur = &mut self.rgba[off..off + 4];
        if cur == rgba {
            return false;
        }
        cur.copy_from_slice(&rgba);
        self.generation = self.generation.saturating_add(1);
        true
    }

    /// Fills the canvas in place (zero allocations) and increments `generation`.
    pub fn fill(&mut self, rgba: [u8; 4]) {
        for chunk in self.rgba.as_chunks_mut::<4>().0 {
            *chunk = rgba;
        }
        self.generation = self.generation.saturating_add(1);
    }
}

/// Static RGBA8 image asset buffer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UiImageBuf {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

impl UiImageBuf {
    pub fn new(width: u32, height: u32, rgba: Vec<u8>) -> Result<Self, Error> {
        check_asset_dims("Image", width, height)?;
        let expected = (width as usize) * (height as usize) * 4;
        if rgba.len() != expected {
            return Err(ui_err(format!(
                "Image rgba byte length {} != expected {expected} ({width}x{height}x4)",
                rgba.len()
            )));
        }
        Ok(Self {
            width,
            height,
            rgba,
        })
    }
}

/// Deterministic, budgeted store of UI images and mutable canvases.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct UiAssets {
    pub canvases: BTreeMap<u32, UiCanvasBuf>,
    pub images: BTreeMap<u32, UiImageBuf>,
}

impl UiAssets {
    /// Total RGBA8 bytes across all canvases and images.
    pub fn total_bytes(&self) -> usize {
        let c: usize = self.canvases.values().map(|b| b.rgba.len()).sum();
        let i: usize = self.images.values().map(|b| b.rgba.len()).sum();
        c.saturating_add(i)
    }

    /// Registers or replaces a mutable canvas under `id` enforcing cumulative byte caps.
    pub fn register_canvas(&mut self, id: u32, buf: UiCanvasBuf) -> Result<(), Error> {
        check_asset_dims("Canvas", buf.width, buf.height)?;
        let expected = (buf.width as usize) * (buf.height as usize) * 4;
        if buf.rgba.len() != expected {
            return Err(ui_err("Canvas buffer length mismatch"));
        }
        let prev = self.canvases.get(&id).map_or(0, |b| b.rgba.len());
        let next_total = self
            .total_bytes()
            .saturating_sub(prev)
            .checked_add(buf.rgba.len())
            .ok_or_else(|| ui_err("total UI asset bytes overflow"))?;
        if next_total > MAX_TOTAL_ASSET_BYTES {
            return Err(ui_err(format!(
                "total UI assets {next_total} exceeds MAX_TOTAL_ASSET_BYTES ({MAX_TOTAL_ASSET_BYTES})"
            )));
        }
        self.canvases.insert(id, buf);
        Ok(())
    }

    /// Registers or replaces a static RGBA8 image under `id` enforcing cumulative byte caps.
    pub fn register_image(&mut self, id: u32, buf: UiImageBuf) -> Result<(), Error> {
        check_asset_dims("Image", buf.width, buf.height)?;
        let expected = (buf.width as usize) * (buf.height as usize) * 4;
        if buf.rgba.len() != expected {
            return Err(ui_err("Image buffer length mismatch"));
        }
        let prev = self.images.get(&id).map_or(0, |b| b.rgba.len());
        let next_total = self
            .total_bytes()
            .saturating_sub(prev)
            .checked_add(buf.rgba.len())
            .ok_or_else(|| ui_err("total UI asset bytes overflow"))?;
        if next_total > MAX_TOTAL_ASSET_BYTES {
            return Err(ui_err(format!(
                "total UI assets {next_total} exceeds MAX_TOTAL_ASSET_BYTES ({MAX_TOTAL_ASSET_BYTES})"
            )));
        }
        self.images.insert(id, buf);
        Ok(())
    }
}

/// Flat deterministic UI node tree with cached CSR adjacency lists.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct UiTree {
    pub(crate) nodes: Vec<UiNode>,
    /// CSR offsets (`len == nodes.len() + 1` once built); `children(id)` is `child_indices[off[i]..off[i+1]]`.
    pub(crate) child_offsets: Vec<u32>,
    pub(crate) child_indices: Vec<NodeId>,
    pub(crate) roots: Vec<NodeId>,
    /// Reusable write cursor scratch for zero-alloc CSR rebuilds.
    pub(crate) csr_cursor: Vec<u32>,
}

impl UiTree {
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    #[inline]
    pub fn nodes(&self) -> &[UiNode] {
        &self.nodes
    }

    #[inline]
    pub fn get(&self, id: NodeId) -> Option<&UiNode> {
        self.nodes.get(id.index())
    }

    #[inline]
    pub fn get_mut(&mut self, id: NodeId) -> Option<&mut UiNode> {
        self.nodes.get_mut(id.index())
    }

    /// Finds the first node matching a non-empty `key`.
    pub fn find_by_key(&self, key: &str) -> Option<NodeId> {
        if key.is_empty() {
            return None;
        }
        self.nodes.iter().find(|n| n.key == key).map(|n| n.id)
    }

    /// Returns the direct children of `id` from the CSR index (valid after `rebuild_csr`).
    #[inline]
    pub fn children(&self, id: NodeId) -> &[NodeId] {
        let i = id.index();
        if i + 1 >= self.child_offsets.len() {
            return &[];
        }
        let s = self.child_offsets[i] as usize;
        let e = self.child_offsets[i + 1] as usize;
        &self.child_indices[s..e]
    }

    #[inline]
    pub fn roots(&self) -> &[NodeId] {
        &self.roots
    }

    /// Appends a new node under `parent` with strict cap, parent-existence, and depth checks.
    pub fn add_node(&mut self, parent: Option<NodeId>, mut node: UiNode) -> Result<NodeId, Error> {
        if self.nodes.len() >= MAX_UI_NODES {
            return Err(ui_err(format!(
                "UI tree reached MAX_UI_NODES ({MAX_UI_NODES})"
            )));
        }
        let id = NodeId(self.nodes.len() as u32);
        if let Some(pid) = parent {
            if pid.index() >= self.nodes.len() {
                return Err(ui_err(format!("parent node {:?} does not exist", pid)));
            }
            // Verify depth <= MAX_UI_DEPTH
            let mut depth = 1usize;
            let mut cur = Some(pid);
            while let Some(c) = cur {
                depth += 1;
                if depth > MAX_UI_DEPTH {
                    return Err(ui_err(format!(
                        "UI tree depth exceeds MAX_UI_DEPTH ({MAX_UI_DEPTH})"
                    )));
                }
                cur = self.nodes[c.index()].parent;
            }
        }
        node.id = id;
        node.parent = parent;
        node.canonicalize();
        node.validate()?;
        let next_text = self.total_text_bytes().saturating_add(node.text_bytes());
        if next_text > MAX_TREE_TEXT_BYTES {
            return Err(ui_err(format!(
                "UI tree text bytes ({next_text}) exceeds MAX_TREE_TEXT_BYTES ({MAX_TREE_TEXT_BYTES})"
            )));
        }
        self.nodes.push(node);
        Ok(id)
    }

    /// Total cumulative UTF-8 text bytes across all nodes in the tree.
    pub fn total_text_bytes(&self) -> usize {
        self.nodes
            .iter()
            .fold(0usize, |acc, n| acc.saturating_add(n.text_bytes()))
    }

    /// Validates all nodes, verifies acyclicity & depth caps, and rebuilds the flat CSR index.
    pub fn rebuild_csr(&mut self) -> Result<(), Error> {
        let n = self.nodes.len();
        if n > MAX_UI_NODES {
            return Err(ui_err(format!(
                "UI tree has {n} nodes (max {MAX_UI_NODES})"
            )));
        }
        let total_text = self.total_text_bytes();
        if total_text > MAX_TREE_TEXT_BYTES {
            return Err(ui_err(format!(
                "UI tree text bytes ({total_text}) exceeds MAX_TREE_TEXT_BYTES ({MAX_TREE_TEXT_BYTES})"
            )));
        }
        self.child_offsets.clear();
        self.child_offsets.resize(n + 1, 0);
        self.roots.clear();

        // Validate ids, parent bounds, cycles, depth, and count children per parent.
        for (i, node) in self.nodes.iter().enumerate() {
            if node.id.index() != i {
                return Err(ui_err(format!(
                    "node at slot {i} has mismatched id {:?}",
                    node.id
                )));
            }
            node.validate()?;
            if let Some(pid) = node.parent {
                if pid.index() >= n || pid.index() == i {
                    return Err(ui_err(format!(
                        "node {:?} has invalid parent {:?}",
                        node.id, pid
                    )));
                }
                // Cycle + depth guard
                let mut cur = Some(pid);
                let mut steps = 0usize;
                while let Some(c) = cur {
                    if c.index() == i {
                        return Err(ui_err(format!("cycle detected at node {:?}", node.id)));
                    }
                    steps += 1;
                    if steps >= MAX_UI_DEPTH {
                        return Err(ui_err(format!(
                            "UI tree depth exceeds MAX_UI_DEPTH ({MAX_UI_DEPTH})"
                        )));
                    }
                    cur = self.nodes[c.index()].parent;
                }
                let next_count = self.child_offsets[pid.index() + 1] + 1;
                if (next_count as usize) > MAX_CHILDREN_PER_NODE {
                    return Err(ui_err(format!(
                        "node {:?} exceeds MAX_CHILDREN_PER_NODE ({MAX_CHILDREN_PER_NODE})",
                        pid
                    )));
                }
                self.child_offsets[pid.index() + 1] = next_count;
            } else {
                self.roots.push(node.id);
            }
        }

        // Prefix sum offsets
        for i in 0..n {
            self.child_offsets[i + 1] += self.child_offsets[i];
        }
        let total_edges = self.child_offsets[n] as usize;
        self.child_indices.clear();
        self.child_indices.resize(total_edges, NodeId(0));

        self.csr_cursor.clear();
        self.csr_cursor.extend_from_slice(&self.child_offsets[..n]);
        for node in &self.nodes {
            if let Some(pid) = node.parent {
                let slot = self.csr_cursor[pid.index()] as usize;
                self.child_indices[slot] = node.id;
                self.csr_cursor[pid.index()] += 1;
            }
        }
        Ok(())
    }
}
