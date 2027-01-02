//! Deterministic agent UI QA detectors, exact WCAG 2.1 contrast calculation,
//! focus-reachability graph verification, and JSON introspection (`ui::describe`, `ui::probe`).

use scrim_core::Value;
use scrim_math::{colour, dmath};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::collections::{BTreeSet, VecDeque};
use std::rc::Rc;

use crate::canon_f32;
use crate::font5x7::GLYPH_H;
use crate::input::{FocusDir, hit_test};
use crate::layout::UiEngine;
use crate::raster::src_over_rgba8;
use crate::tree::{Layout, NodeId, UiRect, WidgetKind};

/// Maximum structured warnings recorded per [`UiQaReport`].
pub const MAX_QA_WARNINGS: usize = 256;

/// Pixel tolerance used for overlap, clipping, and viewport-bounds checks.
pub const GEOM_EPS_PX: f32 = 0.5;

/// Configurable QA thresholds for [`evaluate_qa`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct UiQaBudgets {
    pub min_hit_target_px: f32,
    pub min_contrast_normal: f32,
    pub min_contrast_large: f32,
    pub large_scale_threshold: u8,
    pub check_unbound: bool,
}

impl Default for UiQaBudgets {
    fn default() -> Self {
        Self {
            min_hit_target_px: 24.0,
            min_contrast_normal: 4.5,
            min_contrast_large: 3.0,
            large_scale_threshold: 3,
            check_unbound: true,
        }
    }
}

/// Machine-readable UI QA warning emitted by [`evaluate_qa`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct UiWarning {
    pub code: String,
    pub node: u32,
    pub other_node: Option<u32>,
    pub detail: String,
}

/// Complete deterministic UI QA analysis summary.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct UiQaReport {
    pub node_count: u32,
    pub visible_node_count: u32,
    pub interactive_count: u32,
    pub focusable_count: u32,
    pub text_checked_count: u32,
    pub overlap_count: u32,
    pub clip_count: u32,
    pub out_of_bounds_count: u32,
    pub small_hit_count: u32,
    pub low_contrast_count: u32,
    pub min_contrast_observed: f32,
    pub unreachable_focus_count: u32,
    pub unbound_count: u32,
    pub warnings_truncated: bool,
    pub warnings: Vec<UiWarning>,
}

impl UiQaReport {
    fn push_warning(
        &mut self,
        code: &'static str,
        node: NodeId,
        other: Option<NodeId>,
        detail: String,
    ) {
        if self.warnings.len() < MAX_QA_WARNINGS {
            self.warnings.push(UiWarning {
                code: code.to_owned(),
                node: node.0,
                other_node: other.map(|o| o.0),
                detail,
            });
        } else {
            self.warnings_truncated = true;
        }
    }
}

/// Exact WCAG 2.1 sRGB channel transfer function using deterministic `dmath::powf`.
#[inline]
pub fn srgb_to_linear_channel(byte: u8) -> f32 {
    let s = (byte as f32) / 255.0;
    if s <= 0.04045 {
        s / 12.92
    } else {
        dmath::powf((s + 0.055) / 1.055, 2.4)
    }
}

/// Exact WCAG 2.1 relative luminance (`[0.0..=1.0]`) using `scrim_math::colour::rec709_f32`.
#[inline]
pub fn relative_luminance(rgb: [u8; 3]) -> f32 {
    let lin = [
        srgb_to_linear_channel(rgb[0]),
        srgb_to_linear_channel(rgb[1]),
        srgb_to_linear_channel(rgb[2]),
    ];
    dmath::clamp(colour::rec709_f32(lin), 0.0, 1.0)
}

/// Exact WCAG 2.1 contrast ratio (`[1.0..=21.0]`) of straight-alpha `fg` composited
/// over opaque/semi-opaque `bg` (which itself is composited over `backdrop`).
pub fn wcag_contrast_ratio(fg: [u8; 4], bg: [u8; 4]) -> f32 {
    let eff_bg = if bg[3] == 255 {
        bg
    } else {
        src_over_rgba8([0, 0, 0, 255], bg)
    };
    let eff_fg = src_over_rgba8(eff_bg, fg);
    let l1 = relative_luminance([eff_fg[0], eff_fg[1], eff_fg[2]]);
    let l2 = relative_luminance([eff_bg[0], eff_bg[1], eff_bg[2]]);
    let hi = dmath::max(l1, l2);
    let lo = dmath::min(l1, l2);
    canon_f32((hi + 0.05) / (lo + 0.05))
}

fn resolve_effective_bg(engine: &UiEngine, id: NodeId) -> [u8; 4] {
    let mut chain = Vec::new();
    let mut cur = Some(id);
    let mut steps = 0usize;
    while let Some(cid) = cur {
        steps += 1;
        if steps > crate::tree::MAX_UI_NODES {
            break;
        }
        chain.push(cid);
        cur = engine.tree.get(cid).and_then(|n| n.parent);
    }
    let pal = engine.theme.palette;
    // Composite translucent canvas_bg over opaque black to match wcag_contrast_ratio.
    let mut acc = src_over_rgba8([0, 0, 0, 255], pal.canvas_bg);
    for &cid in chain.iter().rev() {
        let node = &engine.tree.nodes[cid.index()];
        let is_active = engine.active == Some(cid);
        let is_hovered = engine.hovered == Some(cid);
        let layer = node.bg.or(match &node.kind {
            WidgetKind::Button { .. } | WidgetKind::Choice { .. } => Some(if is_active {
                pal.control_active
            } else if is_hovered {
                pal.control_hover
            } else {
                pal.control_bg
            }),
            WidgetKind::Chip { selected, .. } => Some(if *selected {
                pal.accent
            } else {
                pal.surface_alt
            }),
            _ => None,
        });
        if let Some(bg) = layer {
            acc = src_over_rgba8(acc, bg);
        }
    }
    acc
}

fn node_text_fg_and_scale(engine: &UiEngine, id: NodeId) -> Option<([u8; 4], u8)> {
    let node = &engine.tree.nodes[id.index()];
    let pal = engine.theme.palette;
    match &node.kind {
        WidgetKind::Label { text, scale, .. } if !text.trim().is_empty() => {
            Some((node.fg.unwrap_or(pal.text), *scale))
        }
        WidgetKind::Button { label, scale } if !label.trim().is_empty() => {
            Some((node.fg.unwrap_or(pal.text), *scale))
        }
        WidgetKind::Choice {
            options,
            selected,
            scale,
        } => {
            let txt = options
                .get(*selected as usize)
                .map(String::as_str)
                .unwrap_or("");
            if txt.trim().is_empty() {
                None
            } else {
                Some((node.fg.unwrap_or(pal.text), *scale))
            }
        }
        WidgetKind::Chip {
            label,
            selected,
            scale,
        } if !label.trim().is_empty() => {
            let default_fg = if *selected { pal.accent_fg } else { pal.text };
            Some((node.fg.unwrap_or(default_fg), *scale))
        }
        WidgetKind::Check { label, scale, .. } if !label.trim().is_empty() => {
            Some((node.fg.unwrap_or(pal.text), *scale))
        }
        _ => None,
    }
}

fn rects_overlap_strict(a: UiRect, b: UiRect) -> bool {
    if a.is_empty() || b.is_empty() {
        return false;
    }
    let ox = dmath::min(a.right(), b.right()) - dmath::max(a.x, b.x);
    let oy = dmath::min(a.bottom(), b.bottom()) - dmath::max(a.y, b.y);
    ox > GEOM_EPS_PX && oy > GEOM_EPS_PX
}

/// Evaluates all 7 deterministic UI QA checks against `engine` without mutating it.
///
/// Call [`UiEngine::update`] after structural or viewport changes (`add_node`, `set_viewport`);
/// if called after pending `set_padding` or `set_scroll_offset` edits while
/// `engine.dirty_flags() != 0`, geometry and scroll-reachability checks consistently audit the
/// last laid-out/painted snapshot rather than mixing those live fields with stale scratch rects
/// (and [`UiEngine::clear_tree`] resets per-node scratch cleanly).
pub fn evaluate_qa(engine: &UiEngine, budgets: UiQaBudgets) -> UiQaReport {
    let mut report = UiQaReport {
        node_count: engine.tree.len() as u32,
        min_contrast_observed: 21.0,
        ..UiQaReport::default()
    };

    let viewport = UiRect::new(0.0, 0.0, engine.viewport_w, engine.viewport_h);
    let mut visible_interactives: Vec<NodeId> = Vec::new();
    let mut checked_any_contrast = false;
    let mut node_bounds_warned = vec![false; engine.tree.nodes.len()];
    let mut node_clip_warned = vec![false; engine.tree.nodes.len()];

    // Root-to-root overlap check.
    let roots = engine.tree.roots();
    for a_i in 0..roots.len() {
        let ra_id = roots[a_i];
        if !engine.tree.nodes[ra_id.index()].visible {
            continue;
        }
        let ra = engine.rect_of(ra_id).unwrap_or_default();
        for &rb_id in &roots[a_i + 1..] {
            if !engine.tree.nodes[rb_id.index()].visible {
                continue;
            }
            let rb = engine.rect_of(rb_id).unwrap_or_default();
            if rects_overlap_strict(ra, rb) {
                report.overlap_count = report.overlap_count.saturating_add(1);
                report.push_warning(
                    "W-UI-OVERLAP",
                    ra_id,
                    Some(rb_id),
                    format!(
                        "root nodes {:?} (`{}`) and {:?} (`{}`) overlap",
                        ra_id,
                        engine.tree.nodes[ra_id.index()].key,
                        rb_id,
                        engine.tree.nodes[rb_id.index()].key
                    ),
                );
            }
        }
    }

    for node in &engine.tree.nodes {
        let id = node.id;
        if !engine.is_effectively_visible(id) {
            continue;
        }
        report.visible_node_count = report.visible_node_count.saturating_add(1);
        let rect = engine.rect_of(id).unwrap_or_default();
        let clip = engine.clip_rect_of(id).unwrap_or(viewport);

        // Check viewport bounds (children inside a Scroll container may extend past the scroll fold).
        let scroll_dims = enclosing_scroll_dimensions(engine, id, viewport);
        if scroll_dims.is_none() && !rect.is_empty() {
            let out = rect.x < -GEOM_EPS_PX
                || rect.y < -GEOM_EPS_PX
                || rect.right() > engine.viewport_w + GEOM_EPS_PX
                || rect.bottom() > engine.viewport_h + GEOM_EPS_PX;
            if out {
                node_bounds_warned[id.index()] = true;
                report.out_of_bounds_count = report.out_of_bounds_count.saturating_add(1);
                report.push_warning(
                    "W-UI-BOUNDS",
                    id,
                    None,
                    format!(
                        "node {:?} (`{}`) rect [{:.1},{:.1}..{:.1},{:.1}] exceeds viewport {}x{}",
                        id,
                        node.key,
                        rect.x,
                        rect.y,
                        rect.right(),
                        rect.bottom(),
                        engine.viewport_w,
                        engine.viewport_h
                    ),
                );
            }
        }

        // Check non-Scroll parent container clipping.
        if let Some(pid) = node.parent {
            let pnode = &engine.tree.nodes[pid.index()];
            if !matches!(pnode.kind, WidgetKind::Scroll { .. }) {
                let prect = engine.rect_of(pid).unwrap_or_default();
                let pad = engine.layout_padding_of(pid).unwrap_or(pnode.padding);
                let inner_l = prect.x + pad[3];
                let inner_t = prect.y + pad[0];
                let inner_r = prect.right() - pad[1];
                let inner_b = prect.bottom() - pad[2];
                if !rect.is_empty()
                    && (rect.x < inner_l - GEOM_EPS_PX
                        || rect.y < inner_t - GEOM_EPS_PX
                        || rect.right() > inner_r + GEOM_EPS_PX
                        || rect.bottom() > inner_b + GEOM_EPS_PX)
                {
                    node_clip_warned[id.index()] = true;
                    report.clip_count = report.clip_count.saturating_add(1);
                    report.push_warning(
                        "W-UI-CLIP",
                        id,
                        Some(pid),
                        format!(
                            "node {:?} (`{}`) overflows non-Scroll parent {:?} inner bounds",
                            id, node.key, pid
                        ),
                    );
                }
            }
        }

        // Non-Stack sibling overlap check.
        if !matches!(node.layout, Layout::Stack) {
            let children = engine.tree.children(id);
            for a_i in 0..children.len() {
                let ca = children[a_i];
                if !engine.tree.nodes[ca.index()].visible {
                    continue;
                }
                let ra = engine.rect_of(ca).unwrap_or_default();
                for &cb in &children[a_i + 1..] {
                    if !engine.tree.nodes[cb.index()].visible {
                        continue;
                    }
                    let rb = engine.rect_of(cb).unwrap_or_default();
                    if rects_overlap_strict(ra, rb) {
                        report.overlap_count = report.overlap_count.saturating_add(1);
                        report.push_warning(
                            "W-UI-OVERLAP",
                            ca,
                            Some(cb),
                            format!(
                                "siblings {:?} (`{}`) and {:?} (`{}`) overlap",
                                ca,
                                engine.tree.nodes[ca.index()].key,
                                cb,
                                engine.tree.nodes[cb.index()].key
                            ),
                        );
                    }
                }
            }
        }

        // Interactive checks: minimum hit target & unbound action (honoring ancestor enabled state).
        if node.kind.is_interactive() && engine.is_effectively_enabled(id) {
            report.interactive_count = report.interactive_count.saturating_add(1);
            visible_interactives.push(id);
            let (hit_w, hit_h) = match scroll_dims {
                Some((sv_w, sv_h)) => {
                    // Maximum visible hit target achievable when scrolled into enclosing Scroll viewports.
                    (dmath::min(rect.w, sv_w), dmath::min(rect.h, sv_h))
                }
                None => {
                    let hr = rect.intersect(clip);
                    (hr.w, hr.h)
                }
            };
            if hit_w + 1e-4 < budgets.min_hit_target_px || hit_h + 1e-4 < budgets.min_hit_target_px
            {
                report.small_hit_count = report.small_hit_count.saturating_add(1);
                report.push_warning(
                    "W-UI-HIT-TARGET",
                    id,
                    None,
                    format!(
                        "interactive node {:?} (`{}`) hit target {:.1}x{:.1}px < {:.1}px",
                        id, node.key, hit_w, hit_h, budgets.min_hit_target_px
                    ),
                );
            }
            if node.action.trim().is_empty() {
                report.unbound_count = report.unbound_count.saturating_add(1);
                if budgets.check_unbound {
                    report.push_warning(
                        "W-UI-UNBOUND",
                        id,
                        None,
                        format!(
                            "interactive node {:?} (`{}`) has empty action binding",
                            id, node.key
                        ),
                    );
                }
            }
        }

        if engine.is_node_focusable(id) {
            report.focusable_count = report.focusable_count.saturating_add(1);
        }

        // WCAG 2.1 text contrast check (effective rendered line height for authored GlyphAtlas).
        if let Some((fg, scale)) = node_text_fg_and_scale(engine, id) {
            let bg = resolve_effective_bg(engine, id);
            let ratio = wcag_contrast_ratio(fg, bg);
            report.text_checked_count = report.text_checked_count.saturating_add(1);
            if !checked_any_contrast {
                report.min_contrast_observed = ratio;
                checked_any_contrast = true;
            } else {
                report.min_contrast_observed = dmath::min(report.min_contrast_observed, ratio);
            }
            let is_large = if let Some(atlas) = engine.glyph_atlas() {
                let eff_h = atlas.line_height_px() * ((scale as f32) * atlas.base_scale());
                let large_h = (budgets.large_scale_threshold as f32) * (GLYPH_H as f32);
                eff_h + 1e-4 >= large_h
            } else {
                scale >= budgets.large_scale_threshold
            };
            let threshold = if is_large {
                budgets.min_contrast_large
            } else {
                budgets.min_contrast_normal
            };
            if ratio + 1e-4 < threshold {
                report.low_contrast_count = report.low_contrast_count.saturating_add(1);
                let detail = if let Some(atlas) = engine.glyph_atlas() {
                    let eff_h = atlas.line_height_px() * ((scale as f32) * atlas.base_scale());
                    format!(
                        "node {:?} (`{}`) WCAG contrast {:.2}:1 < {:.2}:1 (scale={scale}, eff_line_h={eff_h:.1}px)",
                        id, node.key, ratio, threshold
                    )
                } else {
                    format!(
                        "node {:?} (`{}`) WCAG contrast {:.2}:1 < {:.2}:1 (scale={scale})",
                        id, node.key, ratio, threshold
                    )
                };
                report.push_warning("W-UI-CONTRAST", id, None, detail);
            }
        }
    }

    // Audit unculled authored-glyph ink boxes recorded during `run_paint` so negative bearings,
    // ascender/descender overhang, or completely clipped glyphs outside a node's em-box,
    // non-Scroll parent/scissor clip, or viewport cannot clip silently even after quad culling.
    if engine.glyph_atlas().is_some() {
        let node_count = engine.tree.nodes.len();
        for (idx, &bounds) in engine
            .scratch
            .glyph_ink_bounds
            .iter()
            .take(node_count)
            .enumerate()
        {
            let Some((ink_l, ink_t, ink_r, ink_b)) = bounds else {
                continue;
            };
            let node = &engine.tree.nodes[idx];
            let id = node.id;
            if !engine.is_effectively_visible(id) {
                continue;
            }
            let scroll_dims = enclosing_scroll_dimensions(engine, id, viewport);
            if !node_bounds_warned[idx]
                && scroll_dims.is_none()
                && (ink_l < -GEOM_EPS_PX
                    || ink_t < -GEOM_EPS_PX
                    || ink_r > engine.viewport_w + GEOM_EPS_PX
                    || ink_b > engine.viewport_h + GEOM_EPS_PX)
            {
                node_bounds_warned[idx] = true;
                report.out_of_bounds_count = report.out_of_bounds_count.saturating_add(1);
                report.push_warning(
                    "W-UI-BOUNDS",
                    id,
                    None,
                    format!(
                        "node {:?} (`{}`) glyph ink [{ink_l:.1},{ink_t:.1}..{ink_r:.1},{ink_b:.1}] exceeds viewport {}x{}",
                        id, node.key, engine.viewport_w, engine.viewport_h
                    ),
                );
            }
            if !node_clip_warned[idx] {
                let rect = engine.rect_of(id).unwrap_or_default();
                let mut clipped_by: Option<NodeId> = None;
                let mut clipped = !rect.is_empty()
                    && (ink_l < rect.x - GEOM_EPS_PX
                        || ink_t < rect.y - GEOM_EPS_PX
                        || ink_r > rect.right() + GEOM_EPS_PX
                        || ink_b > rect.bottom() + GEOM_EPS_PX);
                if !clipped && scroll_dims.is_none() {
                    let clip = engine.clip_rect_of(id).unwrap_or(viewport);
                    if !clip.is_empty()
                        && (ink_l < clip.x - GEOM_EPS_PX
                            || ink_t < clip.y - GEOM_EPS_PX
                            || ink_r > clip.right() + GEOM_EPS_PX
                            || ink_b > clip.bottom() + GEOM_EPS_PX)
                    {
                        clipped = true;
                        clipped_by = node.parent;
                    }
                }
                if !clipped && let Some(pid) = node.parent {
                    let pnode = &engine.tree.nodes[pid.index()];
                    if !matches!(pnode.kind, WidgetKind::Scroll { .. }) {
                        let prect = engine.rect_of(pid).unwrap_or_default();
                        let pad = engine.layout_padding_of(pid).unwrap_or(pnode.padding);
                        let inner_l = prect.x + pad[3];
                        let inner_t = prect.y + pad[0];
                        let inner_r = prect.right() - pad[1];
                        let inner_b = prect.bottom() - pad[2];
                        if ink_l < inner_l - GEOM_EPS_PX
                            || ink_t < inner_t - GEOM_EPS_PX
                            || ink_r > inner_r + GEOM_EPS_PX
                            || ink_b > inner_b + GEOM_EPS_PX
                        {
                            clipped = true;
                            clipped_by = Some(pid);
                        }
                    }
                }
                if clipped {
                    node_clip_warned[idx] = true;
                    report.clip_count = report.clip_count.saturating_add(1);
                    report.push_warning(
                        "W-UI-CLIP",
                        id,
                        clipped_by,
                        format!(
                            "node {:?} (`{}`) glyph ink [{ink_l:.1},{ink_t:.1}..{ink_r:.1},{ink_b:.1}] overflows layout/clip bounds",
                            id, node.key
                        ),
                    );
                }
            }
        }
    }

    // Check interactive overlap across different containers (excluding pairs already reported above).
    for a_i in 0..visible_interactives.len() {
        let ia = visible_interactives[a_i];
        let pa = engine.tree.nodes[ia.index()].parent;
        let ra = engine
            .rect_of(ia)
            .unwrap_or_default()
            .intersect(engine.clip_rect_of(ia).unwrap_or(viewport));
        for &ib in &visible_interactives[a_i + 1..] {
            let pb = engine.tree.nodes[ib.index()].parent;
            // Already checked by root-to-root or non-Stack sibling loop.
            if pa.is_none() && pb.is_none() {
                continue;
            }
            if pa == pb
                && pa.is_some_and(|p| !matches!(engine.tree.nodes[p.index()].layout, Layout::Stack))
            {
                continue;
            }
            let rb = engine
                .rect_of(ib)
                .unwrap_or_default()
                .intersect(engine.clip_rect_of(ib).unwrap_or(viewport));
            if rects_overlap_strict(ra, rb) {
                report.overlap_count = report.overlap_count.saturating_add(1);
                report.push_warning(
                    "W-UI-OVERLAP",
                    ia,
                    Some(ib),
                    format!(
                        "interactive nodes {:?} (`{}`) and {:?} (`{}`) overlap",
                        ia,
                        engine.tree.nodes[ia.index()].key,
                        ib,
                        engine.tree.nodes[ib.index()].key
                    ),
                );
            }
        }
    }

    // 4-way directional focus reachability check using the exact move_focus selector and
    // non-mutating auto_scroll_into_view simulation over Scroll ancestors.
    let focus_nodes = engine.focus_order();
    if !focus_nodes.is_empty() {
        let visited = collect_reachable_focus_nodes(engine, focus_nodes);

        // Flag focusable nodes that are unreachable via 4-way nav OR have empty visible geometry
        // (including children inside a zero-sized or completely clipped Scroll container).
        for &fid in focus_nodes {
            let Some(fnode) = engine.tree.get(fid) else {
                continue;
            };
            let r = engine.rect_of(fid).unwrap_or_default();
            let c = engine.clip_rect_of(fid).unwrap_or(viewport);
            let clipped_empty = match enclosing_scroll_dimensions(engine, fid, viewport) {
                Some((sv_w, sv_h)) => sv_w <= 0.0 || sv_h <= 0.0,
                None => r.intersect(c).is_empty(),
            };
            if !visited.contains(&fid) || r.is_empty() || clipped_empty {
                report.unreachable_focus_count = report.unreachable_focus_count.saturating_add(1);
                report.push_warning(
                    "W-UI-FOCUS",
                    fid,
                    None,
                    format!(
                        "focusable node {:?} (`{}`) is unreachable or has empty visible rect",
                        fid, fnode.key
                    ),
                );
            }
        }
    }

    if !checked_any_contrast {
        report.min_contrast_observed = 0.0;
    }
    report
}

/// Deterministic upper bounds on the scroll-aware focus-reachability search in [`evaluate_qa`].
///
/// Single-scroll UIs (`scroll_count == 1`) do not apply per-node revisit throttling so any
/// reachable control within the state/work budget is discovered; multi-scroll UIs
/// (`scroll_count > 1`) additionally apply [`MAX_VISITS_PER_FOCUS_NODE`] to avoid cross-product
/// blowup. All caps are sound under-approximations: the search never marks an unreachable
/// control as reachable, and if a pathological scrolled graph exceeds the budget it may
/// conservatively report `W-UI-FOCUS`.
const MAX_FOCUS_QA_STATES: usize = 8_192;
const MAX_VISITS_PER_FOCUS_NODE: u16 = 16;
const MAX_FOCUS_QA_DELTA_ENTRIES: usize = 131_072;
const MAX_FOCUS_QA_WORK: usize = 8_000_000;

type ScrollOffsetDelta = Rc<[(u32, u32, u32)]>;

/// Computes the set of focusable nodes reachable from the initial focus state via exact 4-way
/// `move_focus` + `auto_scroll_into_view` transitions without mutating `engine`.
fn collect_reachable_focus_nodes(engine: &UiEngine, focus_nodes: &[NodeId]) -> BTreeSet<NodeId> {
    let has_valid_focus = engine.focused.filter(|f| focus_nodes.contains(f));
    let start = has_valid_focus.unwrap_or(focus_nodes[0]);
    let node_count = engine.tree.nodes.len();

    // Collect every Scroll container that is a strict ancestor of at least one focusable node.
    // Any Scroll ancestor of a relevant Scroll is also an ancestor of that focusable node.
    let mut scroll_set = BTreeSet::new();
    for &fid in focus_nodes {
        let mut cur = engine.tree.get(fid).and_then(|n| n.parent);
        let mut steps = 0usize;
        while let Some(pid) = cur {
            steps += 1;
            if steps > crate::tree::MAX_UI_NODES {
                break;
            }
            let Some(n) = engine.tree.get(pid) else {
                break;
            };
            if matches!(n.kind, WidgetKind::Scroll { .. }) {
                scroll_set.insert(pid);
            }
            cur = n.parent;
        }
    }

    // Fast path: when no focusable node sits inside a Scroll container, rects are invariant
    // under focus movement and pure node-only BFS is exact.
    if scroll_set.is_empty() {
        let mut visited = BTreeSet::new();
        let mut queue = VecDeque::new();
        visited.insert(start);
        queue.push_back(start);
        while let Some(cur) = queue.pop_front() {
            for dir in [
                FocusDir::Up,
                FocusDir::Down,
                FocusDir::Left,
                FocusDir::Right,
            ] {
                if let Some(target) =
                    crate::input::directional_focus_target(engine, focus_nodes, cur, dir)
                    && visited.insert(target)
                {
                    queue.push_back(target);
                }
            }
        }
        return visited;
    }

    let relevant_scrolls: Vec<NodeId> = scroll_set.into_iter().collect();
    let scroll_count = relevant_scrolls.len();
    let Ok(scroll_count_u32) = u32::try_from(scroll_count) else {
        return BTreeSet::new();
    };
    if scroll_count_u32 == u32::MAX {
        return BTreeSet::new();
    }

    let mut node_to_scroll = vec![u32::MAX; node_count];
    for (si, &sid) in relevant_scrolls.iter().enumerate() {
        if sid.index() < node_count {
            node_to_scroll[sid.index()] = si as u32;
        }
    }

    let mut node_to_focus = vec![usize::MAX; node_count];
    for (fi, &fid) in focus_nodes.iter().enumerate() {
        if fid.index() < node_count {
            node_to_focus[fid.index()] = fi;
        }
    }

    let start_fi = node_to_focus
        .get(start.index())
        .copied()
        .unwrap_or(usize::MAX);
    if start_fi == usize::MAX {
        return BTreeSet::new();
    }

    // Precompute immediate enclosing Scroll parent + topological outer->inner order so scroll
    // accumulation runs in O(scroll_count) per distinct scroll state while matching `paint_node`'s
    // top-down floating-point subtraction order bit-for-bit.
    let mut scroll_parent_scroll = vec![u32::MAX; scroll_count];
    let mut scroll_depth = vec![0u32; scroll_count];
    for (si, &sid) in relevant_scrolls.iter().enumerate() {
        let mut cur = engine.tree.get(sid).and_then(|n| n.parent);
        let mut steps = 0usize;
        let mut depth = 0u32;
        while let Some(pid) = cur {
            steps += 1;
            if steps > crate::tree::MAX_UI_NODES {
                break;
            }
            if pid.index() < node_count {
                let anc_si = node_to_scroll[pid.index()];
                if anc_si != u32::MAX {
                    if scroll_parent_scroll[si] == u32::MAX {
                        scroll_parent_scroll[si] = anc_si;
                    }
                    depth = depth.saturating_add(1);
                }
            }
            cur = engine.tree.get(pid).and_then(|n| n.parent);
        }
        scroll_depth[si] = depth;
    }
    let mut scroll_topo_order: Vec<u32> = (0..scroll_count_u32).collect();
    scroll_topo_order.sort_by_key(|&si| (scroll_depth[si as usize], si));

    let mut focus_inner_scroll = vec![u32::MAX; focus_nodes.len()];
    for (fi, &fid) in focus_nodes.iter().enumerate() {
        let mut cur = engine.tree.get(fid).and_then(|n| n.parent);
        let mut steps = 0usize;
        while let Some(pid) = cur {
            steps += 1;
            if steps > crate::tree::MAX_UI_NODES {
                break;
            }
            if pid.index() < node_count {
                let anc_si = node_to_scroll[pid.index()];
                if anc_si != u32::MAX {
                    focus_inner_scroll[fi] = anc_si;
                    break;
                }
            }
            cur = engine.tree.get(pid).and_then(|n| n.parent);
        }
    }

    // Read geometry, padding, extents, and applied scroll offsets consistently from the last
    // laid-out/painted `LayoutScratch` snapshot so `evaluate_qa` agrees with `rect_of`/`clip_rect_of`
    // even if called while `engine.dirty_flags() != 0`.
    let scroll_base_rects: Vec<UiRect> = relevant_scrolls
        .iter()
        .map(|&sid| engine.base_rect_of(sid).unwrap_or_default())
        .collect();
    let scroll_pads: Vec<[f32; 4]> = relevant_scrolls
        .iter()
        .map(|&sid| {
            engine
                .layout_padding_of(sid)
                .unwrap_or(engine.tree.nodes[sid.index()].padding)
        })
        .collect();
    let scroll_extents: Vec<(f32, f32)> = relevant_scrolls
        .iter()
        .map(|&sid| {
            engine
                .scratch
                .computed_scroll_extents
                .get(sid.index())
                .copied()
                .unwrap_or_else(|| engine.effective_scroll_content(sid.index()))
        })
        .collect();
    let focus_base_rects: Vec<UiRect> = focus_nodes
        .iter()
        .map(|&fid| engine.base_rect_of(fid).unwrap_or_default())
        .collect();

    let initial_offsets: Vec<(f32, f32)> = relevant_scrolls
        .iter()
        .map(|&sid| engine.painted_scroll_offset_of(sid).unwrap_or((0.0, 0.0)))
        .collect();
    let initial_bits: Vec<(u32, u32)> = initial_offsets
        .iter()
        .map(|&(ox, oy)| (ox.to_bits(), oy.to_bits()))
        .collect();

    let rebuild_geometry = |deltas: &[(u32, u32, u32)],
                            cur_offsets: &mut [(f32, f32)],
                            cur_scroll_accum: &mut [(f32, f32)],
                            focus_rects: &mut [UiRect]| {
        cur_offsets.copy_from_slice(&initial_offsets);
        for &(si, ox_bits, oy_bits) in deltas {
            if (si as usize) < scroll_count {
                cur_offsets[si as usize] = (f32::from_bits(ox_bits), f32::from_bits(oy_bits));
            }
        }
        for &si_u32 in &scroll_topo_order {
            let si = si_u32 as usize;
            let parent_si = scroll_parent_scroll[si];
            let (pdx, pdy) = if parent_si == u32::MAX {
                (0.0_f32, 0.0_f32)
            } else {
                cur_scroll_accum[parent_si as usize]
            };
            let (ox, oy) = cur_offsets[si];
            cur_scroll_accum[si] = (pdx - ox, pdy - oy);
        }
        for fi in 0..focus_nodes.len() {
            let base = focus_base_rects[fi];
            let inner_si = focus_inner_scroll[fi];
            focus_rects[fi] = if inner_si == u32::MAX {
                base
            } else {
                let (dx, dy) = cur_scroll_accum[inner_si as usize];
                UiRect::new(base.x + dx, base.y + dy, base.w, base.h)
            };
        }
    };

    let simulate_auto_scroll = |target_fi: usize,
                                base_offsets: &[(f32, f32)],
                                base_scroll_accum: &[(f32, f32)],
                                base_target_rect: UiRect,
                                out_offsets: &mut [(f32, f32)]| {
        out_offsets.copy_from_slice(base_offsets);
        let mut si = focus_inner_scroll[target_fi];
        if si == u32::MAX || base_target_rect.is_empty() {
            return;
        }
        let mut target_rect = base_target_rect;
        let mut steps = 0usize;
        // Walk innermost -> outermost, matching `input::auto_scroll_into_view` exactly
        // (each Scroll `prect` is read from the pre-update `base_scroll_accum`).
        while si != u32::MAX {
            steps += 1;
            if steps > scroll_count {
                break;
            }
            let idx = si as usize;
            let (ox, oy) = out_offsets[idx];
            let parent_si = scroll_parent_scroll[idx];
            let (pdx, pdy) = if parent_si == u32::MAX {
                (0.0_f32, 0.0_f32)
            } else {
                base_scroll_accum[parent_si as usize]
            };
            let sbase = scroll_base_rects[idx];
            let prect = UiRect::new(sbase.x + pdx, sbase.y + pdy, sbase.w, sbase.h);
            let pad = scroll_pads[idx];
            let (eff_cw, eff_ch) = scroll_extents[idx];
            let (new_ox, new_oy) =
                crate::input::auto_scroll_step_offsets(ox, oy, prect, pad, target_rect);
            let (cx, cy) = crate::layout::clamp_scroll_offsets(
                new_ox, new_oy, eff_cw, eff_ch, prect.w, prect.h, pad,
            );
            if cx.to_bits() != ox.to_bits() || cy.to_bits() != oy.to_bits() {
                out_offsets[idx] = (cx, cy);
                target_rect.x -= cx - ox;
                target_rect.y -= cy - oy;
            }
            si = parent_si;
        }
    };

    let empty_delta: ScrollOffsetDelta = Rc::from([]);
    let mut cur_offsets = initial_offsets.clone();
    let mut next_offsets = initial_offsets.clone();
    let mut cur_scroll_accum = vec![(0.0_f32, 0.0_f32); scroll_count];
    let mut focus_rects = vec![UiRect::default(); focus_nodes.len()];
    let mut tmp_deltas: Vec<(u32, u32, u32)> = Vec::new();

    rebuild_geometry(
        &[],
        &mut cur_offsets,
        &mut cur_scroll_accum,
        &mut focus_rects,
    );
    let mut last_applied_deltas: Option<ScrollOffsetDelta> = Some(Rc::clone(&empty_delta));

    // When `engine.focused` is `None` or not in `focus_nodes`, the first directional
    // `move_focus` focuses `focus_nodes[0]` and immediately calls `auto_scroll_into_view`.
    let start_deltas = if has_valid_focus.is_none() {
        simulate_auto_scroll(
            start_fi,
            &cur_offsets,
            &cur_scroll_accum,
            focus_rects[start_fi],
            &mut next_offsets,
        );
        tmp_deltas.clear();
        for (si, &(ox, oy)) in next_offsets.iter().enumerate() {
            let bits = (ox.to_bits(), oy.to_bits());
            if bits != initial_bits[si] {
                tmp_deltas.push((si as u32, bits.0, bits.1));
            }
        }
        if tmp_deltas.is_empty() {
            Rc::clone(&empty_delta)
        } else {
            Rc::from(tmp_deltas.as_slice())
        }
    } else {
        Rc::clone(&empty_delta)
    };

    let mut reached = vec![false; focus_nodes.len()];
    let mut reached_count = 1usize;
    reached[start_fi] = true;

    let mut node_visits = vec![0u16; focus_nodes.len()];
    node_visits[start_fi] = 1;

    let mut visited_by_node: Vec<BTreeSet<ScrollOffsetDelta>> =
        vec![BTreeSet::new(); focus_nodes.len()];
    let mut visited_state_count = 1usize;
    let mut total_delta_entries = start_deltas.len();
    visited_by_node[start_fi].insert(Rc::clone(&start_deltas));

    // Prioritize newly discovered focus nodes ahead of scroll-offset revisits so wide
    // multi-list UIs traverse every list without wasting budget on cross-product states.
    let mut fresh_queue: VecDeque<(usize, ScrollOffsetDelta)> = VecDeque::new();
    let mut revisit_queue: VecDeque<(usize, ScrollOffsetDelta)> = VecDeque::new();
    fresh_queue.push_back((start_fi, start_deltas));

    let throttle_revisits = scroll_count > 1;
    let mut work_ops = 0usize;

    while reached_count < focus_nodes.len() && work_ops < MAX_FOCUS_QA_WORK {
        let Some((cur_fi, cur_deltas)) = fresh_queue
            .pop_front()
            .or_else(|| revisit_queue.pop_front())
        else {
            break;
        };

        let same_deltas = last_applied_deltas
            .as_ref()
            .is_some_and(|prev| Rc::ptr_eq(prev, &cur_deltas) || **prev == *cur_deltas);
        if !same_deltas {
            rebuild_geometry(
                &cur_deltas,
                &mut cur_offsets,
                &mut cur_scroll_accum,
                &mut focus_rects,
            );
            work_ops = work_ops.saturating_add(scroll_count.saturating_add(focus_nodes.len()));
            last_applied_deltas = Some(Rc::clone(&cur_deltas));
        }

        let cur_id = focus_nodes[cur_fi];
        for dir in [
            FocusDir::Up,
            FocusDir::Down,
            FocusDir::Left,
            FocusDir::Right,
        ] {
            if work_ops >= MAX_FOCUS_QA_WORK {
                break;
            }
            work_ops = work_ops.saturating_add(focus_nodes.len());
            let next_id =
                crate::input::directional_focus_target_with(focus_nodes, cur_id, dir, |id| {
                    let fi = node_to_focus.get(id.index()).copied().unwrap_or(usize::MAX);
                    (fi != usize::MAX).then(|| focus_rects[fi])
                })
                .unwrap_or(cur_id);
            let next_fi = node_to_focus
                .get(next_id.index())
                .copied()
                .unwrap_or(usize::MAX);
            if next_fi == usize::MAX {
                continue;
            }

            let is_new_node = !reached[next_fi];
            if is_new_node {
                reached[next_fi] = true;
                reached_count += 1;
                if reached_count == focus_nodes.len() {
                    break;
                }
            }

            if !is_new_node
                && throttle_revisits
                && node_visits[next_fi] >= MAX_VISITS_PER_FOCUS_NODE
            {
                continue;
            }
            if visited_state_count >= MAX_FOCUS_QA_STATES {
                continue;
            }

            simulate_auto_scroll(
                next_fi,
                &cur_offsets,
                &cur_scroll_accum,
                focus_rects[next_fi],
                &mut next_offsets,
            );
            work_ops = work_ops.saturating_add(scroll_count);
            tmp_deltas.clear();
            for (si, &(ox, oy)) in next_offsets.iter().enumerate() {
                let bits = (ox.to_bits(), oy.to_bits());
                if bits != initial_bits[si] {
                    tmp_deltas.push((si as u32, bits.0, bits.1));
                }
            }
            if visited_by_node[next_fi].contains(tmp_deltas.as_slice()) {
                continue;
            }
            if total_delta_entries.saturating_add(tmp_deltas.len()) > MAX_FOCUS_QA_DELTA_ENTRIES {
                continue;
            }
            let next_deltas: ScrollOffsetDelta = if tmp_deltas.is_empty() {
                Rc::clone(&empty_delta)
            } else {
                Rc::from(tmp_deltas.as_slice())
            };
            visited_by_node[next_fi].insert(Rc::clone(&next_deltas));
            visited_state_count += 1;
            total_delta_entries = total_delta_entries.saturating_add(next_deltas.len());
            node_visits[next_fi] = node_visits[next_fi].saturating_add(1);
            if is_new_node {
                fresh_queue.push_back((next_fi, next_deltas));
            } else {
                revisit_queue.push_back((next_fi, next_deltas));
            }
        }
    }

    let mut visited = BTreeSet::new();
    for (fi, &was_reached) in reached.iter().enumerate() {
        if was_reached {
            visited.insert(focus_nodes[fi]);
        }
    }
    visited
}

/// Returns the achievable visible viewport dimensions `(w, h)` for a descendant
/// inside one or more `Scroll` ancestors, or `None` if `id` has no `Scroll` ancestor.
///
/// Within each scroll coordinate frame (between `id` and its innermost `Scroll`, between
/// consecutive nested `Scroll`s, and above the outermost `Scroll`), rigid non-`Scroll`
/// `clip_children: true` ancestors permanently clip the segment in unscrolled coordinates.
/// Across each `Scroll` boundary, the surviving segment can scroll freely within that
/// `Scroll`'s padded viewport, while the outermost `Scroll` is finally clipped against
/// any static ancestor clips and the screen `viewport`.
fn enclosing_scroll_dimensions(
    engine: &UiEngine,
    id: NodeId,
    viewport: UiRect,
) -> Option<(f32, f32)> {
    let mut cur = engine.tree.get(id).and_then(|n| n.parent);
    let mut seg_rect = engine
        .base_rect_of(id)
        .or_else(|| engine.rect_of(id))
        .unwrap_or_default();
    let mut min_w = f32::INFINITY;
    let mut min_h = f32::INFINITY;
    let mut saw_scroll = false;
    let mut steps = 0usize;
    while let Some(pid) = cur {
        steps += 1;
        if steps > crate::tree::MAX_UI_NODES {
            break;
        }
        let Some(n) = engine.tree.get(pid) else {
            break;
        };
        let is_scroll = matches!(n.kind, WidgetKind::Scroll { .. });
        if is_scroll || n.clip_children {
            let prect = engine
                .base_rect_of(pid)
                .or_else(|| engine.rect_of(pid))
                .unwrap_or_default();
            let pad = engine.layout_padding_of(pid).unwrap_or(n.padding);
            let inner = UiRect::new(
                prect.x + pad[3],
                prect.y + pad[0],
                dmath::max(0.0, prect.w - pad[1] - pad[3]),
                dmath::max(0.0, prect.h - pad[0] - pad[2]),
            );
            if is_scroll {
                min_w = dmath::min(min_w, dmath::min(seg_rect.w, inner.w));
                min_h = dmath::min(min_h, dmath::min(seg_rect.h, inner.h));
                saw_scroll = true;
                seg_rect = inner;
            } else {
                seg_rect = seg_rect.intersect(inner);
            }
        }
        cur = n.parent;
    }
    if !saw_scroll {
        return None;
    }
    let vis = seg_rect.intersect(viewport);
    Some((dmath::min(min_w, vis.w), dmath::min(min_h, vis.h)))
}

/// Emits complete machine-readable UI state JSON for the `ui::describe` plugin method.
pub fn describe_ui_json(engine: &UiEngine, budgets: UiQaBudgets) -> Value {
    let qa = evaluate_qa(engine, budgets);
    let nodes: Vec<Value> = engine
        .tree
        .nodes
        .iter()
        .map(|n| {
            let r = engine.rect_of(n.id).unwrap_or_default();
            let c = engine.clip_rect_of(n.id).unwrap_or_default();
            json!({
                "id": n.id.0,
                "parent": n.parent.map(|p| p.0),
                "key": n.key,
                "action": n.action,
                "kind": n.kind.kind_name(),
                "visible": n.visible,
                "enabled": n.enabled,
                "focusable": n.focusable,
                "tab_order": n.tab_order,
                "rect": [r.x, r.y, r.w, r.h],
                "clip": [c.x, c.y, c.w, c.h],
            })
        })
        .collect();
    let mut out = json!({
        "viewport": [engine.viewport_w, engine.viewport_h],
        "dirty": engine.dirty_flags() != 0,
        "focused": engine.focused.map(|id| id.0),
        "hovered": engine.hovered.map(|id| id.0),
        "active": engine.active.map(|id| id.0),
        "display_list": {
            "quad_count": engine.display_list().quads.len(),
            "batch_count": engine.display_list().batches.len(),
        },
        "stats": {
            "tree_rebuilds": engine.stats().tree_rebuilds,
            "layout_passes": engine.stats().layout_passes,
            "paint_passes": engine.stats().paint_passes,
            "wrap_cache_hits": engine.wrap_cache_hits(),
            "wrap_cache_misses": engine.wrap_cache_misses(),
        },
        "qa": qa,
        "nodes": nodes,
    });
    if let Some(atlas) = engine.glyph_atlas()
        && let Some(obj) = out.as_object_mut()
    {
        obj.insert(
            "font".to_owned(),
            json!({
                "kind": "glyph_atlas",
                "revision": atlas.revision(),
                "hash": format!("{:016x}", atlas.content_hash()),
                "width": atlas.width(),
                "height": atlas.height(),
                "line_height_px": atlas.line_height_px(),
                "baseline_px": atlas.baseline_px(),
                "base_scale": atlas.base_scale(),
                "glyph_count": atlas.glyphs().len(),
                "fallback_glyph_id": atlas.fallback_glyph_id(),
            }),
        );
    }
    out
}

/// Probes point `(x, y)` in UI coordinates for the `ui::probe` plugin method.
pub fn probe_ui_json(engine: &UiEngine, x: f32, y: f32) -> Value {
    let hit_interactive = hit_test(engine, x, y, true);
    let hit_any = hit_test(engine, x, y, false);
    let describe_hit = |opt: Option<NodeId>| -> Value {
        match opt {
            None => Value::Null,
            Some(id) => {
                let n = &engine.tree.nodes[id.index()];
                let r = engine.rect_of(id).unwrap_or_default();
                json!({
                    "id": id.0,
                    "key": n.key,
                    "action": n.action,
                    "kind": n.kind.kind_name(),
                    "rect": [r.x, r.y, r.w, r.h],
                })
            }
        }
    };
    json!({
        "x": canon_f32(x),
        "y": canon_f32(y),
        "interactive": describe_hit(hit_interactive),
        "topmost": describe_hit(hit_any),
    })
}
