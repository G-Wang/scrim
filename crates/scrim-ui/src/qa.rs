//! Deterministic agent UI QA detectors, exact WCAG 2.1 contrast calculation,
//! focus-reachability graph verification, and JSON introspection (`ui::describe`, `ui::probe`).

use scrim_core::Value;
use scrim_math::{colour, dmath};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::collections::{BTreeSet, VecDeque};

use crate::canon_f32;
use crate::display::QuadKind;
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

/// Evaluates all 7 deterministic UI QA checks against `engine` (call after `engine.update()`).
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
                let pad = pnode.padding;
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

    // Audit emitted authored-glyph ink boxes so negative bearings or ascender/descender overhang
    // outside a node's em-box, non-Scroll parent/scissor clip, or viewport cannot clip silently.
    if engine.glyph_atlas().is_some() {
        let mut ink_bounds: Vec<Option<(f32, f32, f32, f32)>> = vec![None; engine.tree.nodes.len()];
        for q in &engine.display_list().quads {
            if q.kind != QuadKind::Glyph || q.rect.is_empty() {
                continue;
            }
            let idx = q.node.index();
            if idx >= ink_bounds.len() {
                continue;
            }
            let (ql, qt, qr, qb) = (q.rect.x, q.rect.y, q.rect.right(), q.rect.bottom());
            ink_bounds[idx] = Some(match ink_bounds[idx] {
                None => (ql, qt, qr, qb),
                Some((l, t, r, b)) => (
                    dmath::min(l, ql),
                    dmath::min(t, qt),
                    dmath::max(r, qr),
                    dmath::max(b, qb),
                ),
            });
        }
        for (idx, bounds) in ink_bounds.into_iter().enumerate() {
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
                        let pad = pnode.padding;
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

    // 4-way directional focus reachability check using the exact move_focus selector.
    let focus_nodes = engine.focus_order();
    if !focus_nodes.is_empty() {
        let start = engine
            .focused
            .filter(|f| focus_nodes.contains(f))
            .unwrap_or(focus_nodes[0]);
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

        // Flag focusable nodes that are unreachable via 4-way nav OR have empty visible geometry
        // (including children inside a zero-sized or completely clipped Scroll container).
        for &fid in focus_nodes {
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
                        fid,
                        engine.tree.nodes[fid.index()].key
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

/// Returns the achievable visible viewport dimensions `(w, h)` for a descendant
/// inside one or more `Scroll` ancestors, or `None` if `id` has no `Scroll` ancestor.
///
/// Each nested `Scroll` bounds the achievable dimensions by its inner `(w, h)`,
/// while only the outermost `Scroll` is intersected with its clip rect — so an
/// inner `Scroll` scrolled below an outer `Scroll`'s initial fold still reports
/// its true scrollable dimensions, whereas a `0x0` or off-screen outermost
/// `Scroll` reports `(0.0, 0.0)`.
fn enclosing_scroll_dimensions(
    engine: &UiEngine,
    id: NodeId,
    viewport: UiRect,
) -> Option<(f32, f32)> {
    let mut cur = engine.tree.get(id).and_then(|n| n.parent);
    let mut min_inner: Option<(f32, f32)> = None;
    let mut outermost_vis = UiRect::default();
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
            let prect = engine.rect_of(pid).unwrap_or_default();
            let pclip = engine.clip_rect_of(pid).unwrap_or(viewport);
            let pad = n.padding;
            let inner = UiRect::new(
                prect.x + pad[3],
                prect.y + pad[0],
                dmath::max(0.0, prect.w - pad[1] - pad[3]),
                dmath::max(0.0, prect.h - pad[0] - pad[2]),
            );
            min_inner = Some(match min_inner {
                None => (inner.w, inner.h),
                Some((mw, mh)) => (dmath::min(mw, inner.w), dmath::min(mh, inner.h)),
            });
            outermost_vis = inner.intersect(pclip);
        }
        cur = n.parent;
    }
    min_inner.map(|(mw, mh)| {
        (
            dmath::min(mw, outermost_vis.w),
            dmath::min(mh, outermost_vis.h),
        )
    })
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
