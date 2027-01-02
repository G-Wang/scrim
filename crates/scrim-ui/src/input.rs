//! Deterministic hit testing, 6-direction keyboard/gamepad focus navigation with
//! auto-scroll, scroll clamping, and scripted UI interaction (`UiScriptOp`).

use scrim_core::Error;
use scrim_math::dmath;
use serde::{Deserialize, Serialize};

use crate::checkpoint::{decode_suid, encode_suid};
use crate::layout::UiEngine;
use crate::tree::{MAX_UI_NODES, NodeId, UiRect, WidgetKind};
use crate::{canon_f32, ui_err};

/// Maximum scripted operations allowed in a single [`apply_script`] batch.
pub const MAX_SCRIPT_OPS: usize = 512;

/// Deterministic focus movement direction (`Tab`/`Shift+Tab` + 4-way spatial).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FocusDir {
    Next,
    Prev,
    Up,
    Down,
    Left,
    Right,
}

/// Deterministic scripted UI action usable by tests and the `ui::script` plugin method.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
pub enum UiScriptOp {
    Click { x: f32, y: f32 },
    Focus { dir: FocusDir },
    Activate,
    Scroll { node: u32, dx: f32, dy: f32 },
    SetSlider { node: u32, value: f32 },
    ToggleCheck { node: u32 },
    SelectChoice { node: u32, index: u32 },
    Resize { width: f32, height: f32 },
    Snapshot,
    Restore,
}

/// Event emitted during scripted or interactive UI manipulation.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct UiActionOutcome {
    pub kind: String,
    pub node: u32,
    pub value: f32,
    pub detail: String,
}

/// Result summary returned by [`apply_script`].
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct UiScriptReport {
    pub ops_applied: u32,
    pub focused_node: Option<u32>,
    pub snapshot_bytes: Option<usize>,
    pub outcomes: Vec<UiActionOutcome>,
}

/// Reverse-paint-order point hit test returning the topmost visible, clipped,
/// interactive (or focusable) node containing `(x, y)`.
///
/// Falls back to any visible clipped node if `interactive_only == false`.
pub fn hit_test(engine: &UiEngine, x: f32, y: f32, interactive_only: bool) -> Option<NodeId> {
    if !x.is_finite() || !y.is_finite() {
        return None;
    }
    let paint_order = engine.paint_order();
    for &id in paint_order.iter().rev() {
        let Some(node) = engine.tree.get(id) else {
            continue;
        };
        if !engine.is_effectively_visible(id) || !engine.is_effectively_enabled(id) {
            continue;
        }
        if interactive_only && !node.kind.is_interactive() && !node.focusable {
            continue;
        }
        let Some(rect) = engine.rect_of(id) else {
            continue;
        };
        let Some(clip) = engine.clip_rect_of(id) else {
            continue;
        };
        let visible_rect = rect.intersect(clip);
        if visible_rect.contains_point(x, y) {
            return Some(id);
        }
    }
    None
}

/// Shared 2-tier directional focus target selector parameterized by a rect lookup callback,
/// used by both [`move_focus`] (via [`directional_focus_target`]) and [`crate::qa::evaluate_qa`]
/// (via non-mutating simulated scroll state):
/// - Tier 0: candidates overlapping the perpendicular span or inside the ±45° forward cone.
/// - Tier 1: off-axis half-plane fallback (`primary > 0.5`).
///
/// Ties break deterministically by `(tier, score.to_bits(), NodeId)`.
pub(crate) fn directional_focus_target_with<F>(
    focus_order: &[NodeId],
    cur: NodeId,
    dir: FocusDir,
    mut rect_of: F,
) -> Option<NodeId>
where
    F: FnMut(NodeId) -> Option<UiRect>,
{
    let cur_rect = rect_of(cur)?;
    let cx = cur_rect.center_x();
    let cy = cur_rect.center_y();

    let mut best: Option<(u8, f32, NodeId)> = None;
    for &cand in focus_order {
        if cand == cur {
            continue;
        }
        let r = rect_of(cand).unwrap_or_default();
        let dx = r.center_x() - cx;
        let dy = r.center_y() - cy;
        let (primary, cross, band_overlap) = match dir {
            FocusDir::Right => (
                dx,
                dy.abs(),
                r.bottom() > cur_rect.y && r.y < cur_rect.bottom(),
            ),
            FocusDir::Left => (
                -dx,
                dy.abs(),
                r.bottom() > cur_rect.y && r.y < cur_rect.bottom(),
            ),
            FocusDir::Down => (
                dy,
                dx.abs(),
                r.right() > cur_rect.x && r.x < cur_rect.right(),
            ),
            FocusDir::Up => (
                -dy,
                dx.abs(),
                r.right() > cur_rect.x && r.x < cur_rect.right(),
            ),
            FocusDir::Next | FocusDir::Prev => return None,
        };
        if primary <= 0.5 {
            continue;
        }
        let tier: u8 = if band_overlap || cross <= primary {
            0
        } else {
            1
        };
        let score = primary + 2.0 * cross;
        let is_better = match best {
            None => true,
            Some((best_tier, best_score, best_id)) => {
                tier < best_tier
                    || (tier == best_tier
                        && (score < best_score
                            || (score.to_bits() == best_score.to_bits() && cand < best_id)))
            }
        };
        if is_better {
            best = Some((tier, score, cand));
        }
    }
    best.map(|(_, _, id)| id)
}

/// Shared 2-tier directional focus target selector reading current [`UiEngine::rect_of`].
pub(crate) fn directional_focus_target(
    engine: &UiEngine,
    focus_order: &[NodeId],
    cur: NodeId,
    dir: FocusDir,
) -> Option<NodeId> {
    directional_focus_target_with(focus_order, cur, dir, |id| engine.rect_of(id))
}

/// Computes the unclamped `(new_ox, new_oy)` scroll offsets that bring `target_rect` inside
/// a `Scroll` ancestor's padded viewport (`prect`, `pad`), shared by [`auto_scroll_into_view`]
/// and [`crate::qa::evaluate_qa`].
#[inline]
pub(crate) fn auto_scroll_step_offsets(
    ox: f32,
    oy: f32,
    prect: UiRect,
    pad: [f32; 4],
    target_rect: UiRect,
) -> (f32, f32) {
    let view_left = prect.x + pad[3];
    let view_top = prect.y + pad[0];
    let view_right = prect.right() - pad[1];
    let view_bottom = prect.bottom() - pad[2];

    let mut new_ox = ox;
    let mut new_oy = oy;
    if target_rect.x < view_left {
        new_ox -= view_left - target_rect.x;
    } else if target_rect.right() > view_right {
        new_ox += target_rect.right() - view_right;
    }
    if target_rect.y < view_top {
        new_oy -= view_top - target_rect.y;
    } else if target_rect.bottom() > view_bottom {
        new_oy += target_rect.bottom() - view_bottom;
    }
    (new_ox, new_oy)
}

/// Moves keyboard/gamepad focus in direction `dir`, auto-scrolling any enclosing
/// `Scroll` container so the newly focused node becomes visible.
pub fn move_focus(engine: &mut UiEngine, dir: FocusDir) -> Result<Option<NodeId>, Error> {
    engine.update()?;
    let focus_order = engine.focus_order();
    if focus_order.is_empty() {
        engine.set_focus(None)?;
        return Ok(None);
    }

    let next_target = match dir {
        FocusDir::Next => match engine.focused {
            None => focus_order[0],
            Some(cur) => {
                if let Some(pos) = focus_order.iter().position(|&id| id == cur) {
                    focus_order[(pos + 1) % focus_order.len()]
                } else {
                    focus_order[0]
                }
            }
        },
        FocusDir::Prev => match engine.focused {
            None => focus_order[focus_order.len() - 1],
            Some(cur) => {
                if let Some(pos) = focus_order.iter().position(|&id| id == cur) {
                    focus_order[(pos + focus_order.len() - 1) % focus_order.len()]
                } else {
                    focus_order[focus_order.len() - 1]
                }
            }
        },
        FocusDir::Up | FocusDir::Down | FocusDir::Left | FocusDir::Right => {
            let Some(cur) = engine.focused.filter(|f| focus_order.contains(f)) else {
                let first = focus_order[0];
                engine.set_focus(Some(first))?;
                auto_scroll_into_view(engine, first)?;
                return Ok(Some(first));
            };
            directional_focus_target(engine, focus_order, cur, dir).unwrap_or(cur)
        }
    };

    engine.set_focus(Some(next_target))?;
    auto_scroll_into_view(engine, next_target)?;
    Ok(Some(next_target))
}

/// Clamps a `Scroll` node's offsets cleanly into `[0..=max_scroll]`.
pub fn clamp_scroll(engine: &mut UiEngine, id: NodeId) -> Result<(f32, f32), Error> {
    let (ox, oy) = match engine.tree.get(id).map(|n| &n.kind) {
        Some(WidgetKind::Scroll {
            offset_x, offset_y, ..
        }) => (*offset_x, *offset_y),
        _ => return Err(ui_err(format!("node {:?} is not a Scroll container", id))),
    };
    engine.set_scroll_offset(id, ox, oy)
}

/// Scrolls enclosing `Scroll` ancestors so `target` sits inside their visible viewport.
pub fn auto_scroll_into_view(engine: &mut UiEngine, target: NodeId) -> Result<(), Error> {
    let mut target_rect = match engine.rect_of(target) {
        Some(r) if !r.is_empty() => r,
        _ => return Ok(()),
    };
    let mut cur = engine.tree.get(target).and_then(|n| n.parent);
    let mut changed = false;
    let mut steps = 0usize;
    while let Some(pid) = cur {
        steps += 1;
        if steps > MAX_UI_NODES {
            return Err(ui_err("cycle detected in auto_scroll_into_view"));
        }
        let next_parent = engine.tree.get(pid).and_then(|n| n.parent);
        if let Some(WidgetKind::Scroll {
            offset_x, offset_y, ..
        }) = engine.tree.get(pid).map(|n| &n.kind)
        {
            let ox = *offset_x;
            let oy = *offset_y;
            let prect = engine.rect_of(pid).unwrap_or_default();
            let pad = engine.tree.nodes[pid.index()].padding;
            let (new_ox, new_oy) = auto_scroll_step_offsets(ox, oy, prect, pad, target_rect);
            let (cx, cy) = engine.set_scroll_offset(pid, new_ox, new_oy)?;
            if cx.to_bits() != ox.to_bits() || cy.to_bits() != oy.to_bits() {
                target_rect.x -= cx - ox;
                target_rect.y -= cy - oy;
                changed = true;
            }
        }
        cur = next_parent;
    }
    if changed {
        engine.update()?;
    }
    Ok(())
}

/// Activates an interactive node (Button trigger, Check/Chip toggle, Choice cycle, Slider step).
pub fn activate_node(engine: &mut UiEngine, id: NodeId) -> Result<UiActionOutcome, Error> {
    let node = engine
        .tree
        .get(id)
        .ok_or_else(|| ui_err(format!("unknown node {:?}", id)))?;
    if !engine.is_effectively_visible(id) || !engine.is_effectively_enabled(id) {
        return Err(ui_err(format!("node {:?} is disabled or hidden", id)));
    }
    let action = node.action.clone();
    match &node.kind {
        WidgetKind::Button { .. } => {
            engine.set_active(Some(id));
            Ok(UiActionOutcome {
                kind: "activated".into(),
                node: id.0,
                value: 1.0,
                detail: action,
            })
        }
        WidgetKind::Check { .. } | WidgetKind::Chip { .. } => {
            let next = engine.toggle_bool_widget(id)?;
            Ok(UiActionOutcome {
                kind: "value_changed".into(),
                node: id.0,
                value: if next { 1.0 } else { 0.0 },
                detail: action,
            })
        }
        WidgetKind::Choice {
            options, selected, ..
        } => {
            let next = ((*selected as usize) + 1) % options.len();
            engine.select_choice(id, next as u32)?;
            Ok(UiActionOutcome {
                kind: "value_changed".into(),
                node: id.0,
                value: next as f32,
                detail: action,
            })
        }
        WidgetKind::Slider {
            value,
            min,
            max,
            step,
        } => {
            let min64 = f64::from(*min);
            let max64 = f64::from(*max);
            let val64 = f64::from(*value);
            let inc64 = if *step > 0.0 {
                f64::from(*step)
            } else {
                (max64 - min64) * 0.1
            };
            let next = if val64 + inc64 > max64 + 1e-5 {
                *min
            } else {
                (val64 + inc64) as f32
            };
            let applied = engine.set_slider_value(id, next)?;
            Ok(UiActionOutcome {
                kind: "value_changed".into(),
                node: id.0,
                value: applied,
                detail: action,
            })
        }
        _ => Err(ui_err(format!(
            "node {:?} is not an interactive widget",
            id
        ))),
    }
}

/// Executes a bounded, atomic sequence of deterministic [`UiScriptOp`] operations
/// against `engine`. If any operation fails, `engine` is rolled back cleanly.
pub fn apply_script(engine: &mut UiEngine, ops: &[UiScriptOp]) -> Result<UiScriptReport, Error> {
    if ops.len() > MAX_SCRIPT_OPS {
        return Err(ui_err(format!(
            "UI script length {} exceeds MAX_SCRIPT_OPS ({MAX_SCRIPT_OPS})",
            ops.len()
        )));
    }
    if ops.is_empty() {
        return Ok(UiScriptReport {
            ops_applied: 0,
            focused_node: engine.focused.map(|id| id.0),
            snapshot_bytes: None,
            outcomes: Vec::new(),
        });
    }
    let rollback = encode_suid(engine)?;
    let prev_dirty = engine.dirty_flags();
    match apply_script_inner(engine, ops) {
        Ok(rep) => Ok(rep),
        Err(err) => {
            if let Ok(mut prev) = decode_suid(&rollback) {
                if prev_dirty != 0 {
                    prev.mark_dirty(prev_dirty);
                }
                *engine = prev;
            }
            Err(err)
        }
    }
}

pub(crate) fn apply_script_inner(
    engine: &mut UiEngine,
    ops: &[UiScriptOp],
) -> Result<UiScriptReport, Error> {
    if ops.len() > MAX_SCRIPT_OPS {
        return Err(ui_err(format!(
            "UI script length {} exceeds MAX_SCRIPT_OPS ({MAX_SCRIPT_OPS})",
            ops.len()
        )));
    }
    if ops.is_empty() {
        return Ok(UiScriptReport {
            ops_applied: 0,
            focused_node: engine.focused.map(|id| id.0),
            snapshot_bytes: None,
            outcomes: Vec::new(),
        });
    }
    engine.update()?;
    let mut report = UiScriptReport::default();
    let mut saved_snapshot: Option<Vec<u8>> = None;

    for op in ops {
        match op {
            UiScriptOp::Click { x, y } => {
                if !x.is_finite() || !y.is_finite() {
                    return Err(ui_err("Click coordinates must be finite"));
                }
                if let Some(hit) = hit_test(engine, *x, *y, true) {
                    if engine.is_node_focusable(hit) {
                        let changed = engine.set_focus(Some(hit))?;
                        if changed {
                            report.outcomes.push(UiActionOutcome {
                                kind: "focus_changed".into(),
                                node: hit.0,
                                value: 0.0,
                                detail: engine.tree.nodes[hit.index()].key.clone(),
                            });
                        }
                    }
                    // For Sliders, clicking directly maps x coordinate onto [min..=max].
                    if let WidgetKind::Slider { min, max, .. } = engine.tree.nodes[hit.index()].kind
                    {
                        let rect = engine.rect_of(hit).unwrap_or_default();
                        let thumb_sz = dmath::max(4.0, dmath::min(rect.h - 4.0, 16.0));
                        let inset = dmath::max(6.0, thumb_sz * 0.5);
                        let track_x = rect.x + inset;
                        let track_w = dmath::max(1.0, rect.w - inset * 2.0);
                        let t = f64::from(dmath::clamp((*x - track_x) / track_w, 0.0, 1.0));
                        let raw_val =
                            (f64::from(min) + (f64::from(max) - f64::from(min)) * t) as f32;
                        let applied = engine.set_slider_value(hit, raw_val)?;
                        report.outcomes.push(UiActionOutcome {
                            kind: "value_changed".into(),
                            node: hit.0,
                            value: applied,
                            detail: engine.tree.nodes[hit.index()].action.clone(),
                        });
                    } else if engine.tree.nodes[hit.index()].kind.is_interactive() {
                        let out = activate_node(engine, hit)?;
                        report.outcomes.push(out);
                    }
                }
            }
            UiScriptOp::Focus { dir } => {
                let prev = engine.focused;
                let next = move_focus(engine, *dir)?;
                if next != prev
                    && let Some(id) = next
                {
                    report.outcomes.push(UiActionOutcome {
                        kind: "focus_changed".into(),
                        node: id.0,
                        value: 0.0,
                        detail: engine.tree.nodes[id.index()].key.clone(),
                    });
                }
            }
            UiScriptOp::Activate => {
                if let Some(fid) = engine.focused {
                    let out = activate_node(engine, fid)?;
                    report.outcomes.push(out);
                }
            }
            UiScriptOp::Scroll { node, dx, dy } => {
                if !dx.is_finite() || !dy.is_finite() {
                    return Err(ui_err("Scroll delta must be finite"));
                }
                let id = NodeId(*node);
                let (ox, oy) = match engine.tree.get(id).map(|n| &n.kind) {
                    Some(WidgetKind::Scroll {
                        offset_x, offset_y, ..
                    }) => (*offset_x, *offset_y),
                    _ => {
                        return Err(ui_err(format!("Scroll op target {:?} is not Scroll", id)));
                    }
                };
                let (nx, ny) = engine.set_scroll_offset(id, ox + *dx, oy + *dy)?;
                report.outcomes.push(UiActionOutcome {
                    kind: "scrolled".into(),
                    node: *node,
                    value: canon_f32(ny),
                    detail: format!("{}:{nx:.1},{ny:.1}", engine.tree.nodes[id.index()].key),
                });
            }
            UiScriptOp::SetSlider { node, value } => {
                let id = NodeId(*node);
                let applied = engine.set_slider_value(id, *value)?;
                report.outcomes.push(UiActionOutcome {
                    kind: "value_changed".into(),
                    node: *node,
                    value: applied,
                    detail: engine.tree.nodes[id.index()].action.clone(),
                });
            }
            UiScriptOp::ToggleCheck { node } => {
                let id = NodeId(*node);
                let val = engine.toggle_bool_widget(id)?;
                report.outcomes.push(UiActionOutcome {
                    kind: "value_changed".into(),
                    node: *node,
                    value: if val { 1.0 } else { 0.0 },
                    detail: engine.tree.nodes[id.index()].action.clone(),
                });
            }
            UiScriptOp::SelectChoice { node, index } => {
                let id = NodeId(*node);
                let applied = engine.select_choice(id, *index)?;
                report.outcomes.push(UiActionOutcome {
                    kind: "value_changed".into(),
                    node: *node,
                    value: applied as f32,
                    detail: engine.tree.nodes[id.index()].action.clone(),
                });
            }
            UiScriptOp::Resize { width, height } => {
                engine.set_viewport(*width, *height)?;
                report.outcomes.push(UiActionOutcome {
                    kind: "resized".into(),
                    node: 0,
                    value: canon_f32(*width),
                    detail: format!("{width}x{height}"),
                });
            }
            UiScriptOp::Snapshot => {
                let bytes = encode_suid(engine)?;
                report.snapshot_bytes = Some(bytes.len());
                saved_snapshot = Some(bytes);
            }
            UiScriptOp::Restore => {
                let Some(ref bytes) = saved_snapshot else {
                    return Err(ui_err(
                        "Restore op requires a prior Snapshot op in the script",
                    ));
                };
                *engine = decode_suid(bytes)?;
            }
        }
        engine.update()?;
        report.ops_applied = report.ops_applied.saturating_add(1);
    }

    report.focused_node = engine.focused.map(|id| id.0);
    Ok(report)
}
