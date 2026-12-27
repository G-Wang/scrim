//! Reflected ECS resources/events, opaque `"ui::state"` [`UiStore`], `ui::step`
//! system, 3 control-protocol plugin methods (`ui::describe`, `ui::probe`,
//! `ui::script`), and 7 non-vacuous `ui::*` assertions.

use scrim_core::{App, Assertion, Ctx, Error, Method, Plugin, Sim, Value, reflect, reflect_enum};
use serde_json::json;

use crate::checkpoint::{decode_suid, encode_suid};
use crate::input::UiScriptOp;
use crate::layout::UiEngine;
use crate::qa::{UiQaBudgets, describe_ui_json, evaluate_qa, probe_ui_json};
use crate::{canon_f32, opt_bool_param, opt_f32_param, reject_unknown_params, ui_err};

reflect! {
    /// Global configuration resource for the deterministic `ui` plugin.
    pub struct UiConfig {
        pub viewport_w: f32 ["px"] [64.0..=8192.0] = 1280.0,
        pub viewport_h: f32 ["px"] [64.0..=8192.0] = 720.0,
        pub min_hit_target_px: f32 ["px"] [1.0..=256.0] = 24.0,
        pub min_contrast_normal: f32 [1.0..=21.0] = 4.5,
        pub min_contrast_large: f32 [1.0..=21.0] = 3.0,
        pub check_unbound: bool = true,
    }
}

reflect! {
    /// Reflected per-tick UI layout, batch, focus, and QA telemetry resource.
    ///
    /// Transient pipeline/cache counters (`layout_passes`, `paint_passes`,
    /// `wrap_cache_hits`, `wrap_cache_misses`) are deliberately excluded from
    /// this hashed resource so `Sim::snapshot()` / `Sim::restore()` stay
    /// bit-exact; inspect them via [`UiEngine::stats`] or `ui::describe`.
    pub struct UiTelemetry {
        pub steps: u64 = 0,
        pub node_count: u32 = 0,
        pub interactive_count: u32 = 0,
        pub focusable_count: u32 = 0,
        pub text_checked_count: u32 = 0,
        pub batch_count: u32 = 0,
        pub quad_count: u32 = 0,
        pub has_focus: bool = false,
        pub focused_node: u32 = 0,
        pub qa_config_hash: u64 = 0,
        pub overlap_count: u32 = 0,
        pub clip_count: u32 = 0,
        pub out_of_bounds_count: u32 = 0,
        pub small_hit_count: u32 = 0,
        pub low_contrast_count: u32 = 0,
        pub min_contrast_observed: f32 [0.0..=21.0] = 0.0,
        pub unreachable_focus_count: u32 = 0,
        pub unbound_count: u32 = 0,
    }
}

reflect_enum! {
    /// Kind tag for [`UiEvent`].
    pub enum UiEventKind {
        FocusChanged,
        Activated,
        ValueChanged,
        Scrolled,
        Resized,
        QaWarning,
    }
}

reflect! {
    /// Reflected simulation event emitted by `ui::step` and `ui::script`.
    pub struct UiEvent {
        pub kind: UiEventKind = UiEventKind::QaWarning,
        pub node: u32 = 0,
        pub value: f32 = 0.0,
        pub detail: String = String::new(),
    }
}

/// Snapshot-persisted opaque `"ui::state"` store wrapping [`UiEngine`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct UiStore {
    engine: UiEngine,
}

impl UiStore {
    pub fn new(engine: UiEngine) -> Self {
        Self { engine }
    }

    #[inline]
    pub fn engine(&self) -> &UiEngine {
        &self.engine
    }

    #[inline]
    pub fn engine_mut(&mut self) -> &mut UiEngine {
        &mut self.engine
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        encode_suid(&self.engine).expect("validated UiStore encodes canonically to SUID")
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, Error> {
        Ok(Self {
            engine: decode_suid(bytes)?,
        })
    }
}

fn validate_config(cfg: &UiConfig) -> Result<(), Error> {
    if !cfg.viewport_w.is_finite()
        || !cfg.viewport_h.is_finite()
        || !(64.0..=8192.0).contains(&cfg.viewport_w)
        || !(64.0..=8192.0).contains(&cfg.viewport_h)
    {
        return Err(ui_err(format!(
            "UiConfig viewport {}x{} out of range [64.0..=8192.0]",
            cfg.viewport_w, cfg.viewport_h
        )));
    }
    if !cfg.min_hit_target_px.is_finite() || !(1.0..=256.0).contains(&cfg.min_hit_target_px) {
        return Err(ui_err(format!(
            "UiConfig min_hit_target_px ({}) out of range [1.0..=256.0]",
            cfg.min_hit_target_px
        )));
    }
    if !cfg.min_contrast_normal.is_finite()
        || !(1.0..=21.0).contains(&cfg.min_contrast_normal)
        || !cfg.min_contrast_large.is_finite()
        || !(1.0..=21.0).contains(&cfg.min_contrast_large)
    {
        return Err(ui_err(
            "UiConfig min_contrast_normal / min_contrast_large out of range [1.0..=21.0]",
        ));
    }
    Ok(())
}

fn budgets_from_config(cfg: &UiConfig, large_scale_threshold: u8) -> UiQaBudgets {
    UiQaBudgets {
        min_hit_target_px: canon_f32(cfg.min_hit_target_px),
        min_contrast_normal: canon_f32(cfg.min_contrast_normal),
        min_contrast_large: canon_f32(cfg.min_contrast_large),
        large_scale_threshold,
        check_unbound: cfg.check_unbound,
    }
}

fn hash_qa_budgets(budgets: UiQaBudgets) -> u64 {
    let mut h = scrim_math::hash::Fnv1a64::new();
    h.write_str("scrim-ui-qa-budgets-v1");
    h.write_f32(budgets.min_hit_target_px);
    h.write_f32(budgets.min_contrast_normal);
    h.write_f32(budgets.min_contrast_large);
    h.write_u8(budgets.large_scale_threshold);
    h.write_bool(budgets.check_unbound);
    h.finish()
}

fn apply_telemetry_snapshot(
    tel: &mut UiTelemetry,
    node_count: u32,
    batch_count: u32,
    quad_count: u32,
    focused: Option<crate::tree::NodeId>,
    qa_opt: Option<(u64, &crate::qa::UiQaReport)>,
) {
    tel.node_count = node_count;
    tel.batch_count = batch_count;
    tel.quad_count = quad_count;
    tel.has_focus = focused.is_some();
    tel.focused_node = focused.map_or(0, |id| id.0);

    if let Some((cfg_hash, qa)) = qa_opt {
        tel.qa_config_hash = cfg_hash;
        tel.interactive_count = qa.interactive_count;
        tel.focusable_count = qa.focusable_count;
        tel.text_checked_count = qa.text_checked_count;
        tel.overlap_count = qa.overlap_count;
        tel.clip_count = qa.clip_count;
        tel.out_of_bounds_count = qa.out_of_bounds_count;
        tel.small_hit_count = qa.small_hit_count;
        tel.low_contrast_count = qa.low_contrast_count;
        tel.min_contrast_observed = canon_f32(qa.min_contrast_observed);
        tel.unreachable_focus_count = qa.unreachable_focus_count;
        tel.unbound_count = qa.unbound_count;
    }
}

/// Deterministic `ui::step` ECS tick system.
///
/// Validates all `UiConfig` bounds even when `dt == 0.0`, runs dirty-flag
/// updates on `"ui::state"`, re-evaluates QA on the first step, on any dirty
/// update, or whenever `UiConfig` QA budgets change, and populates
/// [`UiTelemetry`] and [`UiEvent`].
pub fn step_ui(ctx: &mut Ctx<'_>) -> Result<(), Error> {
    let cfg = ctx.res::<UiConfig>()?.clone();
    validate_config(&cfg)?;

    let mut store = ctx.opaque_mut::<UiStore>()?;
    let engine = store.engine_mut();
    engine.set_viewport(cfg.viewport_w, cfg.viewport_h)?;
    let ran_update = engine.update()?;

    let budgets = budgets_from_config(&cfg, engine.theme.contrast.large_scale_threshold);
    let budgets_hash = hash_qa_budgets(budgets);

    let mut tel = ctx.res_mut::<UiTelemetry>()?;
    let first_step = tel.steps == 0;
    let budgets_changed = tel.qa_config_hash != budgets_hash;
    tel.steps = tel.steps.saturating_add(1);
    let need_qa = first_step || ran_update || budgets_changed;

    let qa_report = if need_qa {
        Some(evaluate_qa(engine, budgets))
    } else {
        None
    };

    let dl = engine.display_list();
    apply_telemetry_snapshot(
        &mut tel,
        engine.tree.len() as u32,
        dl.batches.len() as u32,
        dl.quads.len() as u32,
        engine.focused,
        qa_report.as_ref().map(|qa| (budgets_hash, qa)),
    );
    drop(tel);
    drop(store);

    if let Some(qa) = qa_report {
        for w in qa.warnings {
            ctx.send(UiEvent {
                kind: UiEventKind::QaWarning,
                node: w.node,
                value: 0.0,
                detail: format!("{}: {}", w.code, w.detail),
            })?;
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Control-Protocol Plugin Methods (`ui::describe`, `ui::probe`, `ui::script`)
// ---------------------------------------------------------------------------

fn method_describe(sim: &mut Sim, params: &Value) -> Result<Value, Error> {
    reject_unknown_params("ui::describe", params, &[])?;
    let cfg = sim.world.try_resource::<UiConfig>()?.clone();
    validate_config(&cfg)?;
    let store = sim.world.try_opaque::<UiStore>()?;
    let budgets = budgets_from_config(&cfg, store.engine().theme.contrast.large_scale_threshold);
    Ok(describe_ui_json(store.engine(), budgets))
}

fn method_probe(sim: &mut Sim, params: &Value) -> Result<Value, Error> {
    reject_unknown_params("ui::probe", params, &["x", "y"])?;
    let x = params
        .get("x")
        .and_then(Value::as_f64)
        .map(|v| v as f32)
        .filter(|v| v.is_finite())
        .ok_or_else(|| ui_err("ui::probe requires finite numeric `x`"))?;
    let y = params
        .get("y")
        .and_then(Value::as_f64)
        .map(|v| v as f32)
        .filter(|v| v.is_finite())
        .ok_or_else(|| ui_err("ui::probe requires finite numeric `y`"))?;
    let store = sim.world.try_opaque::<UiStore>()?;
    Ok(probe_ui_json(store.engine(), x, y))
}

fn method_script(sim: &mut Sim, params: &Value) -> Result<Value, Error> {
    reject_unknown_params("ui::script", params, &["ops"])?;
    let ops_val = params
        .get("ops")
        .ok_or_else(|| ui_err("ui::script requires `ops` array"))?;
    let ops: Vec<UiScriptOp> = serde_json::from_value(ops_val.clone())
        .map_err(|e| ui_err(format!("invalid ui::script `ops`: {e}")))?;

    let mut cfg = sim.world.try_resource::<UiConfig>()?.clone();
    validate_config(&cfg)?;

    // Pre-validate Resize ops against UiConfig's reflected [64.0..=8192.0] range
    // before mutating any state.
    for op in &ops {
        if let UiScriptOp::Resize { width, height } = op
            && (!width.is_finite()
                || !height.is_finite()
                || !(64.0..=8192.0).contains(width)
                || !(64.0..=8192.0).contains(height))
        {
            return Err(ui_err(format!(
                "ui::script Resize {width}x{height} out of UiConfig range [64.0..=8192.0]"
            )));
        }
    }

    let elapsed = sim.try_elapsed().unwrap_or(0.0);
    let ev_tick = sim.world.try_events::<UiEvent>()?.floor();

    let (
        report,
        node_count,
        batch_count,
        quad_count,
        focused,
        budgets_hash,
        qa,
        rollback_bytes,
        prev_dirty,
    ) = {
        let mut store = sim.world.try_opaque_mut::<UiStore>()?;
        let eng = store.engine_mut();
        let rollback = encode_suid(eng)?;
        let prev_dirty = eng.dirty_flags();
        let res = (|| -> Result<crate::input::UiScriptReport, Error> {
            if !ops.is_empty() {
                eng.set_viewport(cfg.viewport_w, cfg.viewport_h)?;
            }
            crate::input::apply_script_inner(eng, &ops)
        })();
        let rep = match res {
            Ok(r) => r,
            Err(err) => {
                if let Ok(mut prev) = decode_suid(&rollback) {
                    if prev_dirty != 0 {
                        prev.mark_dirty(prev_dirty);
                    }
                    *eng = prev;
                }
                return Err(err);
            }
        };
        cfg.viewport_w = eng.viewport_w;
        cfg.viewport_h = eng.viewport_h;
        let budgets = budgets_from_config(&cfg, eng.theme.contrast.large_scale_threshold);
        let b_hash = hash_qa_budgets(budgets);
        let qa = evaluate_qa(eng, budgets);
        let dl = eng.display_list();
        (
            rep,
            eng.tree.len() as u32,
            dl.batches.len() as u32,
            dl.quads.len() as u32,
            eng.focused,
            b_hash,
            qa,
            rollback,
            prev_dirty,
        )
    };

    // Emit UiEvent records via World::send_event; roll back UiStore if event send fails.
    for out in &report.outcomes {
        let kind = match out.kind.as_str() {
            "focus_changed" => UiEventKind::FocusChanged,
            "activated" => UiEventKind::Activated,
            "value_changed" => UiEventKind::ValueChanged,
            "scrolled" => UiEventKind::Scrolled,
            "resized" => UiEventKind::Resized,
            _ => UiEventKind::QaWarning,
        };
        if let Err(err) = sim.world.send_event(
            ev_tick,
            elapsed,
            UiEvent {
                kind,
                node: out.node,
                value: out.value,
                detail: out.detail.clone(),
            },
        ) {
            if let Ok(mut store) = sim.world.try_opaque_mut::<UiStore>()
                && let Ok(mut prev) = decode_suid(&rollback_bytes)
            {
                if prev_dirty != 0 {
                    prev.mark_dirty(prev_dirty);
                }
                *store.engine_mut() = prev;
            }
            return Err(err);
        }
    }

    // Commit synchronized UiConfig viewport and UiTelemetry (zero UiEngine clone!).
    if let Ok(mut cfg_res) = sim.world.try_resource_mut::<UiConfig>() {
        cfg_res.viewport_w = cfg.viewport_w;
        cfg_res.viewport_h = cfg.viewport_h;
    }
    if let Ok(mut tel) = sim.world.try_resource_mut::<UiTelemetry>() {
        apply_telemetry_snapshot(
            &mut tel,
            node_count,
            batch_count,
            quad_count,
            focused,
            Some((budgets_hash, &qa)),
        );
    }

    serde_json::to_value(&report).map_err(|e| ui_err(format!("serialize ui::script report: {e}")))
}

/// Plugin control methods contributed by [`PLUGIN`].
pub const METHODS: &[Method] = &[
    Method {
        name: "describe",
        params: "{}",
        doc: "Return full UI node tree, computed rects, display-list stats, and WCAG QA report JSON (read-only)",
        f: method_describe,
    },
    Method {
        name: "probe",
        params: "{x: f32, y: f32}",
        doc: "Reverse-paint hit test returning topmost interactive and visible UI nodes at (x, y) (read-only)",
        f: method_probe,
    },
    Method {
        name: "script",
        params: "{ops: UiScriptOp[]}",
        doc: "Execute atomic deterministic UI interaction script (Click, Focus, Activate, Scroll, SetSlider, ToggleCheck, SelectChoice, Resize, Snapshot, Restore)",
        f: method_script,
    },
];

// ---------------------------------------------------------------------------
// 7 Non-Vacuous Built-In `ui::*` Scenario Assertions
// ---------------------------------------------------------------------------

fn read_tel_and_qa_with(
    name: &str,
    sim: &Sim,
    build_budgets: impl FnOnce(&UiConfig, u8) -> UiQaBudgets,
) -> Result<(UiTelemetry, crate::qa::UiQaReport), Error> {
    let cfg = sim.world.try_resource::<UiConfig>()?.clone();
    let tel = sim.world.try_resource::<UiTelemetry>()?.clone();
    if tel.steps == 0 {
        return Err(Error::invariant(format!(
            "{name} failed (vacuous): ui::step never ran (steps == 0)"
        )));
    }
    let store = sim.world.try_opaque::<UiStore>()?;
    if store.engine().dirty_flags() != 0 {
        return Err(Error::invariant(format!(
            "{name} failed: UI tree has pending unstepped mutations (dirty_flags != 0); step simulation before asserting"
        )));
    }
    let budgets = build_budgets(&cfg, store.engine().theme.contrast.large_scale_threshold);
    let qa = evaluate_qa(store.engine(), budgets);
    Ok((tel, qa))
}

fn require_evaluated(name: &str, evaluated: u32, subject: &str) -> Result<(), Error> {
    if evaluated == 0 {
        return Err(Error::invariant(format!(
            "{name} failed (vacuous): 0 {subject} evaluated"
        )));
    }
    Ok(())
}

fn assert_no_overlap(sim: &Sim, params: &Value) -> Result<Value, Error> {
    reject_unknown_params("ui::no_overlap", params, &[])?;
    let (_tel, qa) = read_tel_and_qa_with("ui::no_overlap", sim, budgets_from_config)?;
    require_evaluated("ui::no_overlap", qa.visible_node_count, "visible UI nodes")?;
    if qa.overlap_count > 0 {
        return Err(Error::invariant(format!(
            "ui::no_overlap failed: {} overlapping pair(s) (W-UI-OVERLAP)",
            qa.overlap_count
        )));
    }
    Ok(json!({ "ok": true, "visible_nodes": qa.visible_node_count, "overlap_count": 0 }))
}

fn assert_no_clip(sim: &Sim, params: &Value) -> Result<Value, Error> {
    reject_unknown_params("ui::no_clip", params, &[])?;
    let (_tel, qa) = read_tel_and_qa_with("ui::no_clip", sim, budgets_from_config)?;
    require_evaluated("ui::no_clip", qa.visible_node_count, "visible UI nodes")?;
    if qa.clip_count > 0 {
        return Err(Error::invariant(format!(
            "ui::no_clip failed: {} node(s) clipped by non-Scroll parent (W-UI-CLIP)",
            qa.clip_count
        )));
    }
    Ok(json!({ "ok": true, "visible_nodes": qa.visible_node_count, "clip_count": 0 }))
}

fn assert_in_bounds(sim: &Sim, params: &Value) -> Result<Value, Error> {
    reject_unknown_params("ui::in_bounds", params, &[])?;
    let (_tel, qa) = read_tel_and_qa_with("ui::in_bounds", sim, budgets_from_config)?;
    require_evaluated("ui::in_bounds", qa.visible_node_count, "visible UI nodes")?;
    if qa.out_of_bounds_count > 0 {
        return Err(Error::invariant(format!(
            "ui::in_bounds failed: {} node(s) outside viewport bounds (W-UI-BOUNDS)",
            qa.out_of_bounds_count
        )));
    }
    Ok(json!({ "ok": true, "visible_nodes": qa.visible_node_count, "out_of_bounds_count": 0 }))
}

fn assert_min_hit_target(sim: &Sim, params: &Value) -> Result<Value, Error> {
    reject_unknown_params("ui::min_hit_target", params, &["min_px"])?;
    let cfg = sim.world.try_resource::<UiConfig>()?.clone();
    let min_px = opt_f32_param(
        "ui::min_hit_target",
        params,
        "min_px",
        cfg.min_hit_target_px,
    )?;
    if !(1.0..=256.0).contains(&min_px) {
        return Err(Error::path(format!(
            "ui::min_hit_target param `min_px` = {min_px} out of range [1.0..=256.0]"
        )));
    }
    let (_tel, qa) = read_tel_and_qa_with("ui::min_hit_target", sim, |c, th| {
        let mut b = budgets_from_config(c, th);
        b.min_hit_target_px = min_px;
        b
    })?;
    require_evaluated(
        "ui::min_hit_target",
        qa.interactive_count,
        "interactive UI nodes",
    )?;
    if qa.small_hit_count > 0 {
        return Err(Error::invariant(format!(
            "ui::min_hit_target failed: {} interactive node(s) smaller than {min_px}px (W-UI-HIT-TARGET)",
            qa.small_hit_count
        )));
    }
    Ok(json!({ "ok": true, "interactive_count": qa.interactive_count, "min_px": min_px }))
}

fn assert_min_contrast(sim: &Sim, params: &Value) -> Result<Value, Error> {
    reject_unknown_params("ui::min_contrast", params, &["min_normal", "min_large"])?;
    let cfg = sim.world.try_resource::<UiConfig>()?.clone();
    let min_normal = opt_f32_param(
        "ui::min_contrast",
        params,
        "min_normal",
        cfg.min_contrast_normal,
    )?;
    let min_large = opt_f32_param(
        "ui::min_contrast",
        params,
        "min_large",
        cfg.min_contrast_large,
    )?;
    if !(1.0..=21.0).contains(&min_normal) || !(1.0..=21.0).contains(&min_large) {
        return Err(Error::path(
            "ui::min_contrast thresholds must be within [1.0..=21.0]",
        ));
    }
    let (_tel, qa) = read_tel_and_qa_with("ui::min_contrast", sim, |c, th| {
        let mut b = budgets_from_config(c, th);
        b.min_contrast_normal = min_normal;
        b.min_contrast_large = min_large;
        b
    })?;
    require_evaluated("ui::min_contrast", qa.text_checked_count, "text UI nodes")?;
    if qa.low_contrast_count > 0 {
        return Err(Error::invariant(format!(
            "ui::min_contrast failed: {} text node(s) below WCAG threshold (min_observed={:.2}:1, W-UI-CONTRAST)",
            qa.low_contrast_count, qa.min_contrast_observed
        )));
    }
    Ok(json!({
        "ok": true,
        "text_checked_count": qa.text_checked_count,
        "min_contrast_observed": qa.min_contrast_observed,
    }))
}

fn assert_no_unreachable_focus(sim: &Sim, params: &Value) -> Result<Value, Error> {
    reject_unknown_params("ui::no_unreachable_focus", params, &[])?;
    let (_tel, qa) = read_tel_and_qa_with("ui::no_unreachable_focus", sim, budgets_from_config)?;
    require_evaluated(
        "ui::no_unreachable_focus",
        qa.focusable_count,
        "focusable UI nodes",
    )?;
    if qa.unreachable_focus_count > 0 {
        return Err(Error::invariant(format!(
            "ui::no_unreachable_focus failed: {} focusable node(s) unreachable (W-UI-FOCUS)",
            qa.unreachable_focus_count
        )));
    }
    Ok(json!({ "ok": true, "focusable_count": qa.focusable_count, "unreachable_focus_count": 0 }))
}

fn assert_readable(sim: &Sim, params: &Value) -> Result<Value, Error> {
    reject_unknown_params(
        "ui::readable",
        params,
        &["min_px", "min_normal", "min_large", "require_bound"],
    )?;
    let cfg = sim.world.try_resource::<UiConfig>()?.clone();
    let min_px = opt_f32_param("ui::readable", params, "min_px", cfg.min_hit_target_px)?;
    let min_normal = opt_f32_param(
        "ui::readable",
        params,
        "min_normal",
        cfg.min_contrast_normal,
    )?;
    let min_large = opt_f32_param("ui::readable", params, "min_large", cfg.min_contrast_large)?;
    let require_bound = opt_bool_param("ui::readable", params, "require_bound", cfg.check_unbound)?;

    if !(1.0..=256.0).contains(&min_px)
        || !(1.0..=21.0).contains(&min_normal)
        || !(1.0..=21.0).contains(&min_large)
    {
        return Err(Error::path("ui::readable threshold parameter out of range"));
    }

    let (_tel, qa) = read_tel_and_qa_with("ui::readable", sim, |_c, th| UiQaBudgets {
        min_hit_target_px: min_px,
        min_contrast_normal: min_normal,
        min_contrast_large: min_large,
        large_scale_threshold: th,
        check_unbound: require_bound,
    })?;
    require_evaluated("ui::readable", qa.visible_node_count, "visible UI nodes")?;
    require_evaluated("ui::readable", qa.interactive_count, "interactive UI nodes")?;
    require_evaluated("ui::readable", qa.text_checked_count, "text UI nodes")?;
    require_evaluated("ui::readable", qa.focusable_count, "focusable UI nodes")?;

    let mut failures: Vec<String> = Vec::new();
    if qa.overlap_count > 0 {
        failures.push(format!("overlap={} (W-UI-OVERLAP)", qa.overlap_count));
    }
    if qa.clip_count > 0 {
        failures.push(format!("clip={} (W-UI-CLIP)", qa.clip_count));
    }
    if qa.out_of_bounds_count > 0 {
        failures.push(format!(
            "out_of_bounds={} (W-UI-BOUNDS)",
            qa.out_of_bounds_count
        ));
    }
    if qa.small_hit_count > 0 {
        failures.push(format!(
            "small_hit={} (W-UI-HIT-TARGET)",
            qa.small_hit_count
        ));
    }
    if qa.low_contrast_count > 0 {
        failures.push(format!(
            "low_contrast={} (W-UI-CONTRAST)",
            qa.low_contrast_count
        ));
    }
    if qa.unreachable_focus_count > 0 {
        failures.push(format!(
            "unreachable_focus={} (W-UI-FOCUS)",
            qa.unreachable_focus_count
        ));
    }
    if require_bound && qa.unbound_count > 0 {
        failures.push(format!("unbound={} (W-UI-UNBOUND)", qa.unbound_count));
    }

    if !failures.is_empty() {
        return Err(Error::invariant(format!(
            "ui::readable failed: {}",
            failures.join(", ")
        )));
    }
    Ok(json!({
        "ok": true,
        "visible_nodes": qa.visible_node_count,
        "interactive_count": qa.interactive_count,
        "text_checked_count": qa.text_checked_count,
        "focusable_count": qa.focusable_count,
        "min_contrast_observed": qa.min_contrast_observed,
    }))
}

/// Built-in non-vacuous UI QA assertions contributed by [`PLUGIN`].
pub const ASSERTIONS: &[Assertion] = &[
    Assertion {
        name: "no_overlap",
        params: "{}",
        doc: "Assert UI stepped, evaluated >= 1 visible node, and detected zero overlapping non-Stack siblings or interactive widgets (W-UI-OVERLAP)",
        f: assert_no_overlap,
    },
    Assertion {
        name: "no_clip",
        params: "{}",
        doc: "Assert UI stepped, evaluated >= 1 visible node, and detected zero nodes overflowing non-Scroll parent containers (W-UI-CLIP)",
        f: assert_no_clip,
    },
    Assertion {
        name: "in_bounds",
        params: "{}",
        doc: "Assert UI stepped, evaluated >= 1 visible node, and detected zero non-Scroll nodes outside viewport bounds (W-UI-BOUNDS)",
        f: assert_in_bounds,
    },
    Assertion {
        name: "min_hit_target",
        params: "{min_px?: f32}",
        doc: "Assert UI stepped, evaluated >= 1 interactive node, and verified all interactive hit targets >= min_px (W-UI-HIT-TARGET)",
        f: assert_min_hit_target,
    },
    Assertion {
        name: "min_contrast",
        params: "{min_normal?: f32, min_large?: f32}",
        doc: "Assert UI stepped, evaluated >= 1 text node, and verified all text meets WCAG 2.1 contrast thresholds (W-UI-CONTRAST)",
        f: assert_min_contrast,
    },
    Assertion {
        name: "no_unreachable_focus",
        params: "{}",
        doc: "Assert UI stepped, evaluated >= 1 focusable node, and verified every focusable node is reachable and visible (W-UI-FOCUS)",
        f: assert_no_unreachable_focus,
    },
    Assertion {
        name: "readable",
        params: "{min_px?: f32, min_normal?: f32, min_large?: f32, require_bound?: bool}",
        doc: "Composite UI QA invariant asserting no_overlap, no_clip, in_bounds, min_hit_target, min_contrast, no_unreachable_focus, and optionally bound actions",
        f: assert_readable,
    },
];

fn build_plugin(app: &mut App) {
    app.resource(UiConfig::default())
        .resource(UiTelemetry::default())
        .event::<UiEvent>()
        .opaque(
            "ui::state",
            |_| UiStore::default(),
            UiStore::to_bytes,
            |bytes, _| UiStore::from_bytes(bytes),
        );

    app.system("ui::step", step_ui)
        .doc("deterministic dirty-flag UI layout, GPU-ready display-list paint, and WCAG 2.1 QA telemetry")
        .reads::<UiConfig>()
        .writes_opaque::<UiStore>()
        .writes::<UiTelemetry>()
        .emits::<UiEvent>();

    app.schedule(
        r#"
        [[tick]]
        name = "ui::step"
        "#,
    )
    .expect("valid scrim-ui schedule");
}

/// Core `ui` simulation plugin registering [`UiConfig`], [`UiTelemetry`],
/// [`UiEvent`], opaque `"ui::state"` ([`UiStore`]), `ui::step`, control methods
/// (`ui::describe`, `ui::probe`, `ui::script`), and 7 non-vacuous QA assertions.
pub static PLUGIN: Plugin = Plugin {
    name: "ui",
    doc: "Clean-room deterministic UI layout, dirty-flag display-list pipeline, software RGBA8 rasterizer, focus navigation, SUID checkpoints, and WCAG 2.1 QA",
    build: build_plugin,
    methods: METHODS,
    assertions: ASSERTIONS,
};
