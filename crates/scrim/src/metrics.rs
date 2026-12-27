//! Structured metric extraction, append-only JSONL history recording, and
//! baseline comparison (`scrim metrics extract | record | compare`).
//!
//! Pure artifact commands operating with zero global state, zero `HashMap`/
//! `HashSet`, TOCTOU-resistant bounded regular-file reads (Unix `(dev, ino)`
//! verified), atomic writes via [`crate::errors::replace_file`], and RFC-4180
//! CSV/TSV export with spreadsheet formula neutralization on text columns.

use crate::errors::{
    canonicalize_json_zeros, io_err, read_bounded_regular_file, replace_file, scenario_err, usage,
    validate_output_file_arg,
};
use crate::game::CmdResult;
use scrim_core::perf::{TimingLane, compute_stats};
use scrim_core::{DecodeLimits, Error, Recording, Value};
use serde::{Deserialize, Serialize};
use serde_json::{Map, json};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

/// Maximum single artifact input size (`64 MiB`).
pub const MAX_ARTIFACT_BYTES: u64 = 64 * 1024 * 1024;
/// Maximum JSONL metrics store size (`64 MiB`).
pub const MAX_METRICS_STORE_BYTES: u64 = 64 * 1024 * 1024;
/// Maximum number of records stored in one metrics JSONL file.
pub const MAX_METRICS_LINES: usize = 100_000;

/// Supported input artifact kinds for `scrim metrics`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ArtifactKind {
    Auto,
    Run,
    Perf,
    Trace,
    Rec,
    Inspect,
    Clip,
    ImgDiff,
}

impl ArtifactKind {
    fn parse(raw: &str, flag: &str) -> Result<Self, Error> {
        match raw {
            "auto" => Ok(Self::Auto),
            "run" => Ok(Self::Run),
            "perf" => Ok(Self::Perf),
            "trace" => Ok(Self::Trace),
            "rec" => Ok(Self::Rec),
            "inspect" => Ok(Self::Inspect),
            "clip" => Ok(Self::Clip),
            "img-diff" => Ok(Self::ImgDiff),
            other => Err(usage(format!(
                "`{flag}` expects `auto|run|perf|trace|rec|inspect|clip|img-diff`, got `{other}`"
            ))),
        }
    }
}

/// Export format for `scrim metrics extract`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum OutputFormat {
    Json,
    Csv,
    Tsv,
}

impl OutputFormat {
    fn parse(raw: &str) -> Result<Self, Error> {
        match raw {
            "json" => Ok(Self::Json),
            "csv" => Ok(Self::Csv),
            "tsv" => Ok(Self::Tsv),
            other => Err(usage(format!(
                "`--format` expects `json`, `csv`, or `tsv`, got `{other}`"
            ))),
        }
    }

    const fn as_str(self) -> &'static str {
        match self {
            Self::Json => "json",
            Self::Csv => "csv",
            Self::Tsv => "tsv",
        }
    }
}

/// Metric regression directionality for `scrim metrics compare`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MetricDir {
    LowerIsBetter,
    HigherIsBetter,
    Exact,
}

impl MetricDir {
    fn parse(raw: &str) -> Result<Self, Error> {
        match raw {
            "lower_is_better" => Ok(Self::LowerIsBetter),
            "higher_is_better" => Ok(Self::HigherIsBetter),
            "exact" => Ok(Self::Exact),
            other => Err(usage(format!(
                "invalid rule direction `{other}`; expected `lower_is_better`, `higher_is_better`, or `exact`"
            ))),
        }
    }
}

#[derive(Clone, Debug)]
struct CompareRule {
    key: String,
    dir: MetricDir,
    abs_tol: Option<f64>,
    rel_tol_pct: Option<f64>,
}

#[derive(Clone, Debug)]
struct SeriesRow {
    metric: String,
    tick: Option<u64>,
    elapsed_s: Option<f64>,
    value: f64,
    unit: String,
}

#[derive(Clone, Debug)]
struct ExtractedArtifact {
    kind: String,
    env: Value,
    meta: BTreeMap<String, Value>,
    metrics: BTreeMap<String, f64>,
    units: BTreeMap<String, String>,
    exact: BTreeMap<String, Value>,
    series: Vec<SeriesRow>,
    zero_sample_metrics: BTreeSet<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct StoreRecord {
    label: String,
    #[serde(default)]
    tags: BTreeMap<String, String>,
    source: String,
    kind: String,
    #[serde(default)]
    env: Value,
    #[serde(default)]
    meta: BTreeMap<String, Value>,
    #[serde(default)]
    metrics: BTreeMap<String, f64>,
    #[serde(default)]
    exact: BTreeMap<String, Value>,
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    zero_sample_metrics: BTreeSet<String>,
}

/// Dispatches `scrim metrics <extract|record|compare> ...`.
pub fn cmd_metrics(args: &[String]) -> CmdResult {
    let Some((sub, rest)) = args.split_first() else {
        return Err(usage(
            "`metrics` requires a subcommand: `extract`, `record`, or `compare`",
        ));
    };
    match sub.as_str() {
        "extract" => cmd_metrics_extract(rest),
        "record" => cmd_metrics_record(rest),
        "compare" => cmd_metrics_compare(rest),
        other => Err(usage(format!(
            "unknown `metrics` subcommand `{other}`; expected `extract`, `record`, or `compare`"
        ))),
    }
}

// ---------------------------------------------------------------------------
// Shared CLI & parsing helpers
// ---------------------------------------------------------------------------

#[inline]
fn canon_zero(v: f64) -> f64 {
    if v == 0.0 { 0.0 } else { v }
}

fn next_val<'a>(args: &'a [String], idx: &mut usize, flag: &str) -> Result<&'a str, Error> {
    *idx += 1;
    args.get(*idx)
        .map(String::as_str)
        .ok_or_else(|| usage(format!("`{flag}` requires a value")))
}

fn set_once<T>(slot: &mut Option<T>, val: T, flag: &str, cmd: &str) -> Result<(), Error> {
    if slot.is_some() {
        return Err(usage(format!("duplicate `{flag}` flag for `{cmd}`")));
    }
    *slot = Some(val);
    Ok(())
}

fn parse_finite_f64(raw: &str, flag: &str) -> Result<f64, Error> {
    let v = raw
        .parse::<f64>()
        .map_err(|_| usage(format!("`{flag}` expects a finite number, got `{raw}`")))?;
    if !v.is_finite() {
        return Err(usage(format!("`{flag}` must be finite, got `{raw}`")));
    }
    Ok(canon_zero(v))
}

fn parse_non_neg_f64(raw: &str, flag: &str) -> Result<f64, Error> {
    let v = parse_finite_f64(raw, flag)?;
    if v < 0.0 {
        return Err(usage(format!("`{flag}` must be >= 0.0, got `{raw}`")));
    }
    Ok(v)
}

fn parse_lane(raw: &str) -> Result<TimingLane, Error> {
    match raw {
        "advisory" => Ok(TimingLane::Advisory),
        "strict" => Ok(TimingLane::Strict),
        other => Err(usage(format!(
            "`--lane` expects `advisory` or `strict`, got `{other}`"
        ))),
    }
}

fn parse_bound_kv(raw: &str, flag: &str) -> Result<(String, f64), Error> {
    let Some((k, v)) = raw.split_once('=') else {
        return Err(usage(format!("`{flag}` expects `key=VAL`, got `{raw}`")));
    };
    let key = k.trim();
    if key.is_empty() {
        return Err(usage(format!(
            "`{flag}` key before `=` must not be empty in `{raw}`"
        )));
    }
    Ok((key.to_string(), parse_finite_f64(v.trim(), flag)?))
}

fn parse_tag_kv(raw: &str) -> Result<(String, String), Error> {
    let Some((k, v)) = raw.split_once('=') else {
        return Err(usage(format!("`--tag` expects `k=v`, got `{raw}`")));
    };
    let key = k.trim();
    if key.is_empty() {
        return Err(usage(format!(
            "`--tag` key before `=` must not be empty in `{raw}`"
        )));
    }
    Ok((key.to_string(), v.to_string()))
}

/// Parses `key:dir[:abs=F][:rel=F]` from the right so `::`-scoped Scrim metric
/// keys (e.g. `systems.bench::step.median_mean_ms`) are preserved verbatim.
fn parse_rule_spec(raw: &str) -> Result<CompareRule, Error> {
    let mut rem = raw.trim();
    let mut abs_tol: Option<f64> = None;
    let mut rel_tol_pct: Option<f64> = None;

    while let Some((left, right)) = rem.rsplit_once(':') {
        let seg = right.trim();
        if let Some(val) = seg.strip_prefix("abs=") {
            if abs_tol.is_some() {
                return Err(usage(format!(
                    "duplicate `abs=` modifier in `--rule {raw}`"
                )));
            }
            abs_tol = Some(parse_non_neg_f64(val, "--rule abs=")?);
            rem = left;
        } else if let Some(val) = seg.strip_prefix("rel=") {
            if rel_tol_pct.is_some() {
                return Err(usage(format!(
                    "duplicate `rel=` modifier in `--rule {raw}`"
                )));
            }
            rel_tol_pct = Some(parse_non_neg_f64(val, "--rule rel=")?);
            rem = left;
        } else {
            break;
        }
    }

    let Some((key_raw, dir_raw)) = rem.rsplit_once(':') else {
        return Err(usage(format!(
            "`--rule` expects `key:dir[:abs=F][:rel=F]`, got `{raw}`"
        )));
    };
    let key = key_raw.trim();
    if key.is_empty() {
        return Err(usage(format!("`--rule` key must not be empty in `{raw}`")));
    }
    let dir = MetricDir::parse(dir_raw.trim())?;
    if dir == MetricDir::Exact && (abs_tol.is_some() || rel_tol_pct.is_some()) {
        return Err(usage(format!(
            "`--rule {raw}`: `exact` rules do not accept `abs=` or `rel=` tolerances"
        )));
    }
    Ok(CompareRule {
        key: key.to_string(),
        dir,
        abs_tol,
        rel_tol_pct,
    })
}

fn has_zero_sample(art: &ExtractedArtifact, key: &str) -> bool {
    art.zero_sample_metrics.contains(key)
        || art
            .zero_sample_metrics
            .iter()
            .any(|z| key.starts_with(&format!("{z}.")))
}

// ---------------------------------------------------------------------------
// Extraction across all 7 Scrim artifact kinds (single-read, TOCTOU-safe)
// ---------------------------------------------------------------------------

fn infer_unit(key: &str) -> &'static str {
    if key.ends_with(".n") || key.ends_with(".samples") || key.ends_with(".dropped_non_finite") {
        ""
    } else if key.ends_with("_ms")
        || key.contains(".step_ms.")
        || key.contains(".build_ms.")
        || key.starts_with("step_ms.")
        || key.starts_with("build_ms.")
        || key.starts_with("ms_per_tick")
        || key.ends_with("_ms_per_tick")
    {
        "ms"
    } else if key.starts_with("ticks_per_s") || key.contains(".ticks_per_s.") {
        "ticks/s"
    } else if key.ends_with("_bytes") || key.ends_with(".bytes") {
        "bytes"
    } else if key.ends_with("_s") || key.ends_with(".elapsed_s") {
        "s"
    } else if key.ends_with("_db") {
        "dB"
    } else if key.ends_with("_pct") {
        "%"
    } else {
        ""
    }
}

fn insert_metric(out: &mut ExtractedArtifact, key: impl Into<String>, val: f64) {
    if !val.is_finite() {
        return;
    }
    let key = key.into();
    let unit = infer_unit(&key).to_string();
    let clean = canon_zero(val);
    out.metrics.insert(key.clone(), clean);
    if !unit.is_empty() {
        out.units.insert(key, unit);
    }
}

fn collect_numeric_leaves(prefix: &str, val: &Value, out: &mut ExtractedArtifact) {
    match val {
        Value::Number(n) => {
            if let Some(f) = n.as_f64()
                && f.is_finite()
            {
                insert_metric(out, prefix, f);
            }
        }
        Value::Array(arr) => {
            for (idx, item) in arr.iter().enumerate() {
                collect_numeric_leaves(&format!("{prefix}.{idx}"), item, out);
            }
        }
        Value::Object(map) => {
            for (k, item) in map {
                collect_numeric_leaves(&format!("{prefix}.{k}"), item, out);
            }
        }
        _ => {}
    }
}

fn collect_numeric_leaves_into_map(prefix: &str, val: &Value, map_out: &mut BTreeMap<String, f64>) {
    match val {
        Value::Number(n) => {
            if let Some(f) = n.as_f64()
                && f.is_finite()
            {
                map_out.insert(prefix.to_string(), canon_zero(f));
            }
        }
        Value::Array(arr) => {
            for (idx, item) in arr.iter().enumerate() {
                collect_numeric_leaves_into_map(&format!("{prefix}.{idx}"), item, map_out);
            }
        }
        Value::Object(map) => {
            for (k, item) in map {
                collect_numeric_leaves_into_map(&format!("{prefix}.{k}"), item, map_out);
            }
        }
        _ => {}
    }
}

fn empty_extracted(kind: &str) -> ExtractedArtifact {
    ExtractedArtifact {
        kind: kind.to_string(),
        env: Value::Object(Map::new()),
        meta: BTreeMap::new(),
        metrics: BTreeMap::new(),
        units: BTreeMap::new(),
        exact: BTreeMap::new(),
        series: Vec::new(),
        zero_sample_metrics: BTreeSet::new(),
    }
}

fn extract_stats_object(prefix: &str, obj: &Map<String, Value>, out: &mut ExtractedArtifact) {
    for stat_key in [
        "n", "min", "max", "mean", "median", "mad", "iqr", "p50", "p95", "p99", "stddev", "cv",
    ] {
        if let Some(v) = obj.get(stat_key).and_then(Value::as_f64) {
            insert_metric(out, format!("{prefix}.{stat_key}"), v);
        }
    }
}

fn extract_run_json(obj: &Map<String, Value>) -> ExtractedArtifact {
    let mut out = empty_extracted("run");
    if let Some(v) = obj.get("scenario") {
        out.meta.insert("scenario".into(), v.clone());
    }
    if let Some(v) = obj.get("seed") {
        out.meta.insert("seed".into(), v.clone());
    }
    if let Some(v) = obj.get("ticks") {
        out.meta.insert("ticks".into(), v.clone());
        if let Some(f) = v.as_f64() {
            insert_metric(&mut out, "ticks", f);
        }
    }
    if let Some(v) = obj.get("tick_hz") {
        out.meta.insert("tick_hz".into(), v.clone());
    }
    if let Some(v) = obj.get("hash").and_then(Value::as_str) {
        out.meta.insert("sim_hash".into(), json!(v));
        out.exact.insert("sim_hash".into(), json!(v));
    }

    for k in [
        "wall_ms",
        "ticks_per_s",
        "entities",
        "elapsed_s",
        "events_total",
    ] {
        if let Some(v) = obj.get(k).and_then(Value::as_f64) {
            insert_metric(&mut out, k, v);
        }
    }
    if let (Some(wall), Some(ticks)) = (
        obj.get("wall_ms").and_then(Value::as_f64),
        obj.get("ticks").and_then(Value::as_f64),
    ) && ticks > 0.0
    {
        insert_metric(&mut out, "ms_per_tick", wall / ticks);
    }

    if let Some(Value::Array(systems)) = obj.get("systems") {
        for row in systems {
            let Some(name) = row.get("name").and_then(Value::as_str) else {
                continue;
            };
            for fkey in ["mean_ms", "p95_ms", "last_ms"] {
                if let Some(v) = row.get(fkey).and_then(Value::as_f64) {
                    insert_metric(&mut out, format!("systems.{name}.{fkey}"), v);
                }
            }
        }
    }

    if let Some(Value::Array(wc)) = obj.get("write_costs") {
        for row in wc {
            let Some(res) = row.get("resource").and_then(Value::as_str) else {
                continue;
            };
            for fkey in ["bytes", "range_check_ms_per_tick"] {
                if let Some(v) = row.get(fkey).and_then(Value::as_f64) {
                    insert_metric(&mut out, format!("write_costs.{res}.{fkey}"), v);
                }
            }
        }
    }

    if let Some(Value::Object(arts)) = obj.get("artifacts") {
        for kind in ["snapshot", "recording", "trace"] {
            if let Some(bytes) = arts
                .get(kind)
                .and_then(|v| v.get("bytes"))
                .and_then(Value::as_f64)
            {
                insert_metric(&mut out, format!("artifacts.{kind}.bytes"), bytes);
            }
        }
    }

    if let Some(printed) = obj.get("printed") {
        collect_numeric_leaves("printed", printed, &mut out);
    }

    out
}

fn extract_perf_json(obj: &Map<String, Value>) -> ExtractedArtifact {
    let mut out = empty_extracted("perf");
    if let Some(env) = obj.get("env") {
        out.env = env.clone();
    }
    for (src, dst) in [
        ("scenario", "scenario"),
        ("seed", "seed"),
        ("ticks", "ticks"),
        ("tick_hz", "tick_hz"),
    ] {
        if let Some(v) = obj.get(src) {
            out.meta.insert(dst.into(), v.clone());
        }
    }
    if let Some(h) = obj.get("hash").and_then(Value::as_str) {
        out.meta.insert("sim_hash".into(), json!(h));
        out.exact.insert("sim_hash".into(), json!(h));
    }

    let cmd = obj.get("command").and_then(Value::as_str).unwrap_or("");
    match cmd {
        "perf run" => {
            for stat_group in ["step_ms", "build_ms", "ticks_per_s"] {
                if let Some(Value::Object(m)) = obj.get(stat_group) {
                    extract_stats_object(stat_group, m, &mut out);
                }
            }
            if let Some(Value::Object(mpt)) = obj.get("ms_per_tick") {
                for k in ["median", "p95"] {
                    if let Some(v) = mpt.get(k).and_then(Value::as_f64) {
                        insert_metric(&mut out, format!("ms_per_tick.{k}"), v);
                    }
                }
            }
            for k in ["entities", "snapshot_bytes"] {
                if let Some(v) = obj.get(k).and_then(Value::as_f64) {
                    insert_metric(&mut out, k, v);
                }
            }
            if let Some(Value::Array(systems)) = obj.get("systems") {
                for row in systems {
                    let Some(name) = row.get("name").and_then(Value::as_str) else {
                        continue;
                    };
                    for fkey in ["median_mean_ms", "median_p95_ms", "max_p95_ms"] {
                        if let Some(v) = row.get(fkey).and_then(Value::as_f64) {
                            insert_metric(&mut out, format!("systems.{name}.{fkey}"), v);
                        }
                    }
                }
            }
        }
        "perf ab" => {
            if let Some(v) = obj
                .get("a")
                .and_then(|a| a.get("step_ms"))
                .and_then(|s| s.get("median"))
                .and_then(Value::as_f64)
            {
                insert_metric(&mut out, "a.step_ms.median", v);
            }
            if let Some(v) = obj
                .get("b")
                .and_then(|b| b.get("step_ms"))
                .and_then(|s| s.get("median"))
                .and_then(Value::as_f64)
            {
                insert_metric(&mut out, "b.step_ms.median", v);
            }
            if let Some(Value::Object(cmp)) = obj.get("comparison") {
                for k in [
                    "median_delta_ms",
                    "paired_median_delta_ms",
                    "paired_median_pct",
                    "cliff_delta",
                    "wilcoxon_p",
                ] {
                    if let Some(v) = cmp.get(k).and_then(Value::as_f64) {
                        insert_metric(&mut out, k, v);
                    }
                }
            }
            if let Some(v) = obj.get("hashes_equal") {
                out.exact.insert("hashes_equal".into(), v.clone());
            }
            if let Some(v) = obj.get("hash_a") {
                out.exact.insert("hash_a".into(), v.clone());
            }
            if let Some(v) = obj.get("hash_b") {
                out.exact.insert("hash_b".into(), v.clone());
            }
            if let Some(env_ticks) = obj.get("env").and_then(|e| e.get("ticks")) {
                out.meta.insert("ticks".into(), env_ticks.clone());
            }
            if let Some(env_hz) = obj.get("env").and_then(|e| e.get("tick_hz")) {
                out.meta.insert("tick_hz".into(), env_hz.clone());
            }
        }
        "perf sweep" => {
            if let Some(v) = obj.get("scaling_exponent").and_then(Value::as_f64) {
                insert_metric(&mut out, "scaling_exponent", v);
            }
            if let Some(Value::Array(pts)) = obj.get("points") {
                for (idx, pt) in pts.iter().enumerate() {
                    if let Some(v) = pt
                        .get("step_ms")
                        .and_then(|s| s.get("median"))
                        .and_then(Value::as_f64)
                    {
                        insert_metric(&mut out, format!("points.{idx}.step_ms.median"), v);
                    }
                    if let Some(v) = pt
                        .get("ticks_per_s")
                        .and_then(|s| s.get("median"))
                        .and_then(Value::as_f64)
                    {
                        insert_metric(&mut out, format!("points.{idx}.ticks_per_s.median"), v);
                    }
                    if let Some(v) = pt.get("snapshot_bytes").and_then(Value::as_f64) {
                        insert_metric(&mut out, format!("points.{idx}.snapshot_bytes"), v);
                    }
                }
            }
            if let Some(env_ticks) = obj.get("env").and_then(|e| e.get("ticks")) {
                out.meta.insert("ticks".into(), env_ticks.clone());
            }
            if let Some(env_hz) = obj.get("env").and_then(|e| e.get("tick_hz")) {
                out.meta.insert("tick_hz".into(), env_hz.clone());
            }
        }
        _ => {
            for stat_group in ["step_ms", "build_ms", "ticks_per_s"] {
                if let Some(Value::Object(m)) = obj.get(stat_group) {
                    extract_stats_object(stat_group, m, &mut out);
                }
            }
        }
    }

    out
}

fn extract_trace_jsonl(path: &Path, text: &str) -> Result<ExtractedArtifact, Error> {
    let mut out = empty_extracted("trace");
    let mut samples_by_key: BTreeMap<String, Vec<f64>> = BTreeMap::new();
    let mut seen_keys: BTreeSet<String> = BTreeSet::new();
    let mut row_count = 0usize;

    for (idx, line) in text.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let lineno = idx + 1;
        let val: Value = serde_json::from_str(trimmed).map_err(|e| {
            Error::new(
                "E-SNAPSHOT",
                format!(
                    "{}:{lineno}: malformed trace JSONL line: {e}",
                    path.display()
                ),
            )
        })?;
        let Some(obj) = val.as_object() else {
            return Err(Error::new(
                "E-SNAPSHOT",
                format!(
                    "{}:{lineno}: expected JSON object in trace JSONL",
                    path.display()
                ),
            ));
        };
        row_count += 1;
        let tick = obj.get("tick").and_then(Value::as_u64);
        let elapsed_s = obj.get("elapsed_s").and_then(Value::as_f64).map(canon_zero);

        if let Some(e) = obj.get("entities").and_then(Value::as_f64) {
            seen_keys.insert("entities".to_string());
            if e.is_finite() {
                let c = canon_zero(e);
                samples_by_key
                    .entry("entities".to_string())
                    .or_default()
                    .push(c);
                out.series.push(SeriesRow {
                    metric: "entities".to_string(),
                    tick,
                    elapsed_s,
                    value: c,
                    unit: String::new(),
                });
            }
        }
        if let Some(el) = elapsed_s {
            seen_keys.insert("elapsed_s".to_string());
            if el.is_finite() {
                samples_by_key
                    .entry("elapsed_s".to_string())
                    .or_default()
                    .push(el);
                out.series.push(SeriesRow {
                    metric: "elapsed_s".to_string(),
                    tick,
                    elapsed_s,
                    value: el,
                    unit: "s".to_string(),
                });
            }
        }
        if let Some(vals) = obj.get("values") {
            let mut leaves = BTreeMap::new();
            collect_numeric_leaves_into_map("values", vals, &mut leaves);
            for (k, v) in leaves {
                seen_keys.insert(k.clone());
                samples_by_key.entry(k.clone()).or_default().push(v);
                out.series.push(SeriesRow {
                    metric: k.clone(),
                    tick,
                    elapsed_s,
                    value: v,
                    unit: infer_unit(&k).to_string(),
                });
            }
        }
    }

    if row_count == 0 {
        return Err(Error::new(
            "E-SNAPSHOT",
            format!("{}: trace JSONL file contains 0 records", path.display()),
        ));
    }

    for key in seen_keys {
        let vals = samples_by_key.get(&key).map_or(&[][..], Vec::as_slice);
        if vals.is_empty() {
            out.zero_sample_metrics.insert(key.clone());
            insert_metric(&mut out, format!("{key}.samples"), 0.0);
            continue;
        }
        let st = compute_stats(vals)?;
        insert_metric(&mut out, format!("{key}.mean"), st.mean);
        insert_metric(&mut out, format!("{key}.min"), st.min);
        insert_metric(&mut out, format!("{key}.max"), st.max);
        insert_metric(&mut out, format!("{key}.p50"), st.p50);
        insert_metric(&mut out, format!("{key}.p95"), st.p95);
        insert_metric(&mut out, format!("{key}.p99"), st.p99);
        insert_metric(&mut out, format!("{key}.samples"), st.n as f64);
    }

    Ok(out)
}

fn extract_rec_bytes(bytes: &[u8]) -> Result<ExtractedArtifact, Error> {
    let rec = Recording::from_bytes_with_limits(bytes, DecodeLimits::default())?;
    let mut out = empty_extracted("rec");
    out.meta.insert("ticks".into(), json!(rec.ticks.len()));

    for (ch_idx, ch_name) in rec.channels.iter().enumerate() {
        let mut finite_vals = Vec::new();
        for (offset, row) in rec.ticks.iter().enumerate() {
            let tick = rec.from_tick.saturating_add(offset as u64);
            let samples = row.get(ch_idx).map_or(&[][..], Vec::as_slice);
            for &raw in samples {
                if raw.is_finite() {
                    let v = canon_zero(f64::from(raw));
                    finite_vals.push(v);
                    out.series.push(SeriesRow {
                        metric: ch_name.clone(),
                        tick: Some(tick),
                        elapsed_s: None,
                        value: v,
                        unit: String::new(),
                    });
                }
            }
        }

        if finite_vals.is_empty() {
            out.zero_sample_metrics.insert(ch_name.clone());
            insert_metric(&mut out, format!("{ch_name}.samples"), 0.0);
        } else {
            let st = compute_stats(&finite_vals)?;
            insert_metric(&mut out, format!("{ch_name}.mean"), st.mean);
            insert_metric(&mut out, format!("{ch_name}.min"), st.min);
            insert_metric(&mut out, format!("{ch_name}.max"), st.max);
            insert_metric(&mut out, format!("{ch_name}.p50"), st.p50);
            insert_metric(&mut out, format!("{ch_name}.p95"), st.p95);
            insert_metric(&mut out, format!("{ch_name}.p99"), st.p99);
            insert_metric(&mut out, format!("{ch_name}.samples"), st.n as f64);
            if let Some(&first) = finite_vals.first() {
                insert_metric(&mut out, format!("{ch_name}.first"), first);
            }
            if let Some(&last) = finite_vals.last() {
                insert_metric(&mut out, format!("{ch_name}.last"), last);
            }
        }
    }
    Ok(out)
}

fn extract_inspect_json(obj: &Map<String, Value>) -> ExtractedArtifact {
    let mut out = empty_extracted("inspect");
    for k in ["tick", "elapsed_s", "instance_count"] {
        if let Some(v) = obj.get(k).and_then(Value::as_f64) {
            insert_metric(&mut out, k, v);
        }
    }
    for k in ["ir_hash", "sim_hash"] {
        if let Some(v) = obj.get(k).and_then(Value::as_str) {
            out.meta.insert(k.into(), json!(v));
            out.exact.insert(k.into(), json!(v));
        }
    }
    out
}

fn extract_clip_json(obj: &Map<String, Value>) -> ExtractedArtifact {
    let mut out = empty_extracted("clip");
    for k in ["pixel_hash", "sim_hash", "ir_hash"] {
        if let Some(v) = obj.get(k).and_then(Value::as_str) {
            out.meta.insert(k.into(), json!(v));
            out.exact.insert(k.into(), json!(v));
        }
    }
    if let Some(Value::Array(frames)) = obj.get("frames") {
        insert_metric(&mut out, "frames_count", frames.len() as f64);
        for (idx, fr) in frames.iter().enumerate() {
            let tick = fr.get("tick").and_then(Value::as_u64);
            let elapsed_s = fr.get("elapsed_s").and_then(Value::as_f64).map(canon_zero);
            for fkey in [
                "tick",
                "elapsed_s",
                "mean_luma",
                "luma_std",
                "instance_count",
            ] {
                if let Some(v) = fr.get(fkey).and_then(Value::as_f64) {
                    insert_metric(&mut out, format!("frames.{idx}.{fkey}"), v);
                    if matches!(fkey, "mean_luma" | "luma_std" | "instance_count") {
                        out.series.push(SeriesRow {
                            metric: fkey.to_string(),
                            tick,
                            elapsed_s,
                            value: canon_zero(v),
                            unit: String::new(),
                        });
                    }
                }
            }
            if let Some(Value::Object(stats)) = fr.get("render_stats") {
                for skey in [
                    "main_draws",
                    "opaque_draws",
                    "translucent_draws",
                    "shadow_draws",
                ] {
                    if let Some(v) = stats.get(skey).and_then(Value::as_f64) {
                        insert_metric(&mut out, format!("frames.{idx}.render_stats.{skey}"), v);
                        out.series.push(SeriesRow {
                            metric: format!("render_stats.{skey}"),
                            tick,
                            elapsed_s,
                            value: canon_zero(v),
                            unit: String::new(),
                        });
                    }
                }
            }
        }
    }
    if let Some(Value::Object(sheet)) = obj.get("sheet") {
        for k in ["width", "height"] {
            if let Some(v) = sheet.get(k).and_then(Value::as_f64) {
                insert_metric(&mut out, format!("sheet.{k}"), v);
            }
        }
    }
    out
}

fn extract_img_diff_json(obj: &Map<String, Value>) -> ExtractedArtifact {
    let mut out = empty_extracted("img-diff");
    for k in [
        "max_channel_diff",
        "mean_abs_error",
        "rmse",
        "psnr_db",
        "diff_pixels",
        "diff_fraction",
    ] {
        if let Some(v) = obj.get(k).and_then(Value::as_f64) {
            insert_metric(&mut out, k, v);
        }
    }
    match obj.get("largest_diff_region") {
        Some(Value::Null) => insert_metric(&mut out, "largest_diff_region.pixels", 0.0),
        Some(Value::Object(region)) => {
            if let Some(pixels) = region.get("pixels").and_then(Value::as_f64) {
                insert_metric(&mut out, "largest_diff_region.pixels", pixels);
            }
        }
        _ => {}
    }
    if let Some(v) = obj.get("exact_match") {
        out.exact.insert("exact_match".into(), v.clone());
    }
    out
}

fn extract_artifact_from_bytes(
    path: &Path,
    bytes: &[u8],
    kind: ArtifactKind,
) -> Result<ExtractedArtifact, Error> {
    match kind {
        ArtifactKind::Rec => extract_rec_bytes(bytes),
        ArtifactKind::Trace => {
            let text = std::str::from_utf8(bytes).map_err(|e| {
                scenario_err(format!(
                    "{}: trace artifact is not valid UTF-8: {e}",
                    path.display()
                ))
            })?;
            extract_trace_jsonl(path, text)
        }
        ArtifactKind::Run
        | ArtifactKind::Perf
        | ArtifactKind::Inspect
        | ArtifactKind::Clip
        | ArtifactKind::ImgDiff => {
            let text = std::str::from_utf8(bytes).map_err(|e| {
                scenario_err(format!(
                    "{}: JSON artifact is not valid UTF-8: {e}",
                    path.display()
                ))
            })?;
            let val: Value = serde_json::from_str(text).map_err(|e| {
                scenario_err(format!("{}: malformed JSON artifact: {e}", path.display()))
            })?;
            let obj = val.as_object().ok_or_else(|| {
                scenario_err(format!(
                    "{}: expected top-level JSON object",
                    path.display()
                ))
            })?;
            Ok(match kind {
                ArtifactKind::Run => extract_run_json(obj),
                ArtifactKind::Perf => extract_perf_json(obj),
                ArtifactKind::Inspect => extract_inspect_json(obj),
                ArtifactKind::Clip => extract_clip_json(obj),
                ArtifactKind::ImgDiff => extract_img_diff_json(obj),
                _ => unreachable!(),
            })
        }
        ArtifactKind::Auto => {
            let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("");
            if ext.eq_ignore_ascii_case("rec") {
                return extract_rec_bytes(bytes);
            }
            let Ok(text) = std::str::from_utf8(bytes) else {
                return extract_rec_bytes(bytes);
            };
            let trimmed = text.trim();
            if trimmed.is_empty() {
                return Err(scenario_err(format!(
                    "{}: artifact file is empty",
                    path.display()
                )));
            }
            if let Ok(val) = serde_json::from_str::<Value>(trimmed)
                && let Some(obj) = val.as_object()
            {
                if obj
                    .get("command")
                    .and_then(Value::as_str)
                    .is_some_and(|c| c.starts_with("perf "))
                    || obj.get("step_ms").is_some_and(Value::is_object)
                {
                    return Ok(extract_perf_json(obj));
                }
                if obj.contains_key("max_channel_diff")
                    || (obj.contains_key("diff_pixels") && obj.contains_key("mean_abs_error"))
                {
                    return Ok(extract_img_diff_json(obj));
                }
                if obj.get("frames").is_some_and(Value::is_array)
                    && (obj.contains_key("sheet") || obj.contains_key("pixel_hash"))
                {
                    return Ok(extract_clip_json(obj));
                }
                if obj.contains_key("wall_ms")
                    || (obj.contains_key("ticks")
                        && (obj.contains_key("hash") || obj.contains_key("systems")))
                {
                    return Ok(extract_run_json(obj));
                }
                if obj.contains_key("instance_count")
                    || (obj.contains_key("ir_hash") && obj.contains_key("tick"))
                {
                    return Ok(extract_inspect_json(obj));
                }
                if obj.contains_key("tick")
                    && (obj.contains_key("entities")
                        || obj.contains_key("values")
                        || obj.contains_key("elapsed_s"))
                {
                    return extract_trace_jsonl(path, text);
                }
                return Err(scenario_err(format!(
                    "{}: could not auto-detect artifact kind; pass `--from run|perf|trace|rec|inspect|clip|img-diff`",
                    path.display()
                )));
            }
            if ext.eq_ignore_ascii_case("json") {
                return Err(scenario_err(format!(
                    "{}: malformed JSON artifact (if this is JSONL trace, pass `--from trace`)",
                    path.display()
                )));
            }
            extract_trace_jsonl(path, text)
        }
    }
}

fn extract_artifact(path: &Path, kind: ArtifactKind) -> Result<ExtractedArtifact, Error> {
    let bytes = read_bounded_regular_file(path, MAX_ARTIFACT_BYTES, "artifact")?;
    extract_artifact_from_bytes(path, &bytes, kind)
}

// ---------------------------------------------------------------------------
// CSV / TSV formatting with RFC-4180 quoting & formula neutralization
// ---------------------------------------------------------------------------

fn csv_escape_field(raw: &str, delim: char, neutralize_formula: bool) -> String {
    let mut s = raw.to_string();
    let starts_formula = |c: char| matches!(c, '=' | '+' | '-' | '@' | '\t' | '\r' | '\n' | '|');
    if neutralize_formula
        && (s.chars().next().is_some_and(starts_formula)
            || s.trim_start().chars().next().is_some_and(starts_formula))
    {
        s.insert(0, '\'');
    }
    let needs_quote = s.contains(delim) || s.contains('"') || s.contains('\n') || s.contains('\r');
    if needs_quote {
        let escaped = s.replace('"', "\"\"");
        format!("\"{escaped}\"")
    } else {
        s
    }
}

#[inline]
fn selector_matches(key: &str, sel: &str) -> bool {
    key == sel || key.starts_with(&format!("{sel}."))
}

fn format_delimited(art: &ExtractedArtifact, fields: &[String], delim: char) -> String {
    let mut out = String::new();
    out.push_str(&format!(
        "metric{delim}tick{delim}elapsed_s{delim}value{delim}unit\n"
    ));

    let want =
        |k: &str| -> bool { fields.is_empty() || fields.iter().any(|f| selector_matches(k, f)) };

    let mut matched_series_sel = vec![false; fields.len()];
    if !art.series.is_empty() {
        let mut rows: Vec<&SeriesRow> = art.series.iter().filter(|r| want(&r.metric)).collect();
        rows.sort_by(|a, b| a.metric.cmp(&b.metric).then_with(|| a.tick.cmp(&b.tick)));
        for r in rows {
            for (idx, sel) in fields.iter().enumerate() {
                if selector_matches(&r.metric, sel) {
                    matched_series_sel[idx] = true;
                }
            }
            let m = csv_escape_field(&r.metric, delim, true);
            let t = r.tick.map_or_else(String::new, |v| v.to_string());
            let el = r
                .elapsed_s
                .map_or_else(String::new, |v| format!("{}", canon_zero(v)));
            let val = format!("{}", canon_zero(r.value));
            let unit = csv_escape_field(&r.unit, delim, true);
            out.push_str(&format!(
                "{m}{delim}{t}{delim}{el}{delim}{val}{delim}{unit}\n"
            ));
        }
    }

    // Emit summary metrics when there is no series data OR for every explicit `--fields`
    // selector that matched no series rows (e.g. `--fields values.hp,entities.mean`).
    if art.series.is_empty() {
        for (k, &v) in &art.metrics {
            if !want(k) {
                continue;
            }
            let m = csv_escape_field(k, delim, true);
            let val = format!("{}", canon_zero(v));
            let unit = csv_escape_field(art.units.get(k).map_or("", String::as_str), delim, true);
            out.push_str(&format!("{m}{delim}{delim}{delim}{val}{delim}{unit}\n"));
        }
    } else if !fields.is_empty() {
        let summary_only_sels: Vec<&String> = fields
            .iter()
            .enumerate()
            .filter(|(idx, _)| !matched_series_sel[*idx])
            .map(|(_, sel)| sel)
            .collect();
        if !summary_only_sels.is_empty() {
            for (k, &v) in &art.metrics {
                if !summary_only_sels.iter().any(|sel| selector_matches(k, sel)) {
                    continue;
                }
                let m = csv_escape_field(k, delim, true);
                let val = format!("{}", canon_zero(v));
                let unit =
                    csv_escape_field(art.units.get(k).map_or("", String::as_str), delim, true);
                out.push_str(&format!("{m}{delim}{delim}{delim}{val}{delim}{unit}\n"));
            }
        }
    }
    out
}

// ---------------------------------------------------------------------------
// `scrim metrics extract`
// ---------------------------------------------------------------------------

fn cmd_metrics_extract(args: &[String]) -> CmdResult {
    let mut file_path: Option<PathBuf> = None;
    let mut from: Option<ArtifactKind> = None;
    let mut fields: Vec<String> = Vec::new();
    let mut format: Option<OutputFormat> = None;
    let mut out_path: Option<PathBuf> = None;
    let mut max_bounds: Vec<(String, f64)> = Vec::new();
    let mut min_bounds: Vec<(String, f64)> = Vec::new();

    let mut after_double_dash = false;
    let mut i = 0;
    while i < args.len() {
        let tok = args[i].as_str();
        if !after_double_dash && tok == "--" {
            after_double_dash = true;
            i += 1;
            continue;
        }
        if !after_double_dash {
            match tok {
                "--from" => {
                    let v = ArtifactKind::parse(next_val(args, &mut i, "--from")?, "--from")?;
                    set_once(&mut from, v, "--from", "metrics extract")?;
                    i += 1;
                    continue;
                }
                "--fields" => {
                    let raw = next_val(args, &mut i, "--fields")?;
                    for seg in raw.split(',') {
                        let s = seg.trim();
                        if s.is_empty() {
                            return Err(usage("`--fields` entries must not be empty"));
                        }
                        fields.push(s.to_string());
                    }
                    i += 1;
                    continue;
                }
                "--format" => {
                    let v = OutputFormat::parse(next_val(args, &mut i, "--format")?)?;
                    set_once(&mut format, v, "--format", "metrics extract")?;
                    i += 1;
                    continue;
                }
                "--out" => {
                    let v = next_val(args, &mut i, "--out")?;
                    set_once(&mut out_path, PathBuf::from(v), "--out", "metrics extract")?;
                    i += 1;
                    continue;
                }
                "--max" => {
                    max_bounds.push(parse_bound_kv(next_val(args, &mut i, "--max")?, "--max")?);
                    i += 1;
                    continue;
                }
                "--min" => {
                    min_bounds.push(parse_bound_kv(next_val(args, &mut i, "--min")?, "--min")?);
                    i += 1;
                    continue;
                }
                flag if flag.starts_with('-') => {
                    return Err(usage(format!(
                        "unknown flag `{flag}` for `metrics extract` (expected `--from`, `--fields`, `--format`, `--out`, `--max`, `--min`)"
                    )));
                }
                _ => {}
            }
        }
        if file_path.is_some() {
            return Err(usage(format!(
                "`metrics extract` accepts one artifact path, got extra `{tok}`"
            )));
        }
        file_path = Some(PathBuf::from(tok));
        i += 1;
    }

    let path = file_path.ok_or_else(|| {
        usage("`metrics extract` requires an artifact path: `scrim metrics extract <artifact>`")
    })?;
    let from = from.unwrap_or(ArtifactKind::Auto);
    let format = format.unwrap_or(OutputFormat::Json);
    if let Some(p) = &out_path {
        validate_output_file_arg(p, "--out")?;
    }

    // Reject duplicate selectors in `--fields`.
    let mut seen_fields = BTreeSet::new();
    for f in &fields {
        if !seen_fields.insert(f.clone()) {
            return Err(usage(format!("duplicate selector `{f}` in `--fields`")));
        }
    }

    let art = extract_artifact(&path, from)?;

    // Validate every `--fields` selector matches at least one extracted metric or series (`E-PATH`).
    for sel in &fields {
        let matches_metric = art.metrics.keys().any(|k| selector_matches(k, sel));
        let matches_series = art.series.iter().any(|r| selector_matches(&r.metric, sel));
        if !matches_metric && !matches_series {
            let avail: Vec<&str> = art.metrics.keys().take(12).map(String::as_str).collect();
            return Err(Error::path(format!(
                "unknown metric field `{sel}` in `{}`; available (first 12): {avail:?}",
                path.display()
            )));
        }
    }

    // Check --max / --min bounds against extracted scalar metrics (Golden Rule #3).
    let mut breaches: Vec<String> = Vec::new();
    for (key, cap) in &max_bounds {
        if has_zero_sample(&art, key) {
            breaches.push(format!("metric `{key}` has 0 finite samples (max {cap})"));
            continue;
        }
        match art.metrics.get(key) {
            Some(&v) if v.is_finite() => {
                if v > *cap {
                    breaches.push(format!("metric `{key}` = {v} exceeds --max {cap}"));
                }
            }
            _ => {
                breaches.push(format!("missing metric `{key}` for --max {cap}"));
            }
        }
    }
    for (key, floor) in &min_bounds {
        if has_zero_sample(&art, key) {
            breaches.push(format!("metric `{key}` has 0 finite samples (min {floor})"));
            continue;
        }
        match art.metrics.get(key) {
            Some(&v) if v.is_finite() => {
                if v < *floor {
                    breaches.push(format!("metric `{key}` = {v} is below --min {floor}"));
                }
            }
            _ => {
                breaches.push(format!("missing metric `{key}` for --min {floor}"));
            }
        }
    }

    // Unified exact + prefix matching between JSON and CSV/TSV.
    let filtered_metrics: BTreeMap<String, f64> = if fields.is_empty() {
        art.metrics.clone()
    } else {
        art.metrics
            .iter()
            .filter(|(k, _)| fields.iter().any(|sel| selector_matches(k, sel)))
            .map(|(k, &v)| (k.clone(), v))
            .collect()
    };

    let ok = breaches.is_empty();
    let mut out = Map::new();
    out.insert("ok".into(), json!(ok));
    if !ok {
        out.insert("code".into(), json!("E-INVARIANT"));
    }
    out.insert("command".into(), json!("metrics extract"));
    out.insert("source".into(), json!(path.display().to_string()));
    out.insert("kind".into(), json!(art.kind));
    out.insert("format".into(), json!(format.as_str()));
    if !art.meta.is_empty() {
        out.insert("meta".into(), json!(art.meta));
    }
    if !art.exact.is_empty() {
        out.insert("exact".into(), json!(art.exact));
    }
    out.insert("metrics".into(), json!(filtered_metrics));
    if !breaches.is_empty() {
        out.insert("breaches".into(), json!(breaches));
    }

    match format {
        OutputFormat::Json => {
            if let Some(p) = &out_path {
                let mut text = serde_json::to_string_pretty(&Value::Object(out.clone()))
                    .map_err(|e| io_err(format!("{}: format JSON: {e}", p.display())))?;
                text.push('\n');
                replace_file(p, text.as_bytes())?;
                out.insert(
                    "out".into(),
                    json!({ "path": p.display().to_string(), "bytes": text.len() }),
                );
            }
        }
        OutputFormat::Csv | OutputFormat::Tsv => {
            let delim = if format == OutputFormat::Csv {
                ','
            } else {
                '\t'
            };
            let text = format_delimited(&art, &fields, delim);
            if let Some(p) = &out_path {
                replace_file(p, text.as_bytes())?;
                out.insert(
                    "out".into(),
                    json!({ "path": p.display().to_string(), "bytes": text.len() }),
                );
            } else {
                out.insert("text".into(), json!(text));
            }
        }
    }

    Ok(Value::Object(out))
}

// ---------------------------------------------------------------------------
// `scrim metrics record`
// ---------------------------------------------------------------------------

fn parse_store_records_from_text(
    store_path: &Path,
    text: &str,
) -> Result<Vec<(String, StoreRecord)>, Error> {
    let mut records = Vec::new();
    for (idx, line) in text.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let lineno = idx + 1;
        let rec: StoreRecord = serde_json::from_str(trimmed).map_err(|e| {
            Error::new(
                "E-SNAPSHOT",
                format!(
                    "{}:{lineno}: corrupt metrics store record: {e}",
                    store_path.display()
                ),
            )
        })?;
        records.push((trimmed.to_string(), rec));
    }
    Ok(records)
}

fn read_store_records(store_path: &Path) -> Result<Vec<(String, StoreRecord)>, Error> {
    let bytes = read_bounded_regular_file(store_path, MAX_METRICS_STORE_BYTES, "metrics store")?;
    let text = String::from_utf8(bytes).map_err(|e| {
        Error::new(
            "E-SNAPSHOT",
            format!(
                "{}: metrics store is not valid UTF-8: {e}",
                store_path.display()
            ),
        )
    })?;
    parse_store_records_from_text(store_path, &text)
}

fn cmd_metrics_record(args: &[String]) -> CmdResult {
    let mut store_path: Option<PathBuf> = None;
    let mut artifact_path: Option<PathBuf> = None;
    let mut from: Option<ArtifactKind> = None;
    let mut label: Option<String> = None;
    let mut tags: BTreeMap<String, String> = BTreeMap::new();

    let mut after_double_dash = false;
    let mut i = 0;
    while i < args.len() {
        let tok = args[i].as_str();
        if !after_double_dash && tok == "--" {
            after_double_dash = true;
            i += 1;
            continue;
        }
        if !after_double_dash {
            match tok {
                "--from" => {
                    let v = ArtifactKind::parse(next_val(args, &mut i, "--from")?, "--from")?;
                    set_once(&mut from, v, "--from", "metrics record")?;
                    i += 1;
                    continue;
                }
                "--label" => {
                    let v = next_val(args, &mut i, "--label")?;
                    if v.trim().is_empty() {
                        return Err(usage("`--label` must not be empty"));
                    }
                    set_once(&mut label, v.to_string(), "--label", "metrics record")?;
                    i += 1;
                    continue;
                }
                "--tag" => {
                    let (k, v) = parse_tag_kv(next_val(args, &mut i, "--tag")?)?;
                    if tags.insert(k.clone(), v).is_some() {
                        return Err(usage(format!("duplicate `--tag` key `{k}`")));
                    }
                    i += 1;
                    continue;
                }
                flag if flag.starts_with('-') => {
                    return Err(usage(format!(
                        "unknown flag `{flag}` for `metrics record` (expected `--from`, `--label`, `--tag`)"
                    )));
                }
                _ => {}
            }
        }
        if store_path.is_none() {
            store_path = Some(PathBuf::from(tok));
        } else if artifact_path.is_none() {
            artifact_path = Some(PathBuf::from(tok));
        } else {
            return Err(usage(format!(
                "`metrics record` expects `<store.jsonl> <artifact>`, got extra `{tok}`"
            )));
        }
        i += 1;
    }

    let store =
        store_path.ok_or_else(|| usage("`metrics record` requires `<store.jsonl> <artifact>`"))?;
    let artifact = artifact_path
        .ok_or_else(|| usage("`metrics record` requires `<store.jsonl> <artifact>`"))?;
    validate_output_file_arg(&store, "<store.jsonl>")?;

    let art = extract_artifact(&artifact, from.unwrap_or(ArtifactKind::Auto))?;

    let mut existing_lines: Vec<String> = Vec::new();
    match fs::symlink_metadata(&store) {
        Ok(meta) => {
            if meta.file_type().is_symlink() {
                return Err(io_err(format!(
                    "{}: metrics store must not be a symlink",
                    store.display()
                )));
            }
            let parsed = read_store_records(&store)?;
            for (raw, _) in parsed {
                existing_lines.push(raw);
            }
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(e) => {
            return Err(io_err(format!("{}: {e}", store.display())));
        }
    }

    if existing_lines.len() >= MAX_METRICS_LINES {
        return Err(io_err(format!(
            "{}: metrics store already has {} records (limit {MAX_METRICS_LINES})",
            store.display(),
            existing_lines.len()
        )));
    }

    let rec_label = label.unwrap_or_else(|| {
        artifact
            .file_stem()
            .and_then(|s| s.to_str())
            .filter(|s| !s.is_empty())
            .unwrap_or("record")
            .to_string()
    });

    let record = StoreRecord {
        label: rec_label.clone(),
        tags: tags.clone(),
        source: artifact.display().to_string(),
        kind: art.kind.clone(),
        env: art.env.clone(),
        meta: art.meta.clone(),
        metrics: art.metrics.clone(),
        exact: art.exact.clone(),
        zero_sample_metrics: art.zero_sample_metrics.clone(),
    };
    let line = serde_json::to_string(&record)
        .map_err(|e| io_err(format!("{}: encode metrics record: {e}", store.display())))?;

    let mut buf = String::new();
    for old in &existing_lines {
        buf.push_str(old);
        buf.push('\n');
    }
    buf.push_str(&line);
    buf.push('\n');
    if (buf.len() as u64) > MAX_METRICS_STORE_BYTES {
        return Err(io_err(format!(
            "{}: metrics store would exceed maximum size ({MAX_METRICS_STORE_BYTES} bytes)",
            store.display()
        )));
    }

    replace_file(&store, buf.as_bytes())?;

    Ok(json!({
        "ok": true,
        "command": "metrics record",
        "store": store.display().to_string(),
        "source": artifact.display().to_string(),
        "kind": art.kind,
        "label": rec_label,
        "tags": tags,
        "records": existing_lines.len() + 1,
        "metrics_count": art.metrics.len(),
        "bytes": buf.len(),
    }))
}

// ---------------------------------------------------------------------------
// `scrim metrics compare`
// ---------------------------------------------------------------------------

fn default_direction(key: &str) -> Option<MetricDir> {
    if matches!(
        key,
        "sim_hash"
            | "ir_hash"
            | "pixel_hash"
            | "exact_match"
            | "hashes_equal"
            | "hash_a"
            | "hash_b"
    ) {
        return Some(MetricDir::Exact);
    }
    // Sample counts and dropped counts are metadata, not performance scores.
    if key.ends_with(".n") || key.ends_with(".dropped_non_finite") {
        return None;
    }
    // Throughput dispersion/jitter metrics are lower-is-better, NOT higher-is-better!
    if (key.starts_with("ticks_per_s.") || key.contains(".ticks_per_s."))
        && (key.ends_with(".stddev")
            || key.ends_with(".mad")
            || key.ends_with(".iqr")
            || key.ends_with(".cv"))
    {
        return Some(MetricDir::LowerIsBetter);
    }
    if key.starts_with("ticks_per_s") || key.contains(".ticks_per_s.") || key == "psnr_db" {
        return Some(MetricDir::HigherIsBetter);
    }
    if key.ends_with("_ms")
        || key.ends_with(".median_mean_ms")
        || key.ends_with(".median_p95_ms")
        || key.ends_with(".max_p95_ms")
        || key.starts_with("step_ms.")
        || key.starts_with("build_ms.")
        || key.starts_with("ms_per_tick")
        || key.contains(".step_ms.")
        || key.ends_with(".bytes")
        || key == "snapshot_bytes"
        || key.ends_with(".snapshot_bytes")
        || key.starts_with("write_costs.")
        || key.ends_with(".render_stats.main_draws")
        || key.ends_with(".render_stats.opaque_draws")
        || key.ends_with(".render_stats.translucent_draws")
        || key.ends_with(".render_stats.shadow_draws")
        || matches!(
            key,
            "mean_abs_error"
                | "rmse"
                | "max_channel_diff"
                | "diff_pixels"
                | "diff_fraction"
                | "largest_diff_region.pixels"
        )
    {
        return Some(MetricDir::LowerIsBetter);
    }
    None
}

fn is_deterministic_metric(key: &str, dir: MetricDir) -> bool {
    if dir == MetricDir::Exact {
        return true;
    }
    if key.ends_with("_ms")
        || key.starts_with("step_ms.")
        || key.starts_with("build_ms.")
        || key.starts_with("ticks_per_s")
        || key.starts_with("ms_per_tick")
        || key.starts_with("systems.")
        || key.contains(".step_ms.")
        || key.contains(".build_ms.")
        || key.contains(".ticks_per_s.")
        || key.ends_with(".range_check_ms_per_tick")
        || key.starts_with("paired_median_")
        || matches!(
            key,
            "wall_ms" | "scaling_exponent" | "cliff_delta" | "wilcoxon_p" | "median_delta_ms"
        )
    {
        return false;
    }
    true
}

fn store_record_to_extracted(rec: StoreRecord) -> ExtractedArtifact {
    let mut units = BTreeMap::new();
    for k in rec.metrics.keys() {
        let u = infer_unit(k);
        if !u.is_empty() {
            units.insert(k.clone(), u.to_string());
        }
    }
    ExtractedArtifact {
        kind: rec.kind,
        env: rec.env,
        meta: rec.meta,
        metrics: rec.metrics,
        units,
        exact: rec.exact,
        series: Vec::new(),
        zero_sample_metrics: rec.zero_sample_metrics,
    }
}

fn looks_like_store_text(path: &Path, text: &str, baseline_label: Option<&str>) -> bool {
    let ext_jsonl = path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("jsonl"));
    let first = text.lines().find(|l| !l.trim().is_empty()).unwrap_or("");
    if first.is_empty() {
        return ext_jsonl || baseline_label.is_some();
    }
    if let Ok(Value::Object(obj)) = serde_json::from_str::<Value>(first) {
        return obj.contains_key("label")
            && obj.get("metrics").is_some_and(Value::is_object)
            && obj.contains_key("kind");
    }
    // Malformed first line on a `.jsonl` when `--baseline-label` is set should be parsed as store.
    ext_jsonl && baseline_label.is_some()
}

fn load_baseline_for_compare(
    path: &Path,
    from: ArtifactKind,
    baseline_label: Option<&str>,
) -> Result<(ExtractedArtifact, Option<String>), Error> {
    let bytes = read_bounded_regular_file(path, MAX_METRICS_STORE_BYTES, "baseline")?;
    if from == ArtifactKind::Auto
        && let Ok(text) = std::str::from_utf8(&bytes)
        && looks_like_store_text(path, text, baseline_label)
    {
        let records = parse_store_records_from_text(path, text)?;
        if records.is_empty() {
            return Err(Error::new(
                "E-SNAPSHOT",
                format!("{}: metrics store contains 0 records", path.display()),
            ));
        }
        if let Some(want_label) = baseline_label {
            let found = records
                .into_iter()
                .rev()
                .find(|(_, r)| r.label == want_label)
                .map(|(_, r)| r);
            let Some(rec) = found else {
                return Err(usage(format!(
                    "{}: no record with `--baseline-label {want_label}` found in metrics store",
                    path.display()
                )));
            };
            let lbl = rec.label.clone();
            return Ok((store_record_to_extracted(rec), Some(lbl)));
        }
        if records.len() > 1 {
            let mut labels: Vec<String> = records
                .iter()
                .map(|(_, r)| r.label.clone())
                .collect::<BTreeSet<_>>()
                .into_iter()
                .collect();
            labels.truncate(8);
            return Err(usage(format!(
                "{}: metrics store has {} records; pass `--baseline-label <name>` (available labels: {labels:?})",
                path.display(),
                records.len()
            )));
        }
        let rec = records.into_iter().next().unwrap().1;
        let lbl = rec.label.clone();
        return Ok((store_record_to_extracted(rec), Some(lbl)));
    }

    if baseline_label.is_some() {
        return Err(usage(
            "`--baseline-label` is only valid when `<baseline>` is a metrics JSONL store",
        ));
    }
    Ok((extract_artifact_from_bytes(path, &bytes, from)?, None))
}

fn primary_hash(art: &ExtractedArtifact) -> Option<(&'static str, &str)> {
    for key in ["sim_hash", "ir_hash", "pixel_hash"] {
        if let Some(s) = art
            .exact
            .get(key)
            .or_else(|| art.meta.get(key))
            .and_then(Value::as_str)
        {
            return Some((key, s));
        }
    }
    None
}

fn cmd_metrics_compare(args: &[String]) -> CmdResult {
    let mut baseline_path: Option<PathBuf> = None;
    let mut candidate_path: Option<PathBuf> = None;
    let mut baseline_label: Option<String> = None;
    let mut from_baseline: Option<ArtifactKind> = None;
    let mut from_candidate: Option<ArtifactKind> = None;
    let mut rules: BTreeMap<String, CompareRule> = BTreeMap::new();
    let mut global_abs: Option<f64> = None;
    let mut global_rel: Option<f64> = None;
    let mut max_bounds: Vec<(String, f64)> = Vec::new();
    let mut min_bounds: Vec<(String, f64)> = Vec::new();
    let mut lane: Option<TimingLane> = None;
    let mut allow_mismatch = false;
    let mut require_same_hash = false;
    let mut out_path: Option<PathBuf> = None;

    let mut after_double_dash = false;
    let mut i = 0;
    while i < args.len() {
        let tok = args[i].as_str();
        if !after_double_dash && tok == "--" {
            after_double_dash = true;
            i += 1;
            continue;
        }
        if !after_double_dash {
            match tok {
                "--baseline-label" => {
                    let v = next_val(args, &mut i, "--baseline-label")?;
                    if v.trim().is_empty() {
                        return Err(usage("`--baseline-label` must not be empty"));
                    }
                    set_once(
                        &mut baseline_label,
                        v.to_string(),
                        "--baseline-label",
                        "metrics compare",
                    )?;
                    i += 1;
                    continue;
                }
                "--from-baseline" => {
                    let v = ArtifactKind::parse(
                        next_val(args, &mut i, "--from-baseline")?,
                        "--from-baseline",
                    )?;
                    set_once(&mut from_baseline, v, "--from-baseline", "metrics compare")?;
                    i += 1;
                    continue;
                }
                "--from-candidate" => {
                    let v = ArtifactKind::parse(
                        next_val(args, &mut i, "--from-candidate")?,
                        "--from-candidate",
                    )?;
                    set_once(
                        &mut from_candidate,
                        v,
                        "--from-candidate",
                        "metrics compare",
                    )?;
                    i += 1;
                    continue;
                }
                "--rule" => {
                    let rule = parse_rule_spec(next_val(args, &mut i, "--rule")?)?;
                    if rules.insert(rule.key.clone(), rule.clone()).is_some() {
                        return Err(usage(format!(
                            "duplicate `--rule` for metric `{}`",
                            rule.key
                        )));
                    }
                    i += 1;
                    continue;
                }
                "--max-abs" => {
                    let v = parse_non_neg_f64(next_val(args, &mut i, "--max-abs")?, "--max-abs")?;
                    set_once(&mut global_abs, v, "--max-abs", "metrics compare")?;
                    i += 1;
                    continue;
                }
                "--max-rel-pct" => {
                    let v = parse_non_neg_f64(
                        next_val(args, &mut i, "--max-rel-pct")?,
                        "--max-rel-pct",
                    )?;
                    set_once(&mut global_rel, v, "--max-rel-pct", "metrics compare")?;
                    i += 1;
                    continue;
                }
                "--max" => {
                    max_bounds.push(parse_bound_kv(next_val(args, &mut i, "--max")?, "--max")?);
                    i += 1;
                    continue;
                }
                "--min" => {
                    min_bounds.push(parse_bound_kv(next_val(args, &mut i, "--min")?, "--min")?);
                    i += 1;
                    continue;
                }
                "--lane" => {
                    let v = parse_lane(next_val(args, &mut i, "--lane")?)?;
                    set_once(&mut lane, v, "--lane", "metrics compare")?;
                    i += 1;
                    continue;
                }
                "--allow-mismatch" => {
                    allow_mismatch = true;
                    i += 1;
                    continue;
                }
                "--require-same-hash" => {
                    require_same_hash = true;
                    i += 1;
                    continue;
                }
                "--out" => {
                    let v = next_val(args, &mut i, "--out")?;
                    set_once(&mut out_path, PathBuf::from(v), "--out", "metrics compare")?;
                    i += 1;
                    continue;
                }
                flag if flag.starts_with('-') => {
                    return Err(usage(format!(
                        "unknown flag `{flag}` for `metrics compare` (expected `--baseline-label`, `--from-baseline`, `--from-candidate`, `--rule`, `--max-abs`, `--max-rel-pct`, `--max`, `--min`, `--lane`, `--allow-mismatch`, `--require-same-hash`, `--out`)"
                    )));
                }
                _ => {}
            }
        }
        if baseline_path.is_none() {
            baseline_path = Some(PathBuf::from(tok));
        } else if candidate_path.is_none() {
            candidate_path = Some(PathBuf::from(tok));
        } else {
            return Err(usage(format!(
                "`metrics compare` expects `<baseline> <candidate>`, got extra `{tok}`"
            )));
        }
        i += 1;
    }

    let base_path = baseline_path
        .ok_or_else(|| usage("`metrics compare` requires `<baseline> <candidate>`"))?;
    let cand_path = candidate_path
        .ok_or_else(|| usage("`metrics compare` requires `<baseline> <candidate>`"))?;
    if let Some(p) = &out_path {
        validate_output_file_arg(p, "--out")?;
    }

    let lane = lane.unwrap_or(TimingLane::Advisory);
    let (base, resolved_label) = load_baseline_for_compare(
        &base_path,
        from_baseline.unwrap_or(ArtifactKind::Auto),
        baseline_label.as_deref(),
    )?;
    let cand = extract_artifact(&cand_path, from_candidate.unwrap_or(ArtifactKind::Auto))?;

    // Check profile / ticks / tick_hz compatibility (including one-sided presence).
    let mut mismatches: Vec<String> = Vec::new();
    let base_profile = base.env.get("profile").and_then(Value::as_str);
    let cand_profile = cand.env.get("profile").and_then(Value::as_str);
    match (base_profile, cand_profile) {
        (Some(bp), Some(cp)) if bp != cp => {
            mismatches.push(format!(
                "env.profile mismatch: baseline `{bp}` vs candidate `{cp}`"
            ));
        }
        (Some(bp), None) => {
            mismatches.push(format!(
                "env.profile mismatch: baseline `{bp}` vs candidate <missing>"
            ));
        }
        (None, Some(cp)) => {
            mismatches.push(format!(
                "env.profile mismatch: baseline <missing> vs candidate `{cp}`"
            ));
        }
        _ => {}
    }
    for meta_key in ["ticks", "tick_hz"] {
        let bv = base.meta.get(meta_key).or_else(|| base.env.get(meta_key));
        let cv = cand.meta.get(meta_key).or_else(|| cand.env.get(meta_key));
        match (bv, cv) {
            (Some(b), Some(c)) if b != c => {
                mismatches.push(format!(
                    "meta.{meta_key} mismatch: baseline {b} vs candidate {c}"
                ));
            }
            (Some(b), None) => {
                mismatches.push(format!(
                    "meta.{meta_key} mismatch: baseline {b} vs candidate <missing>"
                ));
            }
            (None, Some(c)) => {
                mismatches.push(format!(
                    "meta.{meta_key} mismatch: baseline <missing> vs candidate {c}"
                ));
            }
            _ => {}
        }
    }
    if !mismatches.is_empty() && !allow_mismatch {
        return Err(scenario_err(format!(
            "baseline/candidate environment mismatch ({}); pass `--allow-mismatch` to compare anyway",
            mismatches.join("; ")
        )));
    }

    // Build ordered key list: explicit rules + shared exact keys + shared directional numeric keys.
    let mut keys: BTreeSet<String> = BTreeSet::new();
    for k in rules.keys() {
        keys.insert(k.clone());
    }
    for k in base.exact.keys() {
        if cand.exact.contains_key(k) {
            keys.insert(k.clone());
        }
    }
    for k in base.metrics.keys() {
        if cand.metrics.contains_key(k) && default_direction(k).is_some() {
            keys.insert(k.clone());
        }
    }

    let mut comparisons: Vec<Value> = Vec::new();
    let mut breaches: Vec<String> = Vec::new();
    let mut advisory_breaches: Vec<String> = Vec::new();
    let mut hash_mismatch = false;
    let mut any_enforced_check = require_same_hash;

    if require_same_hash {
        match (primary_hash(&base), primary_hash(&cand)) {
            (Some((bk, bv)), Some((ck, cv))) => {
                if bk != ck || bv != cv {
                    hash_mismatch = true;
                    breaches.push(format!("hash mismatch (`{bk}`={bv} vs `{ck}`={cv})"));
                }
            }
            _ => {
                hash_mismatch = true;
                breaches.push(
                    "`--require-same-hash` requested, but baseline or candidate has no sim_hash/ir_hash/pixel_hash"
                        .to_string(),
                );
            }
        }
    }

    for key in keys {
        let explicit_rule = rules.get(&key);
        let dir = explicit_rule
            .map(|r| r.dir)
            .or_else(|| default_direction(&key))
            .unwrap_or(MetricDir::LowerIsBetter);
        let det = is_deterministic_metric(&key, dir);

        // Only inherit global tolerances if the explicit rule sets neither abs nor rel.
        let (abs_tol, rel_tol) = match explicit_rule {
            Some(r) if r.abs_tol.is_some() || r.rel_tol_pct.is_some() => (r.abs_tol, r.rel_tol_pct),
            _ => (global_abs, global_rel),
        };

        if det || lane == TimingLane::Strict {
            any_enforced_check = true;
        }

        if dir == MetricDir::Exact {
            let bv = base
                .exact
                .get(&key)
                .cloned()
                .or_else(|| base.metrics.get(&key).map(|&v| json!(v)));
            let cv = cand
                .exact
                .get(&key)
                .cloned()
                .or_else(|| cand.metrics.get(&key).map(|&v| json!(v)));
            match (bv, cv) {
                (Some(b), Some(c)) => {
                    let b_canon = canonicalize_json_zeros(b);
                    let c_canon = canonicalize_json_zeros(c);
                    let status = if b_canon == c_canon {
                        "ok"
                    } else {
                        "regressed"
                    };
                    if status == "regressed" {
                        breaches.push(format!(
                            "exact metric `{key}` changed: baseline {b_canon} vs candidate {c_canon}"
                        ));
                        if matches!(key.as_str(), "sim_hash" | "ir_hash" | "pixel_hash")
                            && require_same_hash
                        {
                            hash_mismatch = true;
                        }
                    }
                    comparisons.push(json!({
                        "metric": key,
                        "dir": dir,
                        "baseline": b_canon,
                        "candidate": c_canon,
                        "delta": Value::Null,
                        "pct_delta": Value::Null,
                        "abs_tol": Value::Null,
                        "rel_tol_pct": Value::Null,
                        "deterministic": true,
                        "status": status,
                    }));
                }
                (b_opt, c_opt) => {
                    breaches.push(format!(
                        "missing exact metric `{key}` (baseline present={}, candidate present={})",
                        b_opt.is_some(),
                        c_opt.is_some()
                    ));
                    comparisons.push(json!({
                        "metric": key,
                        "dir": dir,
                        "baseline": b_opt.unwrap_or(Value::Null),
                        "candidate": c_opt.unwrap_or(Value::Null),
                        "delta": Value::Null,
                        "pct_delta": Value::Null,
                        "abs_tol": Value::Null,
                        "rel_tol_pct": Value::Null,
                        "deterministic": true,
                        "status": "missing",
                    }));
                }
            }
            continue;
        }

        if explicit_rule.is_some() && (has_zero_sample(&base, &key) || has_zero_sample(&cand, &key))
        {
            any_enforced_check = true;
            breaches.push(format!(
                "metric `{key}` has 0 finite samples (baseline_zero={}, candidate_zero={})",
                has_zero_sample(&base, &key),
                has_zero_sample(&cand, &key)
            ));
            comparisons.push(json!({
                "metric": key,
                "dir": dir,
                "baseline": base.metrics.get(&key).copied(),
                "candidate": cand.metrics.get(&key).copied(),
                "delta": Value::Null,
                "pct_delta": Value::Null,
                "abs_tol": abs_tol,
                "rel_tol_pct": rel_tol,
                "deterministic": det,
                "status": "zero_samples",
            }));
            continue;
        }

        let b_opt = base.metrics.get(&key).copied();
        let c_opt = cand.metrics.get(&key).copied();
        match (b_opt, c_opt) {
            (Some(bv), Some(cv)) if bv.is_finite() && cv.is_finite() => {
                let raw_delta = cv - bv;
                let delta = if raw_delta.is_finite() {
                    canon_zero(raw_delta)
                } else {
                    return Err(Error::new(
                        "E-MATH",
                        format!("metric `{key}` delta overflowed f64 ({cv} - {bv})"),
                    ));
                };
                let pct_delta = if bv != 0.0 {
                    let p = 100.0 * delta / bv.abs();
                    p.is_finite().then_some(canon_zero(p))
                } else {
                    None
                };

                let bad_delta = match dir {
                    MetricDir::LowerIsBetter => delta,
                    MetricDir::HigherIsBetter => -delta,
                    MetricDir::Exact => unreachable!(),
                };
                let bad_pct = if bv != 0.0 {
                    let p = 100.0 * bad_delta / bv.abs();
                    p.is_finite().then_some(canon_zero(p))
                } else {
                    None
                };

                let status = if bad_delta < 0.0 {
                    "improved"
                } else if bad_delta == 0.0 {
                    "ok"
                } else {
                    let within = match (abs_tol, rel_tol) {
                        (Some(a), Some(r)) => bad_delta <= a || bad_pct.is_some_and(|p| p <= r),
                        (Some(a), None) => bad_delta <= a,
                        (None, Some(r)) => bad_pct.is_some_and(|p| p <= r),
                        (None, None) => false,
                    };
                    if within { "ok" } else { "regressed" }
                };

                if status == "regressed" {
                    let msg = format!(
                        "metric `{key}` regressed ({:?}): baseline {bv} -> candidate {cv} (delta {delta:+.6}, pct {})",
                        dir,
                        pct_delta.map_or_else(|| "n/a".to_string(), |p| format!("{p:+.2}%"))
                    );
                    if det || lane == TimingLane::Strict {
                        breaches.push(msg);
                    } else {
                        advisory_breaches.push(msg);
                    }
                }

                comparisons.push(json!({
                    "metric": key,
                    "dir": dir,
                    "baseline": bv,
                    "candidate": cv,
                    "delta": delta,
                    "pct_delta": pct_delta,
                    "abs_tol": abs_tol,
                    "rel_tol_pct": rel_tol,
                    "deterministic": det,
                    "status": status,
                }));
            }
            _ => {
                // Missing explicitly ruled metric always breaches (Golden Rule #3).
                any_enforced_check = true;
                breaches.push(format!(
                    "missing metric `{key}` (baseline present={}, candidate present={})",
                    b_opt.is_some(),
                    c_opt.is_some()
                ));
                comparisons.push(json!({
                    "metric": key,
                    "dir": dir,
                    "baseline": b_opt,
                    "candidate": c_opt,
                    "delta": Value::Null,
                    "pct_delta": Value::Null,
                    "abs_tol": abs_tol,
                    "rel_tol_pct": rel_tol,
                    "deterministic": det,
                    "status": "missing",
                }));
            }
        }
    }

    // Evaluate explicit candidate --max / --min bounds (failing on missing or 0-sample!).
    for (key, cap) in &max_bounds {
        let det = is_deterministic_metric(
            key,
            default_direction(key).unwrap_or(MetricDir::LowerIsBetter),
        );
        if det || lane == TimingLane::Strict {
            any_enforced_check = true;
        }
        if has_zero_sample(&cand, key) {
            any_enforced_check = true;
            breaches.push(format!(
                "candidate metric `{key}` has 0 finite samples (--max {cap})"
            ));
            continue;
        }
        match cand.metrics.get(key) {
            Some(&v) if v.is_finite() => {
                if v > *cap {
                    let msg = format!("candidate metric `{key}` = {v} exceeds --max {cap}");
                    if det || lane == TimingLane::Strict {
                        breaches.push(msg);
                    } else {
                        advisory_breaches.push(msg);
                    }
                }
            }
            _ => {
                any_enforced_check = true;
                breaches.push(format!("missing candidate metric `{key}` for --max {cap}"));
            }
        }
    }
    for (key, floor) in &min_bounds {
        let det = is_deterministic_metric(
            key,
            default_direction(key).unwrap_or(MetricDir::HigherIsBetter),
        );
        if det || lane == TimingLane::Strict {
            any_enforced_check = true;
        }
        if has_zero_sample(&cand, key) {
            any_enforced_check = true;
            breaches.push(format!(
                "candidate metric `{key}` has 0 finite samples (--min {floor})"
            ));
            continue;
        }
        match cand.metrics.get(key) {
            Some(&v) if v.is_finite() => {
                if v < *floor {
                    let msg = format!("candidate metric `{key}` = {v} is below --min {floor}");
                    if det || lane == TimingLane::Strict {
                        breaches.push(msg);
                    } else {
                        advisory_breaches.push(msg);
                    }
                }
            }
            _ => {
                any_enforced_check = true;
                breaches.push(format!(
                    "missing candidate metric `{key}` for --min {floor}"
                ));
            }
        }
    }

    let ok = breaches.is_empty();

    let mut out = Map::new();
    out.insert("ok".into(), json!(ok));
    if !ok {
        let code = if hash_mismatch {
            "E-DETERMINISM"
        } else {
            "E-INVARIANT"
        };
        out.insert("code".into(), json!(code));
    }
    out.insert("command".into(), json!("metrics compare"));
    out.insert("lane".into(), json!(lane.as_str()));
    out.insert("judged".into(), json!(any_enforced_check));
    out.insert(
        "baseline".into(),
        json!({
            "path": base_path.display().to_string(),
            "kind": base.kind,
            "label": resolved_label,
        }),
    );
    out.insert(
        "candidate".into(),
        json!({
            "path": cand_path.display().to_string(),
            "kind": cand.kind,
        }),
    );
    out.insert("mismatches".into(), json!(mismatches));
    out.insert("comparisons".into(), Value::Array(comparisons));
    out.insert("breaches".into(), json!(breaches));
    out.insert("advisory_breaches".into(), json!(advisory_breaches));

    let report = Value::Object(out);
    if let Some(p) = &out_path {
        let mut text = serde_json::to_string_pretty(&report)
            .map_err(|e| io_err(format!("{}: format JSON: {e}", p.display())))?;
        text.push('\n');
        replace_file(p, text.as_bytes())?;
    }
    Ok(report)
}

#[cfg(test)]
mod img_diff_metric_tests {
    use super::*;

    #[test]
    fn extract_img_diff_json_reads_largest_diff_region_pixels_and_handles_null_or_absent() {
        let with_region = json!({
            "exact_match": false,
            "max_channel_diff": 25,
            "mean_abs_error": 0.01,
            "rmse": 0.02,
            "psnr_db": 34.0,
            "diff_pixels": 12,
            "diff_fraction": 0.003,
            "largest_diff_region": { "pixels": 7, "bbox": [2, 3, 4, 6] }
        });
        let ex1 = extract_img_diff_json(with_region.as_object().unwrap());
        assert_eq!(ex1.metrics.get("largest_diff_region.pixels"), Some(&7.0));

        let with_null = json!({
            "exact_match": true,
            "diff_pixels": 0,
            "largest_diff_region": null
        });
        let ex2 = extract_img_diff_json(with_null.as_object().unwrap());
        assert_eq!(ex2.metrics.get("largest_diff_region.pixels"), Some(&0.0));

        let legacy = json!({
            "exact_match": false,
            "diff_pixels": 4
        });
        let ex3 = extract_img_diff_json(legacy.as_object().unwrap());
        assert!(!ex3.metrics.contains_key("largest_diff_region.pixels"));

        assert_eq!(
            default_direction("largest_diff_region.pixels"),
            Some(MetricDir::LowerIsBetter)
        );
    }

    #[test]
    fn extract_clip_json_reads_render_stats_and_sets_lower_is_better() {
        let clip = json!({
            "frames": [
                {
                    "index": 0,
                    "tick": 10,
                    "elapsed_s": 0.5,
                    "mean_luma": 0.4,
                    "luma_std": 0.1,
                    "instance_count": 1024,
                    "render_stats": {
                        "instance_count": 1024,
                        "main_draws": 1024,
                        "opaque_draws": 1020,
                        "translucent_draws": 4,
                        "shadow_draws": 1020
                    }
                }
            ],
            "sheet": { "width": 64, "height": 64 }
        });
        let ex = extract_clip_json(clip.as_object().unwrap());
        assert_eq!(
            ex.metrics.get("frames.0.render_stats.main_draws"),
            Some(&1024.0)
        );
        assert_eq!(
            ex.metrics.get("frames.0.render_stats.opaque_draws"),
            Some(&1020.0)
        );
        assert_eq!(
            ex.metrics.get("frames.0.render_stats.translucent_draws"),
            Some(&4.0)
        );
        assert_eq!(
            ex.metrics.get("frames.0.render_stats.shadow_draws"),
            Some(&1020.0)
        );
        for key in [
            "frames.0.render_stats.main_draws",
            "frames.0.render_stats.opaque_draws",
            "frames.0.render_stats.translucent_draws",
            "frames.0.render_stats.shadow_draws",
        ] {
            assert_eq!(
                default_direction(key),
                Some(MetricDir::LowerIsBetter),
                "{key}"
            );
            assert!(
                is_deterministic_metric(key, MetricDir::LowerIsBetter),
                "{key}"
            );
        }

        let legacy_clip = json!({
            "frames": [
                {
                    "index": 0,
                    "tick": 0,
                    "elapsed_s": 0.0,
                    "mean_luma": 0.25,
                    "instance_count": 2
                }
            ]
        });
        let legacy = extract_clip_json(legacy_clip.as_object().unwrap());
        assert!(
            !legacy
                .metrics
                .contains_key("frames.0.render_stats.main_draws")
        );
        assert_eq!(legacy.metrics.get("frames.0.instance_count"), Some(&2.0));
    }
}
