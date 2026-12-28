//! Agent-first visual CLI verbs (`clip`, `inspect`, `img-diff`) for games
//! built on `scrim` + `scrim-render`.
//!
//! Wire all three verbs into any [`scrim::Game`] with zero global state using
//! [`crate::render_verbs!`]:
//!
//! ```ignore
//! static VERBS: &[scrim::Verb] = scrim_render::render_verbs!(extract_scene);
//! ```

use crate::image::RenderedImage;
use crate::invariants::VisualCheck;
use crate::ir::{ExtractFn, render_err};
use scrim::{CmdResult, Host, build_app_and_config, load_scenario, parse_cli_value, replace_file};
use scrim_core::{Error, Value};
use serde_json::{Map, json};
use std::path::PathBuf;

#[cfg(feature = "gpu")]
use crate::image::{ContactTile, contact_sheet, contact_sheet_dimensions};
#[cfg(feature = "gpu")]
use crate::invariants::{ProjectedSample, all_passed, evaluate_projected_checks};
#[cfg(feature = "gpu")]
use crate::renderer::{BackendPref, RenderConfig, Renderer};

// Preserve the original CLI paths for downstream callers.
pub use crate::multiview::{MAX_CLIP_BUFFER_BYTES, MAX_CLIP_FRAMES};

fn usage(msg: impl Into<String>) -> Error {
    Error::new("E-USAGE", msg)
}

fn validate_output_file_arg(p: &std::path::Path, flag: &str) -> Result<(), Error> {
    if p.as_os_str().is_empty() {
        return Err(usage(format!("`{flag}` path must not be empty")));
    }
    if p.is_dir() {
        return Err(Error::new(
            "E-IO",
            format!("{}: `{flag}` points to a directory", p.display()),
        ));
    }
    Ok(())
}

/// Parses a CLI `--check <SPEC>` visual invariant specification.
///
/// Selectors (`<label>`) match exact instance labels, or prefix-match when
/// ending with `*` (for example `rover*` matches `rover_0`, `rover_1`).
///
/// Supported forms:
/// - `not_blank` or `not_blank:<min_luma_std>,<min_mean_luma>`
/// - `motion` or `motion:<min_diff_fraction>,<min_mean_abs_error>`
/// - `visible:<label>` or `visible:<label>:<min_coverage_pct>` or `visible:<label>:<min_coverage_pct>:unclipped|clipped_ok`
/// - `grounded:<label>:<ground_y>[:<max_gap>[:<max_penetration>]]`
/// - `no_overlap:<label_a>:<label_b>[:<margin>]`
pub fn parse_visual_check(spec: &str) -> Result<VisualCheck, Error> {
    let trimmed = spec.trim();
    if trimmed.is_empty() {
        return Err(usage("empty `--check` specification"));
    }
    let parts: Vec<&str> = trimmed.split(':').collect();
    let check = match parts[0] {
        "not_blank" => match parts.len() {
            1 => VisualCheck::not_blank(),
            2 => {
                let nums: Vec<&str> = parts[1].split(',').collect();
                if nums.len() != 2 {
                    return Err(usage(format!(
                        "invalid `--check {spec}`: expected `not_blank` or `not_blank:<min_luma_std>,<min_mean_luma>`"
                    )));
                }
                VisualCheck::NotBlank {
                    min_luma_std: parse_f64(nums[0].trim(), "not_blank.min_luma_std")?,
                    min_mean_luma: parse_f64(nums[1].trim(), "not_blank.min_mean_luma")?,
                }
            }
            _ => {
                return Err(usage(format!(
                    "invalid `--check {spec}`: expected `not_blank` or `not_blank:<min_luma_std>,<min_mean_luma>`"
                )));
            }
        },
        "motion" => match parts.len() {
            1 => VisualCheck::motion_detected(),
            2 => {
                let nums: Vec<&str> = parts[1].split(',').collect();
                if nums.len() != 2 {
                    return Err(usage(format!(
                        "invalid `--check {spec}`: expected `motion` or `motion:<min_diff_fraction>,<min_mean_abs_error>`"
                    )));
                }
                VisualCheck::MotionDetected {
                    min_diff_fraction: parse_f64(nums[0].trim(), "motion.min_diff_fraction")?,
                    min_mean_abs_error: parse_f64(nums[1].trim(), "motion.min_mean_abs_error")?,
                }
            }
            _ => {
                return Err(usage(format!(
                    "invalid `--check {spec}`: expected `motion` or `motion:<min_diff_fraction>,<min_mean_abs_error>`"
                )));
            }
        },
        "visible" => match parts.len() {
            2 => VisualCheck::SubjectVisible {
                label: parts[1].to_string(),
                min_coverage_pct: 0.25,
                require_unclipped: false,
            },
            3 => VisualCheck::SubjectVisible {
                label: parts[1].to_string(),
                min_coverage_pct: parse_f32(parts[2], "visible.min_coverage_pct")?,
                require_unclipped: false,
            },
            4 => {
                let require_unclipped = match parts[3] {
                    "unclipped" | "true" => true,
                    "clipped_ok" | "false" => false,
                    other => {
                        return Err(usage(format!(
                            "invalid `--check {spec}`: 4th segment `{other}` must be `unclipped`/`true` or `clipped_ok`/`false`"
                        )));
                    }
                };
                VisualCheck::SubjectVisible {
                    label: parts[1].to_string(),
                    min_coverage_pct: parse_f32(parts[2], "visible.min_coverage_pct")?,
                    require_unclipped,
                }
            }
            _ => {
                return Err(usage(format!(
                    "invalid `--check {spec}`: expected `visible:<label>[:<min_coverage_pct>[:unclipped|clipped_ok]]`"
                )));
            }
        },
        "grounded" => match parts.len() {
            3 => VisualCheck::Grounded {
                label: parts[1].to_string(),
                ground_y: parse_f32(parts[2], "grounded.ground_y")?,
                max_gap: 0.05,
                max_penetration: 0.05,
            },
            4 => {
                let tol = parse_f32(parts[3], "grounded.max_gap")?;
                VisualCheck::Grounded {
                    label: parts[1].to_string(),
                    ground_y: parse_f32(parts[2], "grounded.ground_y")?,
                    max_gap: tol,
                    max_penetration: tol,
                }
            }
            5 => VisualCheck::Grounded {
                label: parts[1].to_string(),
                ground_y: parse_f32(parts[2], "grounded.ground_y")?,
                max_gap: parse_f32(parts[3], "grounded.max_gap")?,
                max_penetration: parse_f32(parts[4], "grounded.max_penetration")?,
            },
            _ => {
                return Err(usage(format!(
                    "invalid `--check {spec}`: expected `grounded:<label>:<ground_y>[:<max_gap>[:<max_penetration>]]`"
                )));
            }
        },
        "no_overlap" => match parts.len() {
            3 => VisualCheck::NoAabbOverlap {
                label_a: parts[1].to_string(),
                label_b: parts[2].to_string(),
                margin: 0.0,
            },
            4 => VisualCheck::NoAabbOverlap {
                label_a: parts[1].to_string(),
                label_b: parts[2].to_string(),
                margin: parse_f32(parts[3], "no_overlap.margin")?,
            },
            _ => {
                return Err(usage(format!(
                    "invalid `--check {spec}`: expected `no_overlap:<label_a>:<label_b>[:<margin>]`"
                )));
            }
        },
        other => {
            return Err(usage(format!(
                "unknown visual check `{other}` in `--check {spec}` (expected `not_blank`, `motion`, `visible`, `grounded`, or `no_overlap`)"
            )));
        }
    };
    check
        .validate()
        .map_err(|e| usage(format!("invalid `--check {spec}`: {}", e.message)))?;
    Ok(check)
}

/// Executes the CPU-only `inspect` verb: steps a scenario to `--at <tick>`,
/// extracts the typed [`crate::Frame`] without mutating simulation state, and
/// emits structured JSON (`ir_hash`, camera, scene AABB, and projected screen
/// bounding boxes for every instance).
pub fn run_inspect(host: &mut Host<'_>, args: &[String], extract: ExtractFn) -> CmdResult {
    let mut scenario_path: Option<PathBuf> = None;
    let mut at_tick: u64 = 0;
    let mut seed_override: Option<u64> = None;
    let mut extra_sets: Vec<(String, Value)> = Vec::new();
    let mut width: u32 = 640;
    let mut height: u32 = 360;
    let mut out_path: Option<PathBuf> = None;

    let mut i = 0;
    let mut after_double_dash = false;
    while i < args.len() {
        let arg = args[i].as_str();
        if !after_double_dash && arg == "--" {
            after_double_dash = true;
            i += 1;
            continue;
        }
        if !after_double_dash {
            match arg {
                "--at" => {
                    at_tick = parse_u64(next_val(args, &mut i, "--at")?, "--at")?;
                    i += 1;
                    continue;
                }
                "--seed" => {
                    seed_override = Some(parse_u64(next_val(args, &mut i, "--seed")?, "--seed")?);
                    i += 1;
                    continue;
                }
                "--set" => {
                    extra_sets.push(parse_set(next_val(args, &mut i, "--set")?)?);
                    i += 1;
                    continue;
                }
                "--width" => {
                    width = parse_u32(next_val(args, &mut i, "--width")?, "--width")?;
                    i += 1;
                    continue;
                }
                "--height" => {
                    height = parse_u32(next_val(args, &mut i, "--height")?, "--height")?;
                    i += 1;
                    continue;
                }
                "--out" => {
                    out_path = Some(PathBuf::from(next_val(args, &mut i, "--out")?));
                    i += 1;
                    continue;
                }
                a if a.starts_with('-') => {
                    return Err(usage(format!(
                        "unknown flag `{a}` for `inspect` (expected `--at`, `--seed`, `--set`, `--width`, `--height`, `--out`)"
                    )));
                }
                _ => {}
            }
        }
        if scenario_path.is_some() {
            return Err(usage(format!(
                "unexpected extra positional argument `{arg}` for `inspect` (expected 1 scenario path)"
            )));
        }
        scenario_path = Some(PathBuf::from(arg));
        i += 1;
    }

    let Some(path) = scenario_path else {
        return Err(usage(
            "usage: <game> inspect <scenario.toml> [--at N] [--seed N] [--set path=val]... [--width W] [--height H] [--out path.json]",
        ));
    };
    if width == 0 || width > crate::MAX_IMAGE_DIMENSION {
        return Err(usage(format!(
            "`--width` = {width} must be in 1..={}",
            crate::MAX_IMAGE_DIMENSION
        )));
    }
    if height == 0 || height > crate::MAX_IMAGE_DIMENSION {
        return Err(usage(format!(
            "`--height` = {height} must be in 1..={}",
            crate::MAX_IMAGE_DIMENSION
        )));
    }
    if let Some(out) = &out_path {
        validate_output_file_arg(out, "--out")?;
    }

    let sc = load_scenario(&path)?;
    let seed = seed_override.unwrap_or(sc.seed);
    let (app, cfg) = build_app_and_config(host, &sc, seed, sc.parallel, &extra_sets, None)?;
    let mut sim = app.build_with_scene(&cfg, sc.scene.as_ref())?;
    if at_tick > 0 {
        sim.steps(at_tick)?;
    }

    let hash_before = sim.hash()?;
    let frame = extract(&sim)?;
    let hash_after = sim.hash()?;
    if hash_before != hash_after {
        return Err(Error::new(
            "E-DETERMINISM",
            format!(
                "render extractor perturbed Sim::hash() at tick {at_tick} ({hash_before} -> {hash_after})"
            ),
        ));
    }
    if frame.tick != at_tick {
        return Err(render_err(format!(
            "render extractor returned frame.tick = {} at simulation tick {at_tick}",
            frame.tick
        )));
    }

    let inspect = frame.to_inspect_json(width, height)?;
    let mut report = Map::new();
    report.insert("ok".into(), Value::Bool(true));
    report.insert("scenario".into(), json!(path.display().to_string()));
    report.insert("seed".into(), json!(seed));
    report.insert("sim_hash".into(), json!(hash_before));
    if let Value::Object(obj) = inspect {
        for (k, v) in obj {
            report.insert(k, v);
        }
    }
    if let Some(out) = &out_path {
        let bytes = serde_json::to_vec_pretty(&Value::Object(report.clone()))
            .map_err(|e| Error::new("E-IO", format!("serialize inspect JSON: {e}")))?;
        replace_file(out, &bytes)?;
        report.insert("out".into(), json!(out.display().to_string()));
    }
    Ok(Value::Object(report))
}

/// Executes the CPU-only `img-diff` verb: compares two PNG files, computes
/// quantitative error metrics (`exact_match`, `max_channel_diff`, `mean_abs_error`,
/// `rmse`, `psnr_db`, `diff_pixels`, `diff_fraction`, `largest_diff_region`),
/// optionally writes an amplified visual diff heatmap PNG, and enforces any requested thresholds.
pub fn run_img_diff(_host: &mut Host<'_>, args: &[String]) -> CmdResult {
    let mut paths: Vec<PathBuf> = Vec::new();
    let mut out_heatmap: Option<PathBuf> = None;
    let mut game_path: Option<PathBuf> = None;
    let mut amplify: u8 = 8;
    let mut tolerance: u8 = 0;
    let mut max_mae: Option<f64> = None;
    let mut min_psnr: Option<f64> = None;
    let mut max_diff_fraction: Option<f64> = None;
    let mut max_contiguous_pixels: Option<u64> = None;
    let mut require_exact = false;

    let mut i = 0;
    let mut after_double_dash = false;
    while i < args.len() {
        let arg = args[i].as_str();
        if !after_double_dash && arg == "--" {
            after_double_dash = true;
            i += 1;
            continue;
        }
        if !after_double_dash {
            match arg {
                "--out" => {
                    out_heatmap = Some(PathBuf::from(next_val(args, &mut i, "--out")?));
                    i += 1;
                    continue;
                }
                "--game" => {
                    if game_path.is_some() {
                        return Err(usage("duplicate `--game` flag for `img-diff`"));
                    }
                    let val = next_val(args, &mut i, "--game")?;
                    if val.is_empty() {
                        return Err(usage("`--game` path must not be empty"));
                    }
                    game_path = Some(PathBuf::from(val));
                    i += 1;
                    continue;
                }
                a if a.starts_with("--game=") => {
                    if game_path.is_some() {
                        return Err(usage("duplicate `--game` flag for `img-diff`"));
                    }
                    let val = a.strip_prefix("--game=").unwrap_or("");
                    if val.is_empty() {
                        return Err(usage("`--game=` requires a non-empty path"));
                    }
                    game_path = Some(PathBuf::from(val));
                    i += 1;
                    continue;
                }
                "--amplify" => {
                    let v = parse_u32(next_val(args, &mut i, "--amplify")?, "--amplify")?;
                    if !(1..=32).contains(&v) {
                        return Err(usage(format!("`--amplify` = {v} must be in 1..=32")));
                    }
                    amplify = v as u8;
                    i += 1;
                    continue;
                }
                "--tolerance" => {
                    let v = parse_u32(next_val(args, &mut i, "--tolerance")?, "--tolerance")?;
                    if v > 255 {
                        return Err(usage(format!("`--tolerance` = {v} must be in 0..=255")));
                    }
                    tolerance = v as u8;
                    i += 1;
                    continue;
                }
                "--max-mae" => {
                    let v = parse_f64(next_val(args, &mut i, "--max-mae")?, "--max-mae")?;
                    if !(0.0..=1.0).contains(&v) {
                        return Err(usage(format!("`--max-mae` = {v} must be in [0.0, 1.0]")));
                    }
                    max_mae = Some(v);
                    i += 1;
                    continue;
                }
                "--min-psnr" => {
                    let v = parse_f64(next_val(args, &mut i, "--min-psnr")?, "--min-psnr")?;
                    if v < 0.0 {
                        return Err(usage(format!("`--min-psnr` = {v} must be >= 0.0")));
                    }
                    min_psnr = Some(v);
                    i += 1;
                    continue;
                }
                "--max-diff-fraction" => {
                    let v = parse_f64(
                        next_val(args, &mut i, "--max-diff-fraction")?,
                        "--max-diff-fraction",
                    )?;
                    if !(0.0..=1.0).contains(&v) {
                        return Err(usage(format!(
                            "`--max-diff-fraction` = {v} must be in [0.0, 1.0]"
                        )));
                    }
                    max_diff_fraction = Some(v);
                    i += 1;
                    continue;
                }
                "--max-contiguous-pixels" => {
                    let v = parse_u64(
                        next_val(args, &mut i, "--max-contiguous-pixels")?,
                        "--max-contiguous-pixels",
                    )?;
                    max_contiguous_pixels = Some(v);
                    i += 1;
                    continue;
                }
                "--exact" => {
                    require_exact = true;
                    i += 1;
                    continue;
                }
                a if a.starts_with('-') => {
                    return Err(usage(format!(
                        "unknown flag `{a}` for `img-diff` (expected `--out`, `--amplify`, `--tolerance`, `--max-mae`, `--min-psnr`, `--max-diff-fraction`, `--max-contiguous-pixels`, `--exact`, `--game`)"
                    )));
                }
                _ => {}
            }
        }
        paths.push(PathBuf::from(arg));
        i += 1;
    }

    if paths.len() != 2 {
        return Err(usage(
            "usage: <game> img-diff <a.png> <b.png> [--out heatmap.png] [--amplify N] [--tolerance N] [--max-mae F] [--min-psnr F] [--max-diff-fraction F] [--max-contiguous-pixels N] [--exact] [--game game.toml]",
        ));
    }
    if let Some(gp) = &game_path {
        let _ = scrim::load_game(gp)?;
    }
    if let Some(out) = &out_heatmap {
        validate_output_file_arg(out, "--out")?;
    }

    let img_a = RenderedImage::read_png(&paths[0])?;
    let img_b = RenderedImage::read_png(&paths[1])?;
    let diff = img_a.diff_with_tolerance(&img_b, tolerance)?;

    if let Some(out) = &out_heatmap {
        let heat = img_a.diff_heatmap(&img_b, amplify)?;
        heat.write_png(out)?;
    }

    let mut failures = Vec::new();
    if require_exact && !diff.exact_match {
        failures.push(format!(
            "images are not byte-identical (max_channel_diff={}, diff_pixels={})",
            diff.max_channel_diff, diff.diff_pixels
        ));
    }
    if let Some(lim) = max_mae
        && diff.mean_abs_error > lim
    {
        failures.push(format!(
            "mean_abs_error {:.6} exceeds --max-mae {lim:.6}",
            diff.mean_abs_error
        ));
    }
    if let Some(lim) = min_psnr
        && let Some(psnr) = diff.psnr_db
        && psnr < lim
    {
        failures.push(format!("psnr_db {psnr:.3} is below --min-psnr {lim:.3}"));
    }
    if let Some(lim) = max_diff_fraction
        && diff.diff_fraction > lim
    {
        failures.push(format!(
            "diff_fraction {:.6} exceeds --max-diff-fraction {lim:.6}",
            diff.diff_fraction
        ));
    }
    if let Some(lim) = max_contiguous_pixels {
        let largest = diff.largest_diff_region.map_or(0, |r| r.pixels);
        if largest > lim {
            failures.push(format!(
                "largest_diff_region.pixels {largest} exceeds --max-contiguous-pixels {lim}"
            ));
        }
    }

    let ok = failures.is_empty();
    let mut report = Map::new();
    report.insert("ok".into(), Value::Bool(ok));
    if !ok {
        report.insert("code".into(), json!("E-INVARIANT"));
    }
    report.insert("a".into(), json!(paths[0].display().to_string()));
    report.insert("b".into(), json!(paths[1].display().to_string()));
    report.insert("tolerance".into(), json!(tolerance));
    report.insert("width".into(), json!(diff.width));
    report.insert("height".into(), json!(diff.height));
    report.insert("exact_match".into(), json!(diff.exact_match));
    report.insert("max_channel_diff".into(), json!(diff.max_channel_diff));
    report.insert("mean_abs_error".into(), json!(diff.mean_abs_error));
    report.insert("rmse".into(), json!(diff.rmse));
    report.insert("psnr_db".into(), json!(diff.psnr_db));
    report.insert("diff_pixels".into(), json!(diff.diff_pixels));
    report.insert("diff_fraction".into(), json!(diff.diff_fraction));
    report.insert(
        "largest_diff_region".into(),
        json!(diff.largest_diff_region),
    );
    if let Some(out) = &out_heatmap {
        report.insert("heatmap".into(), json!(out.display().to_string()));
    }
    if !failures.is_empty() {
        report.insert("failures".into(), json!(failures));
    }
    Ok(Value::Object(report))
}

// Share each pose walk and projection between inspection and checks. No
// source assets are retained beyond this tick, even with per-tick textures.
#[cfg(feature = "gpu")]
fn clip_geometry(
    prepared: &crate::PreparedFrame<'_>,
    width: u32,
    height: u32,
    ir_hash: &str,
    inspect: Option<&mut Vec<Value>>,
) -> Result<Vec<crate::ProjectedInstance>, Error> {
    let projected = prepared.project_instances(width, height)?;
    if let Some(dest) = inspect {
        dest.push(
            prepared
                .frame()
                .inspect_projected(width, height, ir_hash, &projected),
        );
    }
    Ok(projected)
}

/// Executes the headless GPU/Lavapipe `clip` verb: runs a scenario, captures a
/// multi-frame clip, optionally writes individual PNGs + a labeled contact sheet
/// + inspection JSON, and evaluates all requested [`VisualCheck`] invariants.
#[cfg(feature = "gpu")]
pub fn run_clip(host: &mut Host<'_>, args: &[String], extract: ExtractFn) -> CmdResult {
    let mut scenario_path: Option<PathBuf> = None;
    let mut out_sheet: Option<PathBuf> = None;
    let mut frames_dir: Option<PathBuf> = None;
    let mut inspect_out: Option<PathBuf> = None;
    let mut seed_override: Option<u64> = None;
    let mut ticks_override: Option<u64> = None;
    let mut extra_sets: Vec<(String, Value)> = Vec::new();
    let mut frame_count: Option<usize> = None;
    let mut explicit_at: Option<Vec<u64>> = None;
    let mut width: u32 = 320;
    let mut height: u32 = 180;
    let mut shadow_size: u32 = 512;
    let mut cols: u32 = 2;
    let mut pad: u32 = 6;
    let mut backend = BackendPref::Auto;
    let mut timings = false;
    let mut checks: Vec<VisualCheck> = Vec::new();
    let mut check_specs: Vec<String> = Vec::new();

    let mut i = 0;
    let mut after_double_dash = false;
    while i < args.len() {
        let arg = args[i].as_str();
        if !after_double_dash && arg == "--" {
            after_double_dash = true;
            i += 1;
            continue;
        }
        if !after_double_dash {
            match arg {
                "--out" => {
                    out_sheet = Some(PathBuf::from(next_val(args, &mut i, "--out")?));
                    i += 1;
                    continue;
                }
                "--frames-dir" => {
                    frames_dir = Some(PathBuf::from(next_val(args, &mut i, "--frames-dir")?));
                    i += 1;
                    continue;
                }
                "--inspect-out" => {
                    inspect_out = Some(PathBuf::from(next_val(args, &mut i, "--inspect-out")?));
                    i += 1;
                    continue;
                }
                "--seed" => {
                    seed_override = Some(parse_u64(next_val(args, &mut i, "--seed")?, "--seed")?);
                    i += 1;
                    continue;
                }
                "--ticks" => {
                    ticks_override =
                        Some(parse_u64(next_val(args, &mut i, "--ticks")?, "--ticks")?);
                    i += 1;
                    continue;
                }
                "--set" => {
                    extra_sets.push(parse_set(next_val(args, &mut i, "--set")?)?);
                    i += 1;
                    continue;
                }
                "--frames" => {
                    let n = parse_usize(next_val(args, &mut i, "--frames")?, "--frames")?;
                    if n == 0 || n > MAX_CLIP_FRAMES {
                        return Err(usage(format!(
                            "`--frames` = {n} must be in 1..={MAX_CLIP_FRAMES}"
                        )));
                    }
                    frame_count = Some(n);
                    i += 1;
                    continue;
                }
                "--at" => {
                    let raw = next_val(args, &mut i, "--at")?;
                    let mut list = Vec::new();
                    for tok in raw.split(',') {
                        if list.len() >= MAX_CLIP_FRAMES {
                            return Err(usage(format!(
                                "`--at` must specify 1..={MAX_CLIP_FRAMES} ticks"
                            )));
                        }
                        let t = parse_u64(tok.trim(), "--at")?;
                        if let Some(&prev) = list.last()
                            && t <= prev
                        {
                            return Err(usage(format!(
                                "`--at` ticks must be strictly increasing (saw {t} after {prev})"
                            )));
                        }
                        list.push(t);
                    }
                    if list.is_empty() {
                        return Err(usage(format!(
                            "`--at` must specify 1..={MAX_CLIP_FRAMES} ticks"
                        )));
                    }
                    explicit_at = Some(list);
                    i += 1;
                    continue;
                }
                "--width" => {
                    width = parse_u32(next_val(args, &mut i, "--width")?, "--width")?;
                    i += 1;
                    continue;
                }
                "--height" => {
                    height = parse_u32(next_val(args, &mut i, "--height")?, "--height")?;
                    i += 1;
                    continue;
                }
                "--shadow-size" => {
                    shadow_size =
                        parse_u32(next_val(args, &mut i, "--shadow-size")?, "--shadow-size")?;
                    i += 1;
                    continue;
                }
                "--cols" => {
                    cols = parse_u32(next_val(args, &mut i, "--cols")?, "--cols")?;
                    if cols == 0 {
                        return Err(usage("`--cols` must be >= 1"));
                    }
                    i += 1;
                    continue;
                }
                "--pad" => {
                    pad = parse_u32(next_val(args, &mut i, "--pad")?, "--pad")?;
                    if pad > 64 {
                        return Err(usage(format!("`--pad` = {pad} must be <= 64")));
                    }
                    i += 1;
                    continue;
                }
                "--backend" => {
                    backend = match next_val(args, &mut i, "--backend")? {
                        "auto" => BackendPref::Auto,
                        "hardware" | "hw" => BackendPref::Hardware,
                        "software" | "sw" | "lavapipe" => BackendPref::Software,
                        other => {
                            return Err(usage(format!(
                                "invalid `--backend {other}` (expected `auto`, `hardware`, or `software`)"
                            )));
                        }
                    };
                    i += 1;
                    continue;
                }
                "--timings" => {
                    timings = true;
                    i += 1;
                    continue;
                }
                "--check" => {
                    let raw = next_val(args, &mut i, "--check")?;
                    checks.push(parse_visual_check(raw)?);
                    check_specs.push(raw.trim().to_string());
                    i += 1;
                    continue;
                }
                a if a.starts_with('-') => {
                    return Err(usage(format!(
                        "unknown flag `{a}` for `clip` (expected `--out`, `--frames-dir`, `--inspect-out`, `--seed`, `--ticks`, `--set`, `--frames`, `--at`, `--width`, `--height`, `--shadow-size`, `--cols`, `--pad`, `--backend`, `--timings`, `--check`)"
                    )));
                }
                _ => {}
            }
        }
        if scenario_path.is_some() {
            return Err(usage(format!(
                "unexpected extra positional argument `{arg}` for `clip` (expected 1 scenario path)"
            )));
        }
        scenario_path = Some(PathBuf::from(arg));
        i += 1;
    }

    let Some(path) = scenario_path else {
        return Err(usage(
            "usage: <game> clip <scenario.toml> [--out sheet.png] [--frames-dir dir] [--inspect-out inspect.json] [--seed N] [--ticks N] [--set path=val]... [--frames N | --at t0,t1,...] [--width W] [--height H] [--shadow-size S] [--cols C] [--pad P] [--backend auto|hardware|software] [--timings] [--check SPEC]...",
        ));
    };
    if frame_count.is_some() && explicit_at.is_some() {
        return Err(usage("`--frames` and `--at` are mutually exclusive"));
    }

    let sc = load_scenario(&path)?;
    let seed = seed_override.unwrap_or(sc.seed);

    let capture_ticks: Vec<u64> = if let Some(at_list) = explicit_at {
        let max_at = *at_list.last().expect("non-empty at_list");
        if let Some(t_lim) = ticks_override
            && max_at > t_lim
        {
            return Err(usage(format!(
                "`--at` tick {max_at} exceeds explicit `--ticks {t_lim}`"
            )));
        }
        at_list
    } else {
        let total_ticks = ticks_override.unwrap_or(sc.ticks);
        let n = frame_count.unwrap_or(4);
        compute_even_ticks(total_ticks, n)?
    };
    let max_tick = *capture_ticks.last().expect("non-empty capture_ticks");

    let cfg_render = RenderConfig {
        width,
        height,
        shadow_size,
        backend,
    };
    cfg_render.validate()?;
    let total_clip_bytes = (capture_ticks.len() as u64)
        .checked_mul(u64::from(width))
        .and_then(|v| v.checked_mul(u64::from(height)))
        .and_then(|v| v.checked_mul(4))
        .ok_or_else(|| render_err("clip frame buffer byte size overflow"))?;
    if total_clip_bytes > MAX_CLIP_BUFFER_BYTES as u64 {
        return Err(render_err(format!(
            "clip retains {} frames at {width}x{height} ({total_clip_bytes} RGBA bytes), exceeding MAX_CLIP_BUFFER_BYTES ({MAX_CLIP_BUFFER_BYTES})",
            capture_ticks.len()
        )));
    }
    if let Some(sheet_path) = &out_sheet {
        validate_output_file_arg(sheet_path, "--out")?;
        contact_sheet_dimensions(capture_ticks.len(), width, height, cols, pad)?;
    }
    if let Some(insp_path) = &inspect_out {
        validate_output_file_arg(insp_path, "--inspect-out")?;
    }
    if let Some(dir) = &frames_dir {
        if dir.as_os_str().is_empty() {
            return Err(usage("`--frames-dir` path must not be empty"));
        }
        if dir.is_file() {
            return Err(Error::new(
                "E-IO",
                format!("{}: `--frames-dir` points to a regular file", dir.display()),
            ));
        }
    }

    let (app, sim_cfg) = build_app_and_config(host, &sc, seed, sc.parallel, &extra_sets, None)?;
    let mut sim = app.build_with_scene(&sim_cfg, sc.scene.as_ref())?;
    let mut renderer = if timings {
        let mut r = Renderer::new_with_gpu_timestamps(cfg_render)?;
        r.set_timing_enabled(true);
        r
    } else {
        Renderer::new(cfg_render)?
    };

    let mut measurements = Vec::with_capacity(capture_ticks.len());
    let mut labels = Vec::with_capacity(capture_ticks.len());
    let mut captured_images: Vec<RenderedImage> = Vec::with_capacity(capture_ticks.len());
    let mut frame_summaries: Vec<Value> = Vec::with_capacity(capture_ticks.len());
    let mut inspect_frames: Vec<Value> = Vec::new();

    if let Some(dir) = &frames_dir {
        std::fs::create_dir_all(dir)
            .map_err(|e| Error::new("E-IO", format!("{}: create dir: {e}", dir.display())))?;
    }

    let mut cur_tick = 0u64;
    for (frame_idx, &target_tick) in capture_ticks.iter().enumerate() {
        if target_tick > cur_tick {
            sim.steps(target_tick - cur_tick)?;
            cur_tick = target_tick;
        }
        let hash_before = sim.hash()?;
        let frame = extract(&sim)?;
        let hash_after = sim.hash()?;
        if hash_before != hash_after {
            return Err(Error::new(
                "E-DETERMINISM",
                format!(
                    "render extractor perturbed Sim::hash() at tick {target_tick} ({hash_before} -> {hash_after})"
                ),
            ));
        }
        if frame.tick != target_tick {
            return Err(render_err(format!(
                "render extractor returned frame.tick = {} at simulation tick {target_tick}",
                frame.tick
            )));
        }
        let prepared = crate::PreparedFrame::prepare(&frame)?;
        let ir_hash = prepared.ir_hash();
        let img = renderer.render_prepared(&prepared)?;
        let metrics = img.metrics();
        let rendering = renderer.frame_rendering_telemetry(&frame);
        let render_stats = renderer
            .last_render_stats()
            .and_then(|s| s.per_view.first())
            .cloned()
            .unwrap_or_default();

        let mut summary = json!({
            "index": frame_idx,
            "tick": frame.tick,
            "elapsed_s": frame.elapsed_s,
            "sim_hash": hash_before,
            "ir_hash": ir_hash,
            "pixel_hash": metrics.pixel_hash,
            "mean_luma": metrics.mean_luma,
            "luma_std": metrics.luma_std,
            "is_blank": metrics.is_blank,
            "instance_count": frame.instances.len(),
            "rendering": rendering,
            "render_stats": render_stats,
        });
        if timings
            && let Some(timing) = renderer.clip_timing()?
            && let Some(obj) = summary.as_object_mut()
        {
            obj.insert("timing".into(), json!(timing));
        }

        if let Some(dir) = &frames_dir {
            let file_path = dir.join(format!("frame_{frame_idx:03}_t{:06}.png", frame.tick));
            img.write_png(&file_path)?;
            if let Some(obj) = summary.as_object_mut() {
                obj.insert("file".into(), json!(file_path.display().to_string()));
            }
        }
        if inspect_out.is_some() || !checks.is_empty() {
            let projected = clip_geometry(
                &prepared,
                width,
                height,
                &ir_hash,
                inspect_out.as_ref().map(|_| &mut inspect_frames),
            );
            // Inspection errors are immediate. In check-only mode, preserve
            // the original contract: write the complete evidence first.
            match projected {
                Err(err) if inspect_out.is_some() => return Err(err),
                result if !checks.is_empty() => measurements.push((frame.tick, metrics, result)),
                _ => {}
            }
        }
        if out_sheet.is_some() {
            labels.push(format!("T={:04} {:.2}S", frame.tick, frame.elapsed_s));
        }
        frame_summaries.push(summary);
        captured_images.push(img);
    }

    // Write contact sheet & inspection JSON BEFORE checking invariants so agents can inspect failures.
    let mut sheet_info = None;
    if let Some(sheet_path) = &out_sheet {
        let tiles: Vec<ContactTile<'_>> = labels
            .into_iter()
            .zip(&captured_images)
            .map(|(label, image)| ContactTile { label, image })
            .collect();
        let sheet = contact_sheet(&tiles, cols, pad)?;
        sheet.write_png(sheet_path)?;
        let sm = sheet.metrics();
        sheet_info = Some(json!({
            "path": sheet_path.display().to_string(),
            "width": sheet.width(),
            "height": sheet.height(),
            "pixel_hash": sm.pixel_hash,
        }));
    }

    if let Some(insp_path) = &inspect_out {
        let doc = json!({
            "scenario": path.display().to_string(),
            "seed": seed,
            "viewport": [width, height],
            "adapter": renderer.adapter_summary(),
            "frames": inspect_frames,
        });
        let bytes = serde_json::to_vec_pretty(&doc)
            .map_err(|e| Error::new("E-IO", format!("serialize inspect JSON: {e}")))?;
        replace_file(insp_path, &bytes)?;
    }

    let check_results = if checks.is_empty() {
        Vec::new()
    } else {
        let samples: Vec<_> = measurements
            .into_iter()
            .zip(&captured_images)
            .map(|((tick, metrics, projected), image)| {
                Ok(ProjectedSample {
                    tick,
                    image,
                    metrics,
                    projected: projected?,
                })
            })
            .collect::<Result<_, Error>>()?;
        evaluate_projected_checks(&samples, &checks)?
    };
    let ok = checks.is_empty() || all_passed(&check_results);

    let final_sim_hash = sim.hash()?;
    let mut report = Map::new();
    report.insert("ok".into(), Value::Bool(ok));
    if !ok {
        report.insert("code".into(), json!("E-INVARIANT"));
    }
    report.insert("scenario".into(), json!(path.display().to_string()));
    report.insert("seed".into(), json!(seed));
    report.insert("max_tick".into(), json!(max_tick));
    report.insert("sim_hash".into(), json!(final_sim_hash));
    report.insert("viewport".into(), json!([width, height]));
    report.insert("adapter".into(), json!(renderer.adapter_summary()));
    report.insert("frames".into(), json!(frame_summaries));
    if let Some(si) = sheet_info {
        report.insert("contact_sheet".into(), si);
    }
    if let Some(insp_path) = &inspect_out {
        report.insert("inspect_out".into(), json!(insp_path.display().to_string()));
    }
    if !check_results.is_empty() {
        let annotated: Vec<Value> = check_results
            .iter()
            .zip(&check_specs)
            .map(|(res, spec)| {
                let mut val = json!(res);
                if let Some(obj) = val.as_object_mut() {
                    obj.insert("spec".into(), json!(spec));
                }
                val
            })
            .collect();
        report.insert("checks".into(), Value::Array(annotated));
    }
    Ok(Value::Object(report))
}

#[cfg(feature = "gpu")]
fn compute_even_ticks(total_ticks: u64, n: usize) -> Result<Vec<u64>, Error> {
    if n == 1 {
        return Ok(vec![total_ticks]);
    }
    let gaps = (n - 1) as u64;
    if total_ticks < gaps {
        return Err(usage(format!(
            "cannot sample {n} distinct evenly-spaced frames over {total_ticks} ticks (increase `--ticks` to at least {gaps} or lower `--frames`)"
        )));
    }
    let mut out = Vec::with_capacity(n);
    for idx in 0..n {
        let tick = ((idx as u128) * (total_ticks as u128) / (gaps as u128)) as u64;
        out.push(tick);
    }
    Ok(out)
}

fn next_val<'a>(args: &'a [String], idx: &mut usize, flag: &str) -> Result<&'a str, Error> {
    *idx += 1;
    args.get(*idx)
        .map(String::as_str)
        .ok_or_else(|| usage(format!("`{flag}` requires a value")))
}

fn parse_set(raw: &str) -> Result<(String, Value), Error> {
    let Some((k, v)) = raw.split_once('=') else {
        return Err(usage(format!("`--set` expects `path=value`, got `{raw}`")));
    };
    let key = k.trim();
    if key.is_empty() {
        return Err(usage("`--set` path must not be empty"));
    }
    Ok((key.to_string(), parse_cli_value(v)?))
}

fn parse_u64(raw: &str, name: &str) -> Result<u64, Error> {
    raw.parse::<u64>().map_err(|_| {
        usage(format!(
            "`{name}` expects a non-negative integer, got `{raw}`"
        ))
    })
}

fn parse_u32(raw: &str, name: &str) -> Result<u32, Error> {
    raw.parse::<u32>().map_err(|_| {
        usage(format!(
            "`{name}` expects a non-negative integer, got `{raw}`"
        ))
    })
}

#[cfg(feature = "gpu")]
fn parse_usize(raw: &str, name: &str) -> Result<usize, Error> {
    raw.parse::<usize>().map_err(|_| {
        usage(format!(
            "`{name}` expects a non-negative integer, got `{raw}`"
        ))
    })
}

fn parse_f64(raw: &str, name: &str) -> Result<f64, Error> {
    let v = raw
        .parse::<f64>()
        .map_err(|_| usage(format!("`{name}` expects a finite number, got `{raw}`")))?;
    if !v.is_finite() {
        return Err(usage(format!("`{name}` must be finite, got `{raw}`")));
    }
    Ok(v)
}

fn parse_f32(raw: &str, name: &str) -> Result<f32, Error> {
    let v = raw
        .parse::<f32>()
        .map_err(|_| usage(format!("`{name}` expects a finite number, got `{raw}`")))?;
    if !v.is_finite() {
        return Err(usage(format!("`{name}` must be finite, got `{raw}`")));
    }
    Ok(v)
}

/// Generates the standard visual [`scrim::Verb`] slice (`clip`, `inspect`,
/// `img-diff` when feature `gpu` is enabled; `inspect`, `img-diff` for CPU-only
/// `cli` builds) for a [`scrim::Game`] given a read-only `ExtractFn`
/// (`fn(&Sim) -> Result<Frame, Error>`), with zero global or thread-local state.
#[cfg(feature = "gpu")]
#[macro_export]
macro_rules! render_verbs {
    ($extract:path) => {
        &[
            $crate::__scrim::Verb {
                name: "clip",
                usage: "<game> clip <scenario.toml> [--out sheet.png] [--frames-dir dir] [--inspect-out inspect.json] [--seed N] [--ticks N] [--set path=val]... [--frames N | --at t0,t1,...] [--width W] [--height H] [--shadow-size S] [--cols C] [--pad P] [--backend auto|hardware|software] [--timings] [--check SPEC]...",
                doc: "Render a headless multi-frame clip and labeled contact sheet, and verify visual invariants (--backend: auto uses Metal/DX12/Vulkan or software fallback; software requires Lavapipe/WARP CPU adapter — use auto on macOS; --check: not_blank[:std,luma] | motion[:frac,mae] | visible:<label>[:min_pct[:unclipped|clipped_ok]] | grounded:<label>:<y>[:gap[:pen]] | no_overlap:<a>:<b>[:margin]; <label> matches exact or trailing `*` prefix)",
                run: |host, args| $crate::cli::run_clip(host, args, $extract),
            },
            $crate::__scrim::Verb {
                name: "inspect",
                usage: "<game> inspect <scenario.toml> [--at N] [--seed N] [--set path=val]... [--width W] [--height H] [--out inspect.json]",
                doc: "Inspect Render IR, ir_hash, world AABBs, and projected screen bounding boxes without a GPU",
                run: |host, args| $crate::cli::run_inspect(host, args, $extract),
            },
            $crate::__scrim::Verb {
                name: "img-diff",
                usage: "<game> img-diff <a.png> <b.png> [--out heatmap.png] [--amplify N] [--tolerance N] [--max-mae F] [--min-psnr F] [--max-diff-fraction F] [--max-contiguous-pixels N] [--exact] [--game game.toml]",
                doc: "Compare two PNG renders, emit quantitative diff metrics and optional heatmap, and enforce thresholds",
                run: |host, args| $crate::cli::run_img_diff(host, args),
            },
        ]
    };
}

/// Generates the CPU-only visual [`scrim::Verb`] slice (`inspect`, `img-diff`)
/// when `scrim-render` is compiled with feature `cli` and without feature `gpu`.
#[cfg(not(feature = "gpu"))]
#[macro_export]
macro_rules! render_verbs {
    ($extract:path) => {
        &[
            $crate::__scrim::Verb {
                name: "inspect",
                usage: "<game> inspect <scenario.toml> [--at N] [--seed N] [--set path=val]... [--width W] [--height H] [--out inspect.json]",
                doc: "Inspect Render IR, ir_hash, world AABBs, and projected screen bounding boxes without a GPU",
                run: |host, args| $crate::cli::run_inspect(host, args, $extract),
            },
            $crate::__scrim::Verb {
                name: "img-diff",
                usage: "<game> img-diff <a.png> <b.png> [--out heatmap.png] [--amplify N] [--tolerance N] [--max-mae F] [--min-psnr F] [--max-diff-fraction F] [--max-contiguous-pixels N] [--exact] [--game game.toml]",
                doc: "Compare two PNG renders, emit quantitative diff metrics and optional heatmap, and enforce thresholds",
                run: |host, args| $crate::cli::run_img_diff(host, args),
            },
        ]
    };
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::Frame;
    use scrim::{Game, Host};
    use scrim_core::{App, Plugin, Sim, reflect};
    use std::path::Path;
    use std::sync::atomic::{AtomicU64, Ordering};

    reflect! {
        pub struct Counter {
            pub n: u32 = 0,
        }
    }

    fn build_test_plugin(app: &mut App) {
        app.resource(Counter::default());
        app.schedule("startup = []\n")
            .expect("valid empty schedule");
    }

    static TEST_PLUGIN: Plugin = Plugin {
        name: "cli_test",
        doc: "Minimal test plugin for scrim-render cli tests",
        build: build_test_plugin,
        methods: &[],
        assertions: &[],
    };

    static TEST_GAME: Game = Game {
        name: "cli-test",
        doc: "Test game for scrim-render cli unit tests",
        plugins: &[&TEST_PLUGIN],
        verbs: &[],
        root: ".",
    };

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(tag: &str) -> Self {
            static NEXT: AtomicU64 = AtomicU64::new(0);
            let id = NEXT.fetch_add(1, Ordering::Relaxed);
            let p = std::env::temp_dir().join(format!(
                "scrim_render_cli_test_{tag}_{}_{id}",
                std::process::id()
            ));
            let _ = std::fs::remove_dir_all(&p);
            std::fs::create_dir_all(&p).unwrap();
            Self(p)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn s(args: &[&str]) -> Vec<String> {
        args.iter().map(|x| (*x).to_string()).collect()
    }

    fn write_test_scenario(dir: &Path, filename: &str) -> PathBuf {
        let p = dir.join(filename);
        std::fs::write(&p, "[sim]\nplugins = [\"cli_test\"]\nticks = 10\n").unwrap();
        p
    }

    #[cfg(feature = "gpu")]
    #[test]
    fn clip_releases_input_pixels_before_collecting_the_next_frame() {
        use crate::{Instance, Material, Primitive, TextureData};
        use std::sync::Arc;
        let pixels: Arc<[u8]> = Arc::from([15, 43, 88, 255]);
        let normal_px: Arc<[u8]> = Arc::from([128, 128, 255, 255]);
        let alive = Arc::downgrade(&pixels);
        let alive_normal = Arc::downgrade(&normal_px);
        let mut frame = Frame::default();
        frame
            .textures
            .insert(5, TextureData::from_rgba_srgb(1, 1, pixels).unwrap());
        frame
            .textures
            .insert(6, TextureData::from_rgba_linear(1, 1, normal_px).unwrap());
        frame.instances.push(Instance::new(
            1,
            "tile",
            Primitive::cube(1., 1., 1.),
            scrim_core::glam::Vec3::ZERO,
            Material::default()
                .with_base_color_texture(5, [1.; 2], [0.; 2])
                .with_normal_texture(6, 1.0)
                .with_metallic_roughness_texture(6)
                .with_emissive_texture(5, [1.0, 1.0, 1.0]),
        ));
        let mesh = crate::mesh::build_cube(scrim_core::glam::Vec3::splat(0.5));
        let influences = crate::SkinInfluenceData::new(vec![
            crate::SkinInfluence::rigid(0);
            mesh.vertices.len()
        ])
        .unwrap();
        frame.custom_meshes.insert("skin".into(), mesh);
        frame
            .skin_influences
            .insert("skin".into(), influences.clone());
        frame.skin_palettes.insert(
            1,
            crate::SkinPaletteData::new(vec![scrim_core::glam::Mat4::IDENTITY.to_cols_array()])
                .unwrap(),
        );
        frame.instances.push(
            Instance::new(
                2,
                "sleeve",
                Primitive::Custom("skin".into()),
                scrim_core::glam::Vec3::Y,
                Material::default(),
            )
            .with_skin_palette(1),
        );
        let geometry = frame.project_instances(64, 64).unwrap();
        let expected = frame.to_inspect_json(64, 64).unwrap();
        assert!(alive.upgrade().is_some());
        assert!(alive_normal.upgrade().is_some());
        let mut inspect = Vec::new();
        let mut walks = 0;
        let held = influences.count_walks(&mut walks, || {
            let prepared = crate::PreparedFrame::prepare(&frame).unwrap();
            clip_geometry(&prepared, 64, 64, &prepared.ir_hash(), Some(&mut inspect)).unwrap()
        });
        assert_eq!(walks, 1);
        assert_eq!(inspect[0], expected);
        drop(frame);
        assert!(alive.upgrade().is_none());
        assert!(alive_normal.upgrade().is_none());
        assert_eq!(held, geometry);
    }

    fn dummy_extract(sim: &Sim) -> Result<Frame, Error> {
        Frame::from_sim(sim)
    }

    fn perturbing_extract(sim: &Sim) -> Result<Frame, Error> {
        sim.world.try_resource_mut::<Counter>()?.n += 1;
        Frame::from_sim(sim)
    }

    fn wrong_tick_extract(sim: &Sim) -> Result<Frame, Error> {
        let mut f = Frame::from_sim(sim)?;
        f.tick = f.tick.wrapping_add(1);
        Ok(f)
    }

    #[cfg(feature = "gpu")]
    fn solid_blank_extract(sim: &Sim) -> Result<Frame, Error> {
        let mut f = Frame::from_sim(sim)?;
        f.environment.sky_top = [0.0, 0.0, 0.0];
        f.environment.sky_horizon = [0.0, 0.0, 0.0];
        f.environment.ground_color = [0.0, 0.0, 0.0];
        f.environment.fog_color = [0.0, 0.0, 0.0];
        f.environment.ambient_intensity = 0.0;
        f.sun.intensity = 0.0;
        Ok(f)
    }

    #[test]
    fn render_verbs_macro_compiles_for_active_features() {
        let verbs: &[scrim::Verb] = crate::render_verbs!(dummy_extract);
        #[cfg(feature = "gpu")]
        {
            assert_eq!(verbs.len(), 3);
            assert_eq!(verbs[0].name, "clip");
            assert_eq!(verbs[1].name, "inspect");
            assert_eq!(verbs[2].name, "img-diff");
        }
        #[cfg(not(feature = "gpu"))]
        {
            assert_eq!(verbs.len(), 2);
            assert_eq!(verbs[0].name, "inspect");
            assert_eq!(verbs[1].name, "img-diff");
        }
    }

    #[test]
    fn command_help_uses_registered_render_metadata_without_running_a_verb() {
        let game = Game {
            verbs: crate::render_verbs!(dummy_extract),
            ..Game::ENGINE
        };
        for verb in game.verbs {
            let page = scrim::exec(&game, &s(&["help", verb.name])).unwrap();
            assert_eq!(page["command"]["kind"], "verb");
            assert_eq!(page["command"]["usage"], verb.usage);
            assert_eq!(page["command"]["doc"], verb.doc);
            for flag in ["--help", "-h"] {
                let result = scrim::exec(&game, &s(&[verb.name, flag])).unwrap();
                assert_eq!(result, page);
            }
        }
        let bad = scrim::exec(&game, &s(&["img-diff", "--hlep"])).unwrap_err();
        assert_eq!(bad.code, "E-USAGE");
        #[cfg(feature = "gpu")]
        {
            let bad = scrim::exec(&game, &s(&["clip", "--framess", "2"])).unwrap_err();
            assert_eq!(bad.code, "E-USAGE");
        }
        // After --, --help is an image path, so this must try to read a file.
        let missing = scrim::exec(&game, &s(&["img-diff", "--", "--help", "b.png"])).unwrap_err();
        assert!(missing.message.contains("--help"), "{missing}");
    }

    #[test]
    fn parse_visual_check_accepts_valid_and_rejects_invalid_specs() {
        assert!(matches!(
            parse_visual_check("not_blank").unwrap(),
            VisualCheck::NotBlank { .. }
        ));
        assert!(matches!(
            parse_visual_check("not_blank:0.01, 0.02").unwrap(),
            VisualCheck::NotBlank { .. }
        ));
        assert!(matches!(
            parse_visual_check("motion").unwrap(),
            VisualCheck::MotionDetected { .. }
        ));
        assert!(matches!(
            parse_visual_check("motion:0.01, 0.002").unwrap(),
            VisualCheck::MotionDetected { .. }
        ));
        assert!(matches!(
            parse_visual_check("visible:rover*:1.5:unclipped").unwrap(),
            VisualCheck::SubjectVisible {
                require_unclipped: true,
                ..
            }
        ));
        assert!(matches!(
            parse_visual_check("grounded:rover*:0.0:0.05:0.02").unwrap(),
            VisualCheck::Grounded { .. }
        ));
        assert!(matches!(
            parse_visual_check("no_overlap:rover*:beacon:0.1").unwrap(),
            VisualCheck::NoAabbOverlap { .. }
        ));

        for bad in [
            "",
            "unknown:foo",
            "not_blank:0.1",
            "not_blank:NaN,0.1",
            "motion:-0.1,0.1",
            "visible:",
            "visible:rover:1.0:bogus",
            "visible:rover:150.0",
            "grounded:rover:NaN",
            "grounded:rover:0.0:-0.1",
            "no_overlap::b",
            "no_overlap:a:",
            "no_overlap:a:b:-1.0",
        ] {
            let err = parse_visual_check(bad).expect_err(&format!("expected failure for {bad:?}"));
            assert_eq!(err.code, "E-USAGE", "bad spec {bad:?}: {err}");
        }
    }

    #[test]
    fn inspect_catches_sim_perturbation_wrong_tick_and_supports_double_dash() {
        let tmp = TempDir::new("inspect_neg");
        let sc = write_test_scenario(tmp.path(), "ok.toml");
        let dash_sc = write_test_scenario(tmp.path(), "-leading.toml");
        let mut host = Host::new(&TEST_GAME);

        // Extractor mutating Sim state -> E-DETERMINISM.
        let err =
            run_inspect(&mut host, &s(&[sc.to_str().unwrap()]), perturbing_extract).unwrap_err();
        assert_eq!(err.code, "E-DETERMINISM");

        // Extractor returning wrong frame.tick -> E-RENDER.
        let err =
            run_inspect(&mut host, &s(&[sc.to_str().unwrap()]), wrong_tick_extract).unwrap_err();
        assert_eq!(err.code, "E-RENDER");

        // `--out` pointing at a directory -> E-IO before stepping.
        let err = run_inspect(
            &mut host,
            &s(&[sc.to_str().unwrap(), "--out", tmp.path().to_str().unwrap()]),
            dummy_extract,
        )
        .unwrap_err();
        assert_eq!(err.code, "E-IO");

        // `--` accepts filenames starting with `-`.
        let ok = run_inspect(
            &mut host,
            &s(&["--at", "2", "--", dash_sc.to_str().unwrap()]),
            dummy_extract,
        )
        .unwrap();
        assert_eq!(ok["ok"], true);
        assert_eq!(ok["tick"], 2);
    }

    #[test]
    fn img_diff_validates_thresholds_tolerance_errors_and_double_dash() {
        let tmp = TempDir::new("img_diff_neg");
        let a_path = tmp.path().join("-a.png");
        let b_path = tmp.path().join("-b.png");
        let big_path = tmp.path().join("big.png");
        let bad_png = tmp.path().join("corrupt.png");
        let game_toml = tmp.path().join("game.toml");
        std::fs::write(&game_toml, "name = \"t\"\nplugins = []\n").unwrap();
        std::fs::write(&bad_png, b"not a valid png").unwrap();

        let img_a = RenderedImage::filled(16, 16, [100, 100, 100, 255]).unwrap();
        let mut img_b = RenderedImage::filled(16, 16, [102, 100, 100, 255]).unwrap();
        img_b.set_pixel(0, 0, [200, 50, 50, 255]);
        let img_big = RenderedImage::filled(32, 16, [100, 100, 100, 255]).unwrap();
        img_a.write_png(&a_path).unwrap();
        img_b.write_png(&b_path).unwrap();
        img_big.write_png(&big_path).unwrap();

        let mut host = Host::new(&TEST_GAME);

        // `--` allows filenames starting with `-` and `--tolerance 2` ignores the +2 drift pixels.
        let tol = run_img_diff(
            &mut host,
            &s(&[
                "--tolerance",
                "2",
                "--",
                a_path.to_str().unwrap(),
                b_path.to_str().unwrap(),
            ]),
        )
        .unwrap();
        assert_eq!(tol["ok"], true, "{tol}");
        assert_eq!(tol["exact_match"], false);
        assert_eq!(tol["diff_pixels"], 1);

        // Threshold failures emit `ok: false`, `code: E-INVARIANT`.
        for extra in [
            vec!["--max-mae", "0.0001"],
            vec!["--min-psnr", "90.0"],
            vec!["--max-diff-fraction", "0.0001"],
            vec!["--exact"],
        ] {
            let mut args = extra;
            args.push("--");
            args.push(a_path.to_str().unwrap());
            args.push(b_path.to_str().unwrap());
            let rep = run_img_diff(&mut host, &s(&args)).unwrap();
            assert_eq!(rep["ok"], false, "expected failure for {args:?}: {rep}");
            assert_eq!(rep["code"], "E-INVARIANT");
        }

        // Dimension mismatch and corrupt PNG fail with E-RENDER.
        assert_eq!(
            run_img_diff(
                &mut host,
                &s(&["--", a_path.to_str().unwrap(), big_path.to_str().unwrap()])
            )
            .unwrap_err()
            .code,
            "E-RENDER"
        );
        assert_eq!(
            run_img_diff(
                &mut host,
                &s(&["--", a_path.to_str().unwrap(), bad_png.to_str().unwrap()])
            )
            .unwrap_err()
            .code,
            "E-RENDER"
        );

        // `--out` pointing to a directory fails with E-IO.
        assert_eq!(
            run_img_diff(
                &mut host,
                &s(&[
                    "--out",
                    tmp.path().to_str().unwrap(),
                    "--",
                    a_path.to_str().unwrap(),
                    b_path.to_str().unwrap(),
                ])
            )
            .unwrap_err()
            .code,
            "E-IO"
        );

        // Invalid flags and bounds fail with E-USAGE.
        let g = game_toml.to_str().unwrap();
        let a = a_path.to_str().unwrap();
        let b = b_path.to_str().unwrap();
        for bad_args in [
            vec![a],
            vec![a, b, a],
            vec!["--amplify", "0", "--", a, b],
            vec!["--amplify", "33", "--", a, b],
            vec!["--tolerance", "256", "--", a, b],
            vec!["--max-mae", "-0.1", "--", a, b],
            vec!["--max-mae", "1.1", "--", a, b],
            vec!["--max-mae", "NaN", "--", a, b],
            vec!["--min-psnr", "-1.0", "--", a, b],
            vec!["--max-diff-fraction", "1.5", "--", a, b],
            vec!["--game=", "--", a, b],
            vec!["--game", g, "--game", g, "--", a, b],
        ] {
            let err = run_img_diff(&mut host, &s(&bad_args))
                .expect_err(&format!("expected E-USAGE for {bad_args:?}"));
            assert_eq!(err.code, "E-USAGE", "for {bad_args:?}: {err}");
        }
    }

    #[cfg(feature = "gpu")]
    #[test]
    fn compute_even_ticks_handles_boundaries() {
        assert_eq!(compute_even_ticks(0, 1).unwrap(), vec![0]);
        assert_eq!(compute_even_ticks(120, 4).unwrap(), vec![0, 40, 80, 120]);
        assert_eq!(compute_even_ticks(10, 3).unwrap(), vec![0, 5, 10]);
        assert_eq!(compute_even_ticks(2, 4).unwrap_err().code, "E-USAGE");
    }

    #[cfg(feature = "gpu")]
    #[test]
    fn clip_check_projection_failure_keeps_sheet_and_following_pngs() {
        use crate::{Instance, Material, Primitive};
        use scrim_core::glam::Vec3;
        fn overflowing(sim: &Sim) -> Result<Frame, Error> {
            let mut frame = Frame::from_sim(sim)?;
            frame.instances.push(Instance::new(
                1,
                "floor",
                Primitive::plane(1., 1.),
                Vec3::ZERO,
                Material::default(),
            ));
            if sim.tick() == 0 {
                let mut inst = Instance::new(
                    2,
                    "wide",
                    Primitive::cube(2., 2., 2.),
                    Vec3::ZERO,
                    Material::default(),
                );
                inst.scale.x = f32::MAX;
                inst.cast_shadow = false;
                frame.instances.push(inst);
            }
            Ok(frame)
        }
        let tmp = TempDir::new("projection");
        let sc = write_test_scenario(tmp.path(), "sc.toml");
        let sheet = tmp.path().join("result.png");
        let frames = tmp.path().join("frames");
        let backend = if cfg!(target_os = "macos") {
            "auto"
        } else {
            "software"
        };
        let err = run_clip(
            &mut Host::new(&TEST_GAME),
            &s(&[
                sc.to_str().unwrap(),
                "--at",
                "0,1",
                "--width",
                "64",
                "--height",
                "64",
                "--backend",
                backend,
                "--frames-dir",
                frames.to_str().unwrap(),
                "--out",
                sheet.to_str().unwrap(),
                "--check",
                "not_blank",
            ]),
            overflowing,
        )
        .unwrap_err();
        assert_eq!(err.code, "E-RENDER");
        assert!(err.message.contains("world_aabb overflowed"), "{err}");
        assert!(sheet.is_file());
        assert!(frames.join("frame_001_t000001.png").is_file());
    }

    #[cfg(feature = "gpu")]
    #[test]
    fn clip_validates_preflight_limits_purity_tick_blank_and_double_dash() {
        let tmp = TempDir::new("clip_neg");
        let sc = write_test_scenario(tmp.path(), "ok.toml");
        let dash_sc = write_test_scenario(tmp.path(), "-dash.toml");
        let regular_file = tmp.path().join("not_a_dir");
        std::fs::write(&regular_file, "x").unwrap();
        let sc_s = sc.to_str().unwrap();
        let mut host = Host::new(&TEST_GAME);

        // Argument & limit validation (E-USAGE).
        let at_65 = (0..65).map(|n| n.to_string()).collect::<Vec<_>>().join(",");
        for bad_args in [
            vec![sc_s, "--frames", "2", "--at", "0,5"],
            vec![sc_s, "--at", "0,15", "--ticks", "10"],
            vec![sc_s, "--frames", "0"],
            vec![sc_s, "--frames", "65"],
            vec![sc_s, "--at", at_65.as_str()],
            vec![sc_s, "--cols", "0"],
            vec![sc_s, "--pad", "65"],
            vec![sc_s, "--backend", "vulkan_invalid"],
            vec![sc_s, "--unknown"],
        ] {
            let err = run_clip(&mut host, &s(&bad_args), dummy_extract)
                .expect_err(&format!("expected E-USAGE for {bad_args:?}"));
            assert_eq!(err.code, "E-USAGE", "for {bad_args:?}: {err}");
        }

        // Preflight path errors fail before GPU init (E-IO).
        for bad_io in [
            vec![sc_s, "--frames-dir", regular_file.to_str().unwrap()],
            vec![sc_s, "--out", tmp.path().to_str().unwrap()],
            vec![sc_s, "--inspect-out", tmp.path().to_str().unwrap()],
        ] {
            let err = run_clip(&mut host, &s(&bad_io), dummy_extract).unwrap_err();
            assert_eq!(err.code, "E-IO", "for {bad_io:?}: {err}");
        }

        // Preflight byte caps fail BEFORE GPU init (E-RENDER):
        // 1) Contact sheet exceeds MAX_DECODE_BYTES (128 MiB) while under MAX_IMAGE_DIMENSION.
        let sheet_cap = run_clip(
            &mut host,
            &s(&[
                sc_s,
                "--frames",
                "9",
                "--width",
                "2048",
                "--height",
                "2048",
                "--cols",
                "3",
                "--out",
                tmp.path().join("huge.png").to_str().unwrap(),
            ]),
            dummy_extract,
        )
        .unwrap_err();
        assert_eq!(sheet_cap.code, "E-RENDER");

        // 2) Aggregate frame buffer exceeds MAX_CLIP_BUFFER_BYTES (256 MiB) even without --out.
        let buf_cap = run_clip(
            &mut host,
            &s(&[
                sc_s, "--frames", "17", "--ticks", "20", "--width", "2048", "--height", "2048",
            ]),
            dummy_extract,
        )
        .unwrap_err();
        assert_eq!(buf_cap.code, "E-RENDER");

        let backend_flag = if cfg!(target_os = "macos") {
            "auto"
        } else {
            "software"
        };

        // Extractor perturbing Sim::hash() -> E-DETERMINISM.
        let pert = run_clip(
            &mut host,
            &s(&[
                sc_s,
                "--at",
                "0",
                "--width",
                "64",
                "--height",
                "64",
                "--backend",
                backend_flag,
            ]),
            perturbing_extract,
        )
        .unwrap_err();
        assert_eq!(pert.code, "E-DETERMINISM");

        // Extractor returning wrong frame.tick -> E-RENDER.
        let bad_tick = run_clip(
            &mut host,
            &s(&[
                sc_s,
                "--at",
                "0",
                "--width",
                "64",
                "--height",
                "64",
                "--backend",
                backend_flag,
            ]),
            wrong_tick_extract,
        )
        .unwrap_err();
        assert_eq!(bad_tick.code, "E-RENDER");

        // Solid black frame fails `not_blank` with E-INVARIANT.
        let blank = run_clip(
            &mut host,
            &s(&[
                sc_s,
                "--at",
                "0",
                "--width",
                "64",
                "--height",
                "64",
                "--backend",
                backend_flag,
                "--check",
                "not_blank",
            ]),
            solid_blank_extract,
        )
        .unwrap();
        assert_eq!(blank["ok"], false, "{blank}");
        assert_eq!(blank["code"], "E-INVARIANT");

        // `--` accepts scenario filenames starting with `-`.
        let dash_ok = run_clip(
            &mut host,
            &s(&[
                "--at",
                "0",
                "--width",
                "64",
                "--height",
                "64",
                "--backend",
                backend_flag,
                "--",
                dash_sc.to_str().unwrap(),
            ]),
            dummy_extract,
        )
        .unwrap();
        assert_eq!(dash_ok["ok"], true, "{dash_ok}");
    }

    #[test]
    fn img_diff_largest_region_and_max_contiguous_pixels_cli() {
        let dir = TempDir::new("img-diff-region");
        let a_path = dir.path().join("a.png");
        let b_path = dir.path().join("b.png");

        let base = vec![40u8; 8 * 8 * 4];
        let mut modified = base.clone();
        // Diagonal 3-pixel 8-connected cluster: (1,1), (2,2), (3,2) with strong delta,
        // plus one weak delta=2 pixel at (4,2) that tolerance=2 strips away.
        for &(x, y, val) in &[(1u32, 1u32, 200u8), (2, 2, 200), (3, 2, 200), (4, 2, 42)] {
            let idx = ((y * 8 + x) as usize) * 4;
            modified[idx] = val;
        }
        RenderedImage::new(8, 8, base)
            .unwrap()
            .write_png(&a_path)
            .unwrap();
        RenderedImage::new(8, 8, modified)
            .unwrap()
            .write_png(&b_path)
            .unwrap();

        let mut host = Host::new(&TEST_GAME);
        let a_s = a_path.to_str().unwrap();
        let b_s = b_path.to_str().unwrap();

        // Identical files -> largest_diff_region is null and --max-contiguous-pixels 0 passes.
        let same =
            run_img_diff(&mut host, &s(&[a_s, a_s, "--max-contiguous-pixels", "0"])).unwrap();
        assert_eq!(same["ok"], true);
        assert!(same["largest_diff_region"].is_null());

        // Tolerance 0: all 4 pixels connect -> pixels=4, bbox=[1,1,4,2]; limit 4 passes, limit 3 fails E-INVARIANT.
        let pass_eq =
            run_img_diff(&mut host, &s(&[a_s, b_s, "--max-contiguous-pixels", "4"])).unwrap();
        assert_eq!(pass_eq["ok"], true);
        assert_eq!(pass_eq["largest_diff_region"]["pixels"], 4);
        assert_eq!(pass_eq["largest_diff_region"]["bbox"], json!([1, 1, 4, 2]));

        let fail_lim =
            run_img_diff(&mut host, &s(&[a_s, b_s, "--max-contiguous-pixels", "3"])).unwrap();
        assert_eq!(fail_lim["ok"], false);
        assert_eq!(fail_lim["code"], "E-INVARIANT");

        // Tolerance 2 strips pixel (4,2) -> pixels=3, bbox=[1,1,3,2]; limit 3 now passes!
        let tol_pass = run_img_diff(
            &mut host,
            &s(&[a_s, b_s, "--tolerance", "2", "--max-contiguous-pixels", "3"]),
        )
        .unwrap();
        assert_eq!(tol_pass["ok"], true);
        assert_eq!(tol_pass["largest_diff_region"]["pixels"], 3);
        assert_eq!(tol_pass["largest_diff_region"]["bbox"], json!([1, 1, 3, 2]));

        // Invalid values rejected with E-USAGE.
        for bad in ["-1", "abc", "1.5"] {
            let err = run_img_diff(&mut host, &s(&[a_s, b_s, "--max-contiguous-pixels", bad]))
                .unwrap_err();
            assert_eq!(err.code, "E-USAGE", "bad value `{bad}` must fail E-USAGE");
        }
        let missing =
            run_img_diff(&mut host, &s(&[a_s, b_s, "--max-contiguous-pixels"])).unwrap_err();
        assert_eq!(missing.code, "E-USAGE");
    }

    #[cfg(feature = "gpu")]
    #[test]
    fn clip_emits_per_frame_rendering_telemetry_ldr_and_hdr() {
        use crate::ir::{
            BloomConfig, ContactAoConfig, DofConfig, Instance, Material, PostFxConfig, Primitive,
            SpatialAaConfig, SsgiConfig,
        };
        use scrim_math::glam::Vec3;

        fn ldr_or_hdr_extract(sim: &scrim_core::Sim) -> Result<Frame, Error> {
            let mut f = dummy_extract(sim)?;
            if sim.tick() == 0 {
                // Frame 0: LDR, shadows on, no SSS.
                f.sun.casts_shadow = true;
                f.post_fx = PostFxConfig::default();
            } else if sim.tick() == 1 {
                // Frame 1: HDR with every post-FX enabled + SSS instance + shadows off.
                f.sun.casts_shadow = false;
                f.post_fx = PostFxConfig {
                    hdr_pipeline: true,
                    bloom: BloomConfig {
                        enabled: true,
                        intensity: 0.25,
                        mip_levels: 3,
                        ..BloomConfig::default()
                    },
                    contact_ao: ContactAoConfig {
                        enabled: true,
                        strength: 0.5,
                        ..ContactAoConfig::default()
                    },
                    ssgi: SsgiConfig {
                        enabled: true,
                        intensity: 0.3,
                        ..SsgiConfig::default()
                    },
                    dof: DofConfig {
                        enabled: true,
                        max_blur_px: 4.0,
                        ..DofConfig::default()
                    },
                    spatial_aa: SpatialAaConfig {
                        enabled: true,
                        strength: 0.5,
                        ..SpatialAaConfig::default()
                    },
                    dither: true,
                    ..PostFxConfig::default()
                };
                let mut skin_mat = Material::matte(0.8, 0.6, 0.5, 0.5);
                skin_mat.sss_strength = 0.6;
                f.instances.push(Instance::new(
                    99,
                    "sss_prop",
                    Primitive::Sphere {
                        radius: 0.3,
                        segments: 8,
                        rings: 8,
                    },
                    Vec3::new(0.0, 0.5, 0.0),
                    skin_mat,
                ));
            } else {
                // Frame 2: HDR enabled, but enabled sub-passes have zero strength/intensity/blur
                // so shader guards skip them -> telemetry must truthfully report false.
                f.sun.casts_shadow = true;
                f.post_fx = PostFxConfig {
                    hdr_pipeline: true,
                    bloom: BloomConfig {
                        enabled: true,
                        intensity: 0.0,
                        mip_levels: 3,
                        ..BloomConfig::default()
                    },
                    contact_ao: ContactAoConfig {
                        enabled: true,
                        strength: 0.0,
                        ..ContactAoConfig::default()
                    },
                    ssgi: SsgiConfig {
                        enabled: true,
                        intensity: 0.0,
                        ..SsgiConfig::default()
                    },
                    dof: DofConfig {
                        enabled: true,
                        max_blur_px: 0.0,
                        ..DofConfig::default()
                    },
                    spatial_aa: SpatialAaConfig {
                        enabled: true,
                        strength: 0.0,
                        ..SpatialAaConfig::default()
                    },
                    dither: false,
                    ..PostFxConfig::default()
                };
            }
            Ok(f)
        }

        let dir = TempDir::new("clip-rendering-telemetry");
        let sc_path = dir.path().join("s.toml");
        std::fs::write(&sc_path, "[sim]\nseed = 1\nticks = 5\n").unwrap();

        let mut host = Host::new(&TEST_GAME);
        let backend_flag = if cfg!(target_os = "macos") {
            "auto"
        } else {
            "software"
        };
        let rep = run_clip(
            &mut host,
            &s(&[
                sc_path.to_str().unwrap(),
                "--at",
                "0,1,2",
                "--width",
                "64",
                "--height",
                "64",
                "--backend",
                backend_flag,
            ]),
            ldr_or_hdr_extract,
        )
        .unwrap();
        assert_eq!(rep["ok"], true, "{rep}");
        let frames = rep["frames"].as_array().unwrap();
        assert_eq!(frames.len(), 3);

        // Frame 0 (LDR, shadows=true, sss_lut=false)
        let r0 = &frames[0]["rendering"];
        assert!(r0["backend"].as_str().is_some_and(|b| !b.is_empty()));
        assert_eq!(r0["hdr_active"], false);
        assert!(r0["hdr_fallback_reason"].is_null());
        assert_eq!(r0["bloom"], false);
        assert_eq!(r0["contact_ao"], false);
        assert_eq!(r0["ssgi"], false);
        assert_eq!(r0["dof"], false);
        assert_eq!(r0["spatial_aa"], false);
        assert_eq!(r0["dither"], false);
        assert_eq!(r0["sss_lut"], false);
        assert_eq!(r0["shadows"], true);
        let s0 = &frames[0]["render_stats"];
        assert_eq!(s0["instance_count"], 0);
        assert_eq!(s0["main_draws"], 0);
        assert_eq!(s0["opaque_draws"], 0);
        assert_eq!(s0["translucent_draws"], 0);
        assert_eq!(s0["shadow_draws"], 0);

        // Frame 1 (HDR + all post-FX + sss_lut=true + shadows=false)
        let r1 = &frames[1]["rendering"];
        assert_eq!(r1["hdr_active"], true);
        assert!(r1["hdr_fallback_reason"].is_null());
        assert_eq!(r1["bloom"], true);
        assert_eq!(r1["contact_ao"], true);
        assert_eq!(r1["ssgi"], true);
        assert_eq!(r1["dof"], true);
        assert_eq!(r1["spatial_aa"], true);
        assert_eq!(r1["dither"], true);
        assert_eq!(r1["sss_lut"], true);
        assert_eq!(r1["shadows"], false);
        let s1 = &frames[1]["render_stats"];
        assert_eq!(s1["instance_count"], 1);
        assert_eq!(s1["main_draws"], 1);
        assert_eq!(s1["opaque_draws"], 1);
        assert_eq!(s1["translucent_draws"], 0);
        assert_eq!(s1["shadow_draws"], 0);

        // Frame 2 (HDR active, zero-strength sub-passes reported false)
        let r2 = &frames[2]["rendering"];
        assert_eq!(r2["hdr_active"], true);
        assert_eq!(r2["bloom"], false);
        assert_eq!(r2["contact_ao"], false);
        assert_eq!(r2["ssgi"], false);
        assert_eq!(r2["dof"], false);
        assert_eq!(r2["spatial_aa"], false);
        assert_eq!(r2["dither"], false);
        assert_eq!(r2["sss_lut"], false);
        assert_eq!(r2["shadows"], true);
        let s2 = &frames[2]["render_stats"];
        assert_eq!(s2["instance_count"], 0);
        assert_eq!(s2["main_draws"], 0);
        assert_eq!(s2["shadow_draws"], 0);
    }

    #[cfg(feature = "gpu")]
    #[test]
    fn clip_surfaces_fragmented_vs_grouped_render_stats() {
        use crate::ir::{Instance, Material, Primitive};
        use scrim_math::glam::Vec3;

        fn batch_extract(sim: &scrim_core::Sim) -> Result<Frame, Error> {
            let mut f = dummy_extract(sim)?;
            f.sun.casts_shadow = true;
            let cube = Primitive::Cube {
                half_extents: Vec3::splat(0.2),
            };
            let sphere = Primitive::Sphere {
                radius: 0.2,
                segments: 8,
                rings: 6,
            };
            let mat = Material::matte_srgb(0.6, 0.5, 0.4, 0.5);
            let mut items = vec![
                Instance::new(1, "c0", cube.clone(), Vec3::new(-1.0, 0.0, 0.0), mat),
                Instance::new(2, "s0", sphere.clone(), Vec3::new(-0.3, 0.0, 0.0), mat),
                Instance::new(3, "c1", cube, Vec3::new(0.3, 0.0, 0.0), mat),
                Instance::new(4, "s1", sphere, Vec3::new(1.0, 0.0, 0.0), mat),
            ];
            if sim.tick() == 1 {
                items.swap(1, 2);
            }
            f.instances = items;
            Ok(f)
        }

        let dir = TempDir::new("clip-render-stats");
        let sc_path = dir.path().join("s.toml");
        std::fs::write(&sc_path, "[sim]\nseed = 1\nticks = 3\n").unwrap();

        let mut host = Host::new(&TEST_GAME);
        let backend_flag = if cfg!(target_os = "macos") {
            "auto"
        } else {
            "software"
        };
        let rep = run_clip(
            &mut host,
            &s(&[
                sc_path.to_str().unwrap(),
                "--at",
                "0,1",
                "--width",
                "64",
                "--height",
                "64",
                "--backend",
                backend_flag,
            ]),
            batch_extract,
        )
        .unwrap();
        assert_eq!(rep["ok"], true, "{rep}");
        let frames = rep["frames"].as_array().unwrap();
        assert_eq!(frames.len(), 2);

        // Tick 0: alternating cube/sphere -> 4 main draws, 4 shadow draws.
        let s0 = &frames[0]["render_stats"];
        assert_eq!(s0["instance_count"], 4);
        assert_eq!(s0["main_draws"], 4);
        assert_eq!(s0["opaque_draws"], 4);
        assert_eq!(s0["translucent_draws"], 0);
        assert_eq!(s0["shadow_draws"], 4);

        // Tick 1: grouped cubes then spheres -> 2 main draws, 2 shadow draws, identical pixels.
        let s1 = &frames[1]["render_stats"];
        assert_eq!(s1["instance_count"], 4);
        assert_eq!(s1["main_draws"], 2);
        assert_eq!(s1["opaque_draws"], 2);
        assert_eq!(s1["translucent_draws"], 0);
        assert_eq!(s1["shadow_draws"], 2);
        assert_eq!(frames[0]["pixel_hash"], frames[1]["pixel_hash"]);
        assert!(
            frames[0].get("timing").is_none(),
            "default clip output must omit wall-clock timing"
        );
    }

    #[cfg(feature = "gpu")]
    #[test]
    fn clip_timings_flag_is_opt_in_and_preserves_pixel_and_ir_hashes() {
        let dir = TempDir::new("clip-timings");
        let sc_path = dir.path().join("s.toml");
        std::fs::write(&sc_path, "[sim]\nseed = 3\nticks = 2\n").unwrap();

        let mut host = Host::new(&TEST_GAME);
        let backend_flag = if cfg!(target_os = "macos") {
            "auto"
        } else {
            "software"
        };
        let rep_default = run_clip(
            &mut host,
            &s(&[
                sc_path.to_str().unwrap(),
                "--at",
                "0,1",
                "--width",
                "64",
                "--height",
                "64",
                "--backend",
                backend_flag,
            ]),
            dummy_extract,
        )
        .unwrap();
        let rep_timed = run_clip(
            &mut host,
            &s(&[
                sc_path.to_str().unwrap(),
                "--at",
                "0,1",
                "--width",
                "64",
                "--height",
                "64",
                "--backend",
                backend_flag,
                "--timings",
            ]),
            dummy_extract,
        )
        .unwrap();
        let f_def = rep_default["frames"].as_array().unwrap();
        let f_tim = rep_timed["frames"].as_array().unwrap();
        assert_eq!(f_def.len(), 2);
        assert_eq!(f_tim.len(), 2);
        for i in 0..2 {
            assert!(f_def[i].get("timing").is_none());
            assert_eq!(f_tim[i]["ir_hash"], f_def[i]["ir_hash"]);
            assert_eq!(f_tim[i]["pixel_hash"], f_def[i]["pixel_hash"]);
            let timing = &f_tim[i]["timing"];
            assert!(timing.is_object(), "expected timing object: {timing}");
            assert_eq!(timing["frame_seq"], (i + 1) as u64);
            assert_eq!(timing["target_size"], serde_json::json!([64, 64]));
            assert!(timing["cpu"]["total_wall_ms"].as_f64().unwrap() >= 0.0);
            let gpu = &timing["gpu"];
            if gpu["frame_seq"].is_null() {
                // Devices without a timestamp feature or a valid counter period.
                assert_eq!(gpu["status"], "unavailable", "{gpu}");
                assert!(gpu["unavailable_reason"].is_string());
            } else {
                assert_eq!(gpu["status"], "ready", "{gpu}");
                assert_eq!(gpu["frame_seq"], timing["frame_seq"]);
                assert_eq!(gpu["view_index"], 0);
                assert!(!gpu["passes"].as_array().unwrap().is_empty());
            }
        }
    }
}
