//! Integration, edge-case, delegation, and negative tests for `scrim perf`
//! (`run | ab | sweep`) and `scrim metrics` (`extract | record | compare`).

use scrim::{Game, exec, render_sweep_svg, split_axis_values};
use scrim_core::{App, Ctx, Error, Plugin, Recording, reflect};
use serde_json::{Value, json};
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!(
            "scrim_perf_metrics_test_{}_{}_{}",
            tag,
            std::process::id(),
            id
        ));
        let _ = fs::remove_dir_all(&p);
        fs::create_dir_all(&p).unwrap();
        Self(p)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn s(items: &[&str]) -> Vec<String> {
    items.iter().map(|x| (*x).to_string()).collect()
}

reflect! {
    pub struct BenchBody {
        pub x: f32 [-1_000_000.0..=1_000_000.0] = 0.0,
        pub v: f32 [-1000.0..=1000.0] = 1.0,
    }
}

reflect! {
    pub struct BenchCfg {
        pub work_iters: u32 [1..=50_000] = 4,
        pub spawn_count: u32 [1..=256] = 4,
        pub tag: String = "base".to_string(),
    }
}

fn bench_init(ctx: &mut Ctx<'_>) -> Result<(), Error> {
    let n = ctx.res::<BenchCfg>()?.spawn_count;
    for i in 0..n {
        let e = ctx.spawn()?;
        ctx.insert(
            e,
            BenchBody {
                x: i as f32,
                v: 1.0 + (i as f32) * 0.25,
            },
        )?;
    }
    Ok(())
}

fn bench_step(ctx: &mut Ctx<'_>) -> Result<(), Error> {
    let dt = ctx.dt();
    let work = ctx.res::<BenchCfg>()?.work_iters;
    let mut bodies = ctx.write::<BenchBody>()?;
    for (_e, mut b) in bodies.iter_mut() {
        let mut acc = b.x;
        for k in 0..work {
            acc += (b.v * dt) / ((k + 1) as f32);
        }
        b.x = acc;
    }
    Ok(())
}

static BENCH_PLUGIN: Plugin = Plugin {
    name: "bench",
    doc: "Benchmark fixture plugin",
    build: |app: &mut App| {
        app.component::<BenchBody>().resource(BenchCfg::default());
        app.system("bench::init", bench_init)
            .reads::<BenchCfg>()
            .writes::<BenchBody>()
            .spawns();
        app.system("bench::step", bench_step)
            .reads::<BenchCfg>()
            .writes::<BenchBody>();
        app.schedule(
            r#"
            startup = ["bench::init"]
            [[tick]]
            name = "bench::step"
            "#,
        )
        .unwrap();
    },
    methods: &[],
    assertions: &[],
};

static BENCH_GAME: Game = Game {
    name: "bench-sim",
    doc: "Fixture game for perf & metrics tests",
    plugins: &[&BENCH_PLUGIN],
    verbs: &[],
    root: ".",
};

fn write_bench_scenario(dir: &TempDir, name: &str, ticks: u64, work_iters: u32) -> PathBuf {
    let p = dir.0.join(name);
    fs::write(
        &p,
        format!(
            "[sim]\nplugins = [\"bench\"]\nseed = 7\nticks = {ticks}\ntick_hz = 60\n[sim.set]\n\"bench_cfg.work_iters\" = {work_iters}\n"
        ),
    )
    .unwrap();
    p
}

#[test]
fn perf_run_reports_stats_snapshot_and_advisory_vs_strict_budgets() {
    let dir = TempDir::new("perf_run");
    let sc = write_bench_scenario(&dir, "smoke.toml", 40, 2);
    let out_file = dir.0.join("perf_run.json");

    // 1. Standard run with --measure-snapshot and deterministic + advisory timing budget
    let res = exec(
        &BENCH_GAME,
        &s(&[
            "perf",
            "run",
            sc.to_str().unwrap(),
            "--warmup",
            "1",
            "--iters",
            "4",
            "--measure-snapshot",
            "--budget-ms",
            "0.0000001",
            "--max-entities",
            "16",
            "--lane",
            "advisory",
            "--out",
            out_file.to_str().unwrap(),
        ]),
    )
    .unwrap();

    assert_eq!(res["ok"], true, "{res}");
    assert_eq!(res["command"], "perf run");
    assert_eq!(res["warmup"], 1);
    assert_eq!(res["iters"], 4);
    assert_eq!(res["entities"], 4);
    assert_eq!(res["samples_ms"].as_array().unwrap().len(), 4);
    assert!(res["snapshot_bytes"].as_u64().unwrap() > 0);
    assert!(res["hash"].as_str().unwrap().len() == 16);
    assert!(res["env"]["profile"].is_string());
    assert!(!res["systems"].as_array().unwrap().is_empty());
    assert!(out_file.is_file());

    // 2. Strict lane fails wall-clock breach with E-INVARIANT and STILL writes --out!
    let strict_out = dir.0.join("strict_fail.json");
    let strict = exec(
        &BENCH_GAME,
        &s(&[
            "perf",
            "run",
            sc.to_str().unwrap(),
            "--warmup",
            "0",
            "--iters",
            "3",
            "--budget-ms",
            "0.0",
            "--min-ticks-per-s",
            "1e18",
            "--lane",
            "strict",
            "--out",
            strict_out.to_str().unwrap(),
        ]),
    )
    .unwrap();
    assert_eq!(strict["ok"], false, "{strict}");
    assert_eq!(strict["code"], "E-INVARIANT");
    assert_eq!(strict["budget"]["pass"], false);
    assert_eq!(strict["budget"]["judged"], true);
    assert!(!strict["budget"]["breaches"].as_array().unwrap().is_empty());
    assert!(strict_out.is_file());
    let disk: Value = serde_json::from_str(&fs::read_to_string(&strict_out).unwrap()).unwrap();
    assert_eq!(disk["ok"], false);

    // 3. Deterministic cap fails even in advisory lane (and auto-measures snapshot bytes).
    let det_fail = exec(
        &BENCH_GAME,
        &s(&[
            "perf",
            "run",
            sc.to_str().unwrap(),
            "--warmup",
            "0",
            "--iters",
            "2",
            "--lane",
            "advisory",
            "--max-entities",
            "2",
            "--max-snapshot-bytes",
            "1",
        ]),
    )
    .unwrap();
    assert_eq!(det_fail["ok"], false, "{det_fail}");
    assert_eq!(det_fail["code"], "E-INVARIANT");
    assert_eq!(det_fail["budget"]["breaches"].as_array().unwrap().len(), 2);
}

#[test]
fn perf_ab_interleaves_blocks_checks_hashes_and_scene_overrides() {
    let dir = TempDir::new("perf_ab");
    let sc_a = write_bench_scenario(&dir, "a.toml", 20, 2);
    let sc_b = write_bench_scenario(&dir, "b.toml", 20, 4);

    let scene_a = dir.0.join("scene_a.toml");
    fs::write(
        &scene_a,
        "[[entity]]\nname = \"extra_a\"\n[entity.components.bench_body]\nx = 5.0\nv = 1.0\n",
    )
    .unwrap();
    let scene_b = dir.0.join("scene_b.toml");
    fs::write(
        &scene_b,
        "[[entity]]\nname = \"extra_b\"\n[entity.components.bench_body]\nx = 9.0\nv = 1.0\n",
    )
    .unwrap();

    // Single-scenario mode with matching hashes & --require-same-hash
    let same = exec(
        &BENCH_GAME,
        &s(&[
            "perf",
            "ab",
            sc_a.to_str().unwrap(),
            "--warmup",
            "1",
            "--blocks",
            "6",
            "--boot-iters",
            "200",
            "--stat-seed",
            "42",
            "--require-same-hash",
            "--measure-snapshot",
        ]),
    )
    .unwrap();
    assert_eq!(same["ok"], true, "{same}");
    assert_eq!(same["hashes_equal"], true);
    assert_eq!(
        same["comparison"]["order"],
        json!(["AB", "BA", "AB", "BA", "AB", "BA"])
    );
    assert!(same["a"]["snapshot_bytes"].as_u64().unwrap() > 0);

    // Two-scenario mode with scene overrides + mismatched hashes -> E-DETERMINISM
    let diff = exec(
        &BENCH_GAME,
        &s(&[
            "perf",
            "ab",
            sc_a.to_str().unwrap(),
            sc_b.to_str().unwrap(),
            "--scene-a",
            scene_a.to_str().unwrap(),
            "--scene-b",
            scene_b.to_str().unwrap(),
            "--warmup",
            "0",
            "--blocks",
            "4",
            "--boot-iters",
            "200",
            "--require-same-hash",
        ]),
    )
    .unwrap();
    assert_eq!(diff["ok"], false, "{diff}");
    assert_eq!(diff["code"], "E-DETERMINISM");
    assert_eq!(diff["hashes_equal"], false);
    assert_eq!(diff["a"]["entities"], 5);
    assert_eq!(diff["b"]["entities"], 5);
}

#[test]
fn perf_sweep_handles_1d_2d_axes_scaling_exponent_and_deterministic_charts() {
    // Axis splitter handles quoted commas and nested brackets/braces cleanly.
    let split = split_axis_values("\"a,b\",[1,2],{\"k\":3}").unwrap();
    assert_eq!(split, vec!["\"a,b\"", "[1,2]", "{\"k\":3}"]);
    assert_eq!(split_axis_values("1,,2").unwrap_err().code, "E-USAGE");
    assert_eq!(split_axis_values("[1,2").unwrap_err().code, "E-USAGE");
    assert_eq!(split_axis_values("1,1").unwrap_err().code, "E-USAGE");

    let dir = TempDir::new("perf_sweep");
    let sc = write_bench_scenario(&dir, "sweep.toml", 20, 2);
    let svg_1 = dir.0.join("sweep1.svg");
    let png_1 = dir.0.join("sweep1.png");

    // 1D ticks sweep with scaling exponent and SVG + PNG output
    let r1 = exec(
        &BENCH_GAME,
        &s(&[
            "perf",
            "sweep",
            sc.to_str().unwrap(),
            "--axis",
            "ticks=50,100,200,400",
            "--warmup",
            "1",
            "--iters",
            "3",
            "--plot",
            svg_1.to_str().unwrap(),
            "--png",
            png_1.to_str().unwrap(),
            "--width",
            "640",
            "--height",
            "320",
        ]),
    )
    .unwrap();
    assert_eq!(r1["ok"], true, "{r1}");
    assert_eq!(r1["points"].as_array().unwrap().len(), 4);
    assert!(r1["plot"]["bytes"].as_u64().unwrap() > 100);
    assert!(r1["png"]["bytes"].as_u64().unwrap() > 100);
    if let Some(exp) = r1["scaling_exponent"].as_f64() {
        assert!(exp.is_finite(), "scaling_exponent should be finite: {exp}");
    }

    // Deterministic SVG renderer escapes XML characters and reproduces byte-for-byte.
    let curves = vec![(
        "a<b&\"c'>".to_string(),
        vec![(0, 1.0), (1, f64::NAN), (2, 2.5), (3, -0.0)],
    )];
    let ticks_lbl = vec!["t0".into(), "t1".into(), "t2".into(), "t3".into()];
    let s1 = render_sweep_svg("T <1> & \"2\"", "x & y", &ticks_lbl, &curves, 640, 320).unwrap();
    let s2 = render_sweep_svg("T <1> & \"2\"", "x & y", &ticks_lbl, &curves, 640, 320).unwrap();
    assert_eq!(s1, s2);
    assert!(s1.contains("&lt;1&gt; &amp; &quot;2&quot;"));
    assert!(!s1.contains("-0.00"));

    // 2D sweep combining reflected path and virtual parallel axis
    let r2 = exec(
        &BENCH_GAME,
        &s(&[
            "perf",
            "sweep",
            sc.to_str().unwrap(),
            "--axis",
            "bench_cfg.spawn_count=2,4",
            "--axis",
            "parallel=false,true",
            "--warmup",
            "0",
            "--iters",
            "2",
        ]),
    )
    .unwrap();
    assert_eq!(r2["ok"], true, "{r2}");
    assert_eq!(r2["points"].as_array().unwrap().len(), 4);
    assert!(r2["scaling_exponent"].is_null());

    // Negative caps: 0 axes, 3 axes, > 64 points, > 16 series on axis 2 with --plot
    assert_eq!(
        exec(&BENCH_GAME, &s(&["perf", "sweep", sc.to_str().unwrap()]))
            .unwrap_err()
            .code,
        "E-USAGE"
    );
    assert_eq!(
        exec(
            &BENCH_GAME,
            &s(&[
                "perf",
                "sweep",
                sc.to_str().unwrap(),
                "--axis",
                "ticks=10,20",
                "--axis",
                "seed=1,2",
                "--axis",
                "parallel=false,true",
            ])
        )
        .unwrap_err()
        .code,
        "E-USAGE"
    );
    let seventeen: String = (1..=17)
        .map(|n| n.to_string())
        .collect::<Vec<_>>()
        .join(",");
    assert_eq!(
        exec(
            &BENCH_GAME,
            &s(&[
                "perf",
                "sweep",
                sc.to_str().unwrap(),
                "--axis",
                "ticks=10,20",
                "--axis",
                &format!("seed={seventeen}"),
                "--plot",
                dir.0.join("too_many.svg").to_str().unwrap(),
            ])
        )
        .unwrap_err()
        .code,
        "E-USAGE"
    );
}

#[cfg(unix)]
#[test]
fn perf_ab_delegates_missing_plugins_across_both_scenarios() {
    use std::os::unix::fs::PermissionsExt;

    let dir = TempDir::new("perf_delegate");
    let runner = dir.0.join("runner.sh");
    fs::write(
        &runner,
        "#!/bin/sh\nprintf '{\"ok\":true,\"delegated\":true,\"cmd\":\"%s %s\"}\\n' \"$1\" \"$2\"\n",
    )
    .unwrap();
    let mut perms = fs::metadata(&runner).unwrap().permissions();
    perms.set_mode(0o755);
    fs::set_permissions(&runner, perms).unwrap();

    fs::write(
        dir.0.join("game.toml"),
        "name = \"ext\"\nplugins = [\"plug_a\", \"plug_b\"]\nrunner = \"./runner.sh\"\n",
    )
    .unwrap();
    let sc_a = dir.0.join("a.toml");
    let sc_b = dir.0.join("b.toml");
    fs::write(&sc_a, "[sim]\nplugins = [\"plug_a\"]\nticks = 10\n").unwrap();
    fs::write(&sc_b, "[sim]\nplugins = [\"plug_b\"]\nticks = 10\n").unwrap();

    let delegated = exec(
        &Game::ENGINE,
        &s(&["perf", "ab", sc_a.to_str().unwrap(), sc_b.to_str().unwrap()]),
    )
    .unwrap();
    assert_eq!(delegated["ok"], true);
    assert_eq!(delegated["delegated"], true);
    assert_eq!(delegated["cmd"], "perf ab");
}

#[test]
fn metrics_extract_covers_all_artifact_kinds_csv_safety_and_bounds() {
    let dir = TempDir::new("metrics_extract");

    // 1. `run` JSON fixture (with negative printed leaf to verify CSV doesn't mangle numbers)
    let run_path = dir.0.join("run.json");
    fs::write(
        &run_path,
        json!({
            "ok": true,
            "scenario": "smoke.toml",
            "seed": 1,
            "ticks": 100,
            "tick_hz": 60,
            "hash": "0123456789abcdef",
            "wall_ms": 12.5,
            "ticks_per_s": 8000.0,
            "entities": 8,
            "elapsed_s": 1.6667,
            "events_total": 3,
            "systems": [{"name": "bench::step", "mean_ms": 0.1, "p95_ms": 0.2, "last_ms": 0.1}],
            "printed": {"=evil": -3.5}
        })
        .to_string(),
    )
    .unwrap();

    // CSV without --out returns JSON with `text` field and neutralizes formula text but NOT -3.5.
    let csv_res = exec(
        &Game::ENGINE,
        &s(&[
            "metrics",
            "extract",
            run_path.to_str().unwrap(),
            "--format",
            "csv",
        ]),
    )
    .unwrap();
    assert_eq!(csv_res["ok"], true, "{csv_res}");
    assert_eq!(csv_res["kind"], "run");
    assert_eq!(csv_res["format"], "csv");
    let csv_text = csv_res["text"].as_str().unwrap();
    assert!(csv_text.contains("printed.=evil"));
    assert!(csv_text.contains(",-3.5,"));
    assert!(!csv_text.contains("'-3.5"));

    // Direct formula-start metric name in CSV via trace JSONL
    let trace_path = dir.0.join("trace.jsonl");
    fs::write(
        &trace_path,
        "{\"tick\":1,\"elapsed_s\":0.1,\"entities\":4,\"values\":{\"=cmd\":-2.5}}\n{\"tick\":2,\"elapsed_s\":0.2,\"entities\":4,\"values\":{\"=cmd\":-1.5}}\n",
    )
    .unwrap();
    let tr_csv = exec(
        &Game::ENGINE,
        &s(&[
            "metrics",
            "extract",
            trace_path.to_str().unwrap(),
            "--format",
            "tsv",
        ]),
    )
    .unwrap();
    assert_eq!(tr_csv["kind"], "trace");
    assert!(tr_csv["text"].as_str().unwrap().contains("\t-2.5\t"));

    // Missing metric in --max -> E-INVARIANT (Golden Rule #3)
    let missing_bound = exec(
        &Game::ENGINE,
        &s(&[
            "metrics",
            "extract",
            run_path.to_str().unwrap(),
            "--max",
            "does_not_exist=10",
        ]),
    )
    .unwrap();
    assert_eq!(missing_bound["ok"], false);
    assert_eq!(missing_bound["code"], "E-INVARIANT");

    // `rec` binary recording with an empty/0-sample channel -> --max fails E-INVARIANT
    let mut rec = Recording::new(&["=formula_ch".to_string(), "empty_ch".to_string()], 0);
    rec.ticks.push(vec![vec![-4.25_f32], vec![]]);
    rec.ticks.push(vec![vec![-1.75_f32], vec![f32::NAN]]);
    let rec_path = dir.0.join("flight.rec");
    fs::write(&rec_path, rec.to_bytes()).unwrap();

    let rec_csv = exec(
        &Game::ENGINE,
        &s(&[
            "metrics",
            "extract",
            rec_path.to_str().unwrap(),
            "--format",
            "csv",
        ]),
    )
    .unwrap();
    assert_eq!(rec_csv["kind"], "rec");
    let rec_text = rec_csv["text"].as_str().unwrap();
    assert!(
        rec_text.contains("'=formula_ch,0,,-4.25,"),
        "formula metric should be neutralized while negative value preserved: {rec_text}"
    );
    let zero_fail = exec(
        &Game::ENGINE,
        &s(&[
            "metrics",
            "extract",
            rec_path.to_str().unwrap(),
            "--max",
            "empty_ch.mean=10",
        ]),
    )
    .unwrap();
    assert_eq!(zero_fail["ok"], false);
    assert_eq!(zero_fail["code"], "E-INVARIANT");

    // `inspect`, `clip`, `img-diff` auto-detection
    let inspect_path = dir.0.join("inspect.json");
    fs::write(
        &inspect_path,
        json!({"tick": 10, "elapsed_s": 0.5, "instance_count": 12, "ir_hash": "aaaa", "sim_hash": "bbbb"}).to_string(),
    )
    .unwrap();
    let ins = exec(
        &Game::ENGINE,
        &s(&["metrics", "extract", inspect_path.to_str().unwrap()]),
    )
    .unwrap();
    assert_eq!(ins["kind"], "inspect");
    assert_eq!(ins["metrics"]["instance_count"], 12.0);
    assert_eq!(ins["exact"]["ir_hash"], "aaaa");

    let clip_path = dir.0.join("clip.json");
    fs::write(
        &clip_path,
        json!({
            "pixel_hash": "cccc",
            "sim_hash": "dddd",
            "sheet": {"width": 512, "height": 256},
            "frames": [{"tick": 0, "elapsed_s": 0.0, "mean_luma": 0.4, "luma_std": 0.1, "instance_count": 5}]
        })
        .to_string(),
    )
    .unwrap();
    let cl = exec(
        &Game::ENGINE,
        &s(&["metrics", "extract", clip_path.to_str().unwrap()]),
    )
    .unwrap();
    assert_eq!(cl["kind"], "clip");
    assert_eq!(cl["metrics"]["frames_count"], 1.0);
    assert_eq!(cl["metrics"]["sheet.width"], 512.0);

    let diff_path = dir.0.join("img_diff.json");
    fs::write(
        &diff_path,
        json!({"max_channel_diff": 2, "mean_abs_error": 0.01, "rmse": 0.02, "psnr_db": 42.5, "diff_pixels": 4, "diff_fraction": 0.001, "exact_match": false}).to_string(),
    )
    .unwrap();
    let id = exec(
        &Game::ENGINE,
        &s(&["metrics", "extract", diff_path.to_str().unwrap()]),
    )
    .unwrap();
    assert_eq!(id["kind"], "img-diff");
    assert_eq!(id["metrics"]["psnr_db"], 42.5);
    assert_eq!(id["exact"]["exact_match"], false);
}

#[test]
fn metrics_record_and_compare_enforce_tolerances_lanes_env_and_corruption() {
    let dir = TempDir::new("metrics_compare");
    let store = dir.0.join("history.jsonl");

    let base_perf = dir.0.join("base_perf.json");
    fs::write(
        &base_perf,
        json!({
            "ok": true,
            "command": "perf run",
            "scenario": "smoke.toml",
            "seed": 1,
            "ticks": 100,
            "tick_hz": 60,
            "hash": "aaaaaaaaaaaaaaaa",
            "entities": 10,
            "snapshot_bytes": 512,
            "env": {"profile": "release", "arch": "x86_64", "os": "linux", "tick_hz": 60, "ticks": 100},
            "step_ms": {"n": 5, "min": 9.5, "max": 10.5, "mean": 10.0, "median": 10.0, "mad": 0.2, "iqr": 0.4, "p50": 10.0, "p95": 10.5, "p99": 10.5, "stddev": 0.3, "cv": 0.03},
            "build_ms": {"n": 5, "min": 1.0, "max": 1.0, "mean": 1.0, "median": 1.0, "mad": 0.0, "iqr": 0.0, "p50": 1.0, "p95": 1.0, "p99": 1.0, "stddev": 0.0, "cv": 0.0},
            "ticks_per_s": {"n": 5, "min": 9500.0, "max": 10500.0, "mean": 10000.0, "median": 10000.0, "mad": 200.0, "iqr": 400.0, "p50": 10000.0, "p95": 10500.0, "p99": 10500.0, "stddev": 300.0, "cv": 0.03}
        })
        .to_string(),
    )
    .unwrap();

    // Record twice into store with distinct labels
    let rec1 = exec(
        &Game::ENGINE,
        &s(&[
            "metrics",
            "record",
            store.to_str().unwrap(),
            base_perf.to_str().unwrap(),
            "--label",
            "v1",
            "--tag",
            "branch=main",
        ]),
    )
    .unwrap();
    assert_eq!(rec1["ok"], true);
    assert_eq!(rec1["records"], 1);

    let rec2 = exec(
        &Game::ENGINE,
        &s(&[
            "metrics",
            "record",
            store.to_str().unwrap(),
            base_perf.to_str().unwrap(),
            "--label",
            "v2",
        ]),
    )
    .unwrap();
    assert_eq!(rec2["records"], 2);

    // Candidate with slower step_ms (+15%) and lower ticks_per_s (-15%), same hash
    let cand_perf = dir.0.join("cand_perf.json");
    fs::write(
        &cand_perf,
        json!({
            "ok": true,
            "command": "perf run",
            "scenario": "smoke.toml",
            "seed": 1,
            "ticks": 100,
            "tick_hz": 60,
            "hash": "aaaaaaaaaaaaaaaa",
            "entities": 10,
            "snapshot_bytes": 512,
            "env": {"profile": "release", "arch": "x86_64", "os": "linux", "tick_hz": 60, "ticks": 100},
            "step_ms": {"n": 5, "min": 11.0, "max": 12.0, "mean": 11.5, "median": 11.5, "mad": 0.2, "iqr": 0.4, "p50": 11.5, "p95": 12.0, "p99": 12.0, "stddev": 0.3, "cv": 0.03},
            "build_ms": {"n": 5, "min": 1.0, "max": 1.0, "mean": 1.0, "median": 1.0, "mad": 0.0, "iqr": 0.0, "p50": 1.0, "p95": 1.0, "p99": 1.0, "stddev": 0.0, "cv": 0.0},
            "ticks_per_s": {"n": 5, "min": 8000.0, "max": 9000.0, "mean": 8500.0, "median": 8500.0, "mad": 200.0, "iqr": 400.0, "p50": 8500.0, "p95": 9000.0, "p99": 9000.0, "stddev": 300.0, "cv": 0.03}
        })
        .to_string(),
    )
    .unwrap();

    // Multi-record store without --baseline-label -> E-USAGE
    assert_eq!(
        exec(
            &Game::ENGINE,
            &s(&[
                "metrics",
                "compare",
                store.to_str().unwrap(),
                cand_perf.to_str().unwrap()
            ])
        )
        .unwrap_err()
        .code,
        "E-USAGE"
    );

    // Advisory lane passes wall-clock regressions while recording advisory_breaches
    let adv = exec(
        &Game::ENGINE,
        &s(&[
            "metrics",
            "compare",
            store.to_str().unwrap(),
            cand_perf.to_str().unwrap(),
            "--baseline-label",
            "v1",
            "--max-rel-pct",
            "5.0",
            "--lane",
            "advisory",
            "--require-same-hash",
        ]),
    )
    .unwrap();
    assert_eq!(adv["ok"], true, "{adv}");
    assert!(!adv["advisory_breaches"].as_array().unwrap().is_empty());

    // Strict lane fails wall-clock regression; combined abs=2.0 + rel=5.0 passes step_ms.median (+1.5 <= 2.0)!
    let strict_fail = exec(
        &Game::ENGINE,
        &s(&[
            "metrics",
            "compare",
            store.to_str().unwrap(),
            cand_perf.to_str().unwrap(),
            "--baseline-label",
            "v1",
            "--rule",
            "step_ms.median:lower_is_better:abs=1.0:rel=5.0",
            "--lane",
            "strict",
        ]),
    )
    .unwrap();
    assert_eq!(strict_fail["ok"], false, "{strict_fail}");
    assert_eq!(strict_fail["code"], "E-INVARIANT");

    let abs_ok = exec(
        &Game::ENGINE,
        &s(&[
            "metrics",
            "compare",
            store.to_str().unwrap(),
            cand_perf.to_str().unwrap(),
            "--baseline-label",
            "v1",
            "--rule",
            "step_ms.median:lower_is_better:abs=2.0:rel=5.0",
            "--max-rel-pct",
            "20.0",
            "--lane",
            "strict",
        ]),
    )
    .unwrap();
    assert_eq!(abs_ok["ok"], true, "{abs_ok}");

    // Profile mismatch fails E-SCENARIO without --allow-mismatch, and succeeds with --allow-mismatch
    let debug_cand = dir.0.join("debug_cand.json");
    fs::write(
        &debug_cand,
        json!({
            "ok": true,
            "command": "perf run",
            "ticks": 100,
            "tick_hz": 60,
            "hash": "bbbbbbbbbbbbbbbb",
            "entities": 10,
            "env": {"profile": "debug", "arch": "x86_64", "os": "linux", "tick_hz": 60, "ticks": 100},
            "step_ms": {"n": 5, "min": 10.0, "max": 10.0, "mean": 10.0, "median": 10.0, "mad": 0.0, "iqr": 0.0, "p50": 10.0, "p95": 10.0, "p99": 10.0, "stddev": 0.0, "cv": 0.0}
        })
        .to_string(),
    )
    .unwrap();
    assert_eq!(
        exec(
            &Game::ENGINE,
            &s(&[
                "metrics",
                "compare",
                base_perf.to_str().unwrap(),
                debug_cand.to_str().unwrap(),
            ])
        )
        .unwrap_err()
        .code,
        "E-SCENARIO"
    );

    let hash_fail = exec(
        &Game::ENGINE,
        &s(&[
            "metrics",
            "compare",
            base_perf.to_str().unwrap(),
            debug_cand.to_str().unwrap(),
            "--allow-mismatch",
            "--require-same-hash",
        ]),
    )
    .unwrap();
    assert_eq!(hash_fail["ok"], false);
    assert_eq!(hash_fail["code"], "E-DETERMINISM");
    assert_eq!(hash_fail["mismatches"].as_array().unwrap().len(), 1);

    // Corrupt JSONL store line reports E-SNAPSHOT with line number
    let bad_store = dir.0.join("corrupt.jsonl");
    fs::write(
        &bad_store,
        "{\"label\":\"ok\",\"source\":\"a.json\",\"kind\":\"run\"}\nNOT_JSON\n",
    )
    .unwrap();
    let corrupt_err = exec(
        &Game::ENGINE,
        &s(&[
            "metrics",
            "record",
            bad_store.to_str().unwrap(),
            base_perf.to_str().unwrap(),
        ]),
    )
    .unwrap_err();
    assert_eq!(corrupt_err.code, "E-SNAPSHOT");
    assert!(
        corrupt_err.message.contains(":2:"),
        "expected line number in error: {corrupt_err:?}"
    );

    #[cfg(unix)]
    {
        let sym = dir.0.join("sym_store.jsonl");
        std::os::unix::fs::symlink(&store, &sym).unwrap();
        let sym_err = exec(
            &Game::ENGINE,
            &s(&[
                "metrics",
                "record",
                sym.to_str().unwrap(),
                base_perf.to_str().unwrap(),
            ]),
        )
        .unwrap_err();
        assert_eq!(sym_err.code, "E-IO");
    }
}

#[test]
fn perf_and_metrics_reject_unknown_flags() {
    assert_eq!(
        exec(&Game::ENGINE, &s(&["perf", "run", "--bogus"]))
            .unwrap_err()
            .code,
        "E-USAGE"
    );
    assert_eq!(
        exec(&Game::ENGINE, &s(&["perf", "ab", "--bogus"]))
            .unwrap_err()
            .code,
        "E-USAGE"
    );
    assert_eq!(
        exec(&Game::ENGINE, &s(&["perf", "sweep", "--bogus"]))
            .unwrap_err()
            .code,
        "E-USAGE"
    );
    assert_eq!(
        exec(&Game::ENGINE, &s(&["metrics", "extract", "--bogus"]))
            .unwrap_err()
            .code,
        "E-USAGE"
    );
    assert_eq!(
        exec(&Game::ENGINE, &s(&["metrics", "record", "--bogus"]))
            .unwrap_err()
            .code,
        "E-USAGE"
    );
    assert_eq!(
        exec(&Game::ENGINE, &s(&["metrics", "compare", "--bogus"]))
            .unwrap_err()
            .code,
        "E-USAGE"
    );
}
