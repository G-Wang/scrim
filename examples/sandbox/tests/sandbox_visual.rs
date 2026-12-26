//! End-to-end visual CLI, Lavapipe clip capture, visual invariant regression,
//! `img-diff`, and bare `scrim` verb delegation tests for `scrim-sandbox`.

#![forbid(unsafe_code)]

use scrim::{Game, Host};
use scrim_render::RenderedImage;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!(
            "scrim_sandbox_test_{tag}_{}_{id}",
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

fn manifest_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn s(args: &[&str]) -> Vec<String> {
    args.iter().map(|x| (*x).to_string()).collect()
}

fn test_backend_flag() -> &'static str {
    if cfg!(target_os = "macos") {
        "auto"
    } else {
        "software"
    }
}

#[test]
fn game_manifest_and_courtyard_determinism_suite_pass() {
    let root = manifest_dir();
    let host = Host::new(&scrim_sandbox::GAME);
    host.check_game_file(&root.join("game.toml"), Some("scrim-sandbox"))
        .unwrap();

    let courtyard = root.join("scenarios/courtyard.toml");
    let out = scrim::exec(
        &scrim_sandbox::GAME,
        &s(&["test", courtyard.to_str().unwrap()]),
    )
    .unwrap();
    assert_eq!(out["ok"], true, "{out}");
    assert_eq!(out["passed"], 1);
    assert_eq!(out["failed"], 0);
}

#[test]
fn inspect_emits_projected_bboxes_and_ir_hash_without_gpu() {
    let root = manifest_dir();
    let tmp = TempDir::new("inspect");
    let courtyard = root.join("scenarios/courtyard.toml");
    let insp_out = tmp.path().join("inspect.json");

    let out = scrim::exec(
        &scrim_sandbox::GAME,
        &s(&[
            "inspect",
            courtyard.to_str().unwrap(),
            "--at",
            "60",
            "--width",
            "640",
            "--height",
            "360",
            "--out",
            insp_out.to_str().unwrap(),
        ]),
    )
    .unwrap();
    assert_eq!(out["ok"], true, "{out}");
    assert_eq!(out["tick"], 60);
    assert!(out["ir_hash"].as_str().unwrap().len() == 16);
    assert!(out["sim_hash"].as_str().unwrap().len() == 16);
    assert!(insp_out.is_file());

    let instances = out["instances"].as_array().unwrap();
    let rover0 = instances
        .iter()
        .find(|i| i["label"] == "rover_0")
        .expect("rover_0 in inspect JSON");
    assert_eq!(rover0["on_screen"], true, "{rover0}");
    assert_eq!(rover0["clipped"], false, "{rover0}");
    let min_y = rover0["world_aabb"]["min"][1].as_f64().unwrap();
    assert!(
        min_y.abs() < 1e-4,
        "rover_0 should sit on y=0.0, got {min_y}"
    );

    // Strict flag validation rejects unknown flags on inspect.
    let err = scrim::exec(
        &scrim_sandbox::GAME,
        &s(&["inspect", courtyard.to_str().unwrap(), "--bogus"]),
    )
    .unwrap_err();
    assert_eq!(err.code, "E-USAGE");
}

#[test]
fn clip_clean_passes_all_visual_checks_and_is_bit_exact_on_repeat() {
    let root = manifest_dir();
    let tmp = TempDir::new("clip_clean");
    let courtyard = root.join("scenarios/courtyard.toml");
    let sheet_a = tmp.path().join("sheet_a.png");
    let sheet_b = tmp.path().join("sheet_b.png");
    let frames_dir = tmp.path().join("frames");
    let inspect_json = tmp.path().join("clip_inspect.json");

    let run_clip = |sheet_path: &Path, with_extras: bool| {
        let mut args = vec![
            "clip".to_string(),
            courtyard.to_str().unwrap().to_string(),
            "--frames".to_string(),
            "4".to_string(),
            "--width".to_string(),
            "320".to_string(),
            "--height".to_string(),
            "180".to_string(),
            "--cols".to_string(),
            "2".to_string(),
            "--backend".to_string(),
            test_backend_flag().to_string(),
            "--out".to_string(),
            sheet_path.to_str().unwrap().to_string(),
            "--check".to_string(),
            "not_blank".to_string(),
            "--check".to_string(),
            "motion".to_string(),
            "--check".to_string(),
            "visible:rover_0:0.5:unclipped".to_string(),
            "--check".to_string(),
            "visible:rover_1:0.25:unclipped".to_string(),
            "--check".to_string(),
            "visible:beacon_pillar:0.5:unclipped".to_string(),
            "--check".to_string(),
            "grounded:rover_0:0.0:0.02".to_string(),
            "--check".to_string(),
            "grounded:rover_1:0.0:0.02".to_string(),
            "--check".to_string(),
            "grounded:beacon_pillar:0.0:0.02".to_string(),
            "--check".to_string(),
            "no_overlap:rover_0:beacon_pillar:0.1".to_string(),
            "--check".to_string(),
            "no_overlap:rover_0:rover_1:0.1".to_string(),
            "--check".to_string(),
            "no_overlap:rover_0:energy_shield:0.1".to_string(),
        ];
        if with_extras {
            args.push("--frames-dir".to_string());
            args.push(frames_dir.to_str().unwrap().to_string());
            args.push("--inspect-out".to_string());
            args.push(inspect_json.to_str().unwrap().to_string());
        }
        scrim::exec(&scrim_sandbox::GAME, &args).unwrap()
    };

    let rep_a = run_clip(&sheet_a, true);
    assert_eq!(rep_a["ok"], true, "{rep_a}");
    assert_eq!(rep_a["frames"].as_array().unwrap().len(), 4);
    assert!(sheet_a.is_file());
    assert!(inspect_json.is_file());
    assert!(frames_dir.join("frame_000_t000000.png").is_file());
    assert!(frames_dir.join("frame_003_t000120.png").is_file());

    // Repeat capture must be pixel-identical on Lavapipe.
    let rep_b = run_clip(&sheet_b, false);
    assert_eq!(rep_b["ok"], true, "{rep_b}");
    assert_eq!(rep_a["sim_hash"], rep_b["sim_hash"]);
    assert_eq!(
        rep_a["contact_sheet"]["pixel_hash"],
        rep_b["contact_sheet"]["pixel_hash"]
    );

    // `img-diff --exact` confirms byte-identical PNGs and `--min-psnr` passes on exact match.
    let diff_ok = scrim::exec(
        &scrim_sandbox::GAME,
        &s(&[
            "img-diff",
            sheet_a.to_str().unwrap(),
            sheet_b.to_str().unwrap(),
            "--exact",
            "--min-psnr",
            "45.0",
        ]),
    )
    .unwrap();
    assert_eq!(diff_ok["ok"], true, "{diff_ok}");
    assert_eq!(diff_ok["exact_match"], true);
    assert_eq!(diff_ok["diff_pixels"], 0);
}

#[test]
fn clip_catches_all_planted_visual_bugs_and_img_diff_reports_regression() {
    let root = manifest_dir();
    let tmp = TempDir::new("clip_bugs");
    let courtyard = root.join("scenarios/courtyard.toml");
    let visual_bugs = root.join("scenarios/visual_bugs.toml");

    // 1. visual_bugs.toml catches both hover (`grounded`) and pillar overlap (`no_overlap`),
    //    AND still writes the contact sheet so an agent can inspect the failure.
    let bug_sheet = tmp.path().join("bugs.png");
    let bug_rep = scrim::exec(
        &scrim_sandbox::GAME,
        &s(&[
            "clip",
            visual_bugs.to_str().unwrap(),
            "--at",
            "0,60",
            "--width",
            "240",
            "--height",
            "135",
            "--backend",
            test_backend_flag(),
            "--out",
            bug_sheet.to_str().unwrap(),
            "--check",
            "grounded:rover_0:0.0:0.05",
            "--check",
            "no_overlap:rover_0:beacon_pillar:0.0",
        ]),
    )
    .unwrap();
    assert_eq!(bug_rep["ok"], false, "{bug_rep}");
    assert_eq!(bug_rep["code"], "E-INVARIANT");
    assert!(
        bug_sheet.is_file(),
        "contact sheet must still be written on check failure"
    );
    let checks = bug_rep["checks"].as_array().unwrap();
    assert_eq!(
        checks[0]["passed"], false,
        "expected grounded to fail: {checks:?}"
    );
    assert_eq!(checks[0]["first_failed_tick"], 0);
    assert!(
        checks[0]["detail"].as_str().unwrap().contains("floating"),
        "expected floating detail: {}",
        checks[0]
    );
    assert_eq!(
        checks[1]["passed"], false,
        "expected no_overlap to fail: {checks:?}"
    );
    assert_eq!(checks[1]["first_failed_tick"], 0);
    assert!(
        checks[1]["detail"].as_str().unwrap().contains("overlap"),
        "expected overlap detail: {}",
        checks[1]
    );

    // 2. Frozen rovers + frozen camera fails `motion` even at peak beacon pulse tick 15 and 320x180 (P1-5).
    let freeze_rep = scrim::exec(
        &scrim_sandbox::GAME,
        &s(&[
            "clip",
            courtyard.to_str().unwrap(),
            "--at",
            "0,15,60",
            "--width",
            "320",
            "--height",
            "180",
            "--backend",
            test_backend_flag(),
            "--set",
            "sandbox_config.rover_freeze=true",
            "--set",
            "sandbox_config.camera_freeze=true",
            "--check",
            "motion",
        ]),
    )
    .unwrap();
    assert_eq!(freeze_rep["ok"], false, "{freeze_rep}");
    assert_eq!(freeze_rep["code"], "E-INVARIANT");

    // 2b. Prefix selector `grounded:rover*:0.0:0.02` passes while bare `grounded:rover:0.0:0.02` (no `*`)
    //     fails loudly with zero-match E-INVARIANT (P1-1).
    let wildcard_ok = scrim::exec(
        &scrim_sandbox::GAME,
        &s(&[
            "clip",
            courtyard.to_str().unwrap(),
            "--at",
            "0",
            "--width",
            "160",
            "--height",
            "90",
            "--backend",
            test_backend_flag(),
            "--check",
            "grounded:rover*:0.0:0.02",
        ]),
    )
    .unwrap();
    assert_eq!(wildcard_ok["ok"], true, "{wildcard_ok}");

    let exact_miss = scrim::exec(
        &scrim_sandbox::GAME,
        &s(&[
            "clip",
            courtyard.to_str().unwrap(),
            "--at",
            "0",
            "--width",
            "160",
            "--height",
            "90",
            "--backend",
            test_backend_flag(),
            "--check",
            "grounded:rover:0.0:0.02",
        ]),
    )
    .unwrap();
    assert_eq!(exact_miss["ok"], false, "{exact_miss}");
    assert_eq!(exact_miss["code"], "E-INVARIANT");
    assert!(
        exact_miss["checks"][0]["detail"]
            .as_str()
            .unwrap()
            .contains("no instance matched"),
        "{exact_miss}"
    );

    // 3. Misaimed camera fails `visible:rover_0`.
    let cam_rep = scrim::exec(
        &scrim_sandbox::GAME,
        &s(&[
            "clip",
            courtyard.to_str().unwrap(),
            "--at",
            "30",
            "--width",
            "160",
            "--height",
            "90",
            "--backend",
            test_backend_flag(),
            "--set",
            "sandbox_config.camera_misaimed=true",
            "--check",
            "visible:rover_0:0.5:unclipped",
        ]),
    )
    .unwrap();
    assert_eq!(cam_rep["ok"], false, "{cam_rep}");
    assert_eq!(cam_rep["code"], "E-INVARIANT");

    // 4. `img-diff` detects difference between clean and buggy renders and writes heatmap.
    let clean_sheet = tmp.path().join("clean.png");
    let clean_rep = scrim::exec(
        &scrim_sandbox::GAME,
        &s(&[
            "clip",
            courtyard.to_str().unwrap(),
            "--at",
            "0,60",
            "--width",
            "240",
            "--height",
            "135",
            "--backend",
            test_backend_flag(),
            "--out",
            clean_sheet.to_str().unwrap(),
        ]),
    )
    .unwrap();
    assert_eq!(clean_rep["ok"], true, "{clean_rep}");

    let heatmap = tmp.path().join("heatmap.png");
    let diff_fail = scrim::exec(
        &scrim_sandbox::GAME,
        &s(&[
            "img-diff",
            clean_sheet.to_str().unwrap(),
            bug_sheet.to_str().unwrap(),
            "--out",
            heatmap.to_str().unwrap(),
            "--amplify",
            "12",
            "--exact",
        ]),
    )
    .unwrap();
    assert_eq!(diff_fail["ok"], false, "{diff_fail}");
    assert_eq!(diff_fail["code"], "E-INVARIANT");
    assert_eq!(diff_fail["exact_match"], false);
    assert!(diff_fail["diff_pixels"].as_u64().unwrap() > 100);
    assert!(heatmap.is_file());
    let hm_img = RenderedImage::read_png(&heatmap).unwrap();
    assert_eq!(hm_img.width(), diff_fail["width"].as_u64().unwrap() as u32);

    // 5. Reject non-increasing `--at` and oversized contact sheet dimensions before GPU work.
    let dup_at = scrim::exec(
        &scrim_sandbox::GAME,
        &s(&["clip", courtyard.to_str().unwrap(), "--at", "10,10"]),
    )
    .unwrap_err();
    assert_eq!(dup_at.code, "E-USAGE");

    let huge_sheet = scrim::exec(
        &scrim_sandbox::GAME,
        &s(&[
            "clip",
            courtyard.to_str().unwrap(),
            "--frames",
            "5",
            "--width",
            "4096",
            "--height",
            "128",
            "--cols",
            "5",
            "--out",
            tmp.path().join("too_wide.png").to_str().unwrap(),
        ]),
    )
    .unwrap_err();
    assert_eq!(huge_sheet.code, "E-RENDER");
}

#[test]
fn bare_scrim_delegates_visual_verbs_via_scenario_and_game_flag() {
    let root = manifest_dir();
    let tmp = TempDir::new("delegate");
    let courtyard = root.join("scenarios/courtyard.toml");
    let game_toml = root.join("game.toml");

    // 1. Bare `scrim inspect <scenario>` auto-discovers `scrim-sandbox` via `game.toml`.
    let mut engine_host = Host::new(&Game::ENGINE);
    let insp = scrim::exec_with(
        &mut engine_host,
        &s(&["inspect", courtyard.to_str().unwrap(), "--at", "30"]),
    )
    .unwrap();
    assert_eq!(insp["ok"], true, "{insp}");
    assert_eq!(insp["tick"], 30);

    // 2. Flag values ending in `.toml` (e.g. `--out something.toml`) do NOT hijack scenario discovery.
    let weird_out = tmp.path().join("not_a_scenario.toml");
    let insp2 = scrim::exec_with(
        &mut engine_host,
        &s(&[
            "inspect",
            "--out",
            weird_out.to_str().unwrap(),
            courtyard.to_str().unwrap(),
            "--at",
            "15",
        ]),
    )
    .unwrap();
    assert_eq!(insp2["ok"], true, "{insp2}");
    assert_eq!(insp2["tick"], 15);
    assert!(weird_out.is_file());

    // 3. Bare `scrim img-diff --game <game.toml> a.png b.png` strips `--game` and delegates cleanly.
    let img = RenderedImage::filled(16, 16, [40, 80, 120, 255]).unwrap();
    let p_a = tmp.path().join("a.png");
    let p_b = tmp.path().join("b.png");
    let dash_a = tmp.path().join("-a.png");
    let dash_b = tmp.path().join("-b.png");
    img.write_png(&p_a).unwrap();
    img.write_png(&p_b).unwrap();
    img.write_png(&dash_a).unwrap();
    img.write_png(&dash_b).unwrap();

    let diff = scrim::exec_with(
        &mut engine_host,
        &s(&[
            "img-diff",
            "--game",
            game_toml.to_str().unwrap(),
            p_a.to_str().unwrap(),
            p_b.to_str().unwrap(),
            "--exact",
        ]),
    )
    .unwrap();
    assert_eq!(diff["ok"], true, "{diff}");
    assert_eq!(diff["exact_match"], true);

    // 3b. Bare `scrim img-diff --game <game.toml> -- -a.png -b.png` forwards `--` cleanly (P1-3).
    let diff_dash = scrim::exec_with(
        &mut engine_host,
        &s(&[
            "img-diff",
            "--game",
            game_toml.to_str().unwrap(),
            "--",
            dash_a.to_str().unwrap(),
            dash_b.to_str().unwrap(),
            "--exact",
        ]),
    );
    // `--exact` after `--` is treated as a 3rd positional arg -> E-USAGE; placing `--exact` before `--` succeeds.
    assert_eq!(diff_dash.unwrap_err().code, "E-USAGE");
    let diff_dash_ok = scrim::exec_with(
        &mut engine_host,
        &s(&[
            "img-diff",
            "--game",
            game_toml.to_str().unwrap(),
            "--exact",
            "--",
            dash_a.to_str().unwrap(),
            dash_b.to_str().unwrap(),
        ]),
    )
    .unwrap();
    assert_eq!(diff_dash_ok["ok"], true, "{diff_dash_ok}");
    assert_eq!(diff_dash_ok["exact_match"], true);

    // 4. Bare `scrim img-diff --game=<game.toml> ...` (equals syntax) works identically,
    //    AND direct `scrim-sandbox img-diff --game <game.toml> ...` works symmetrically
    //    (while failing loudly on a nonexistent `--game` path).
    let diff_eq = scrim::exec_with(
        &mut engine_host,
        &s(&[
            "img-diff",
            &format!("--game={}", game_toml.display()),
            p_a.to_str().unwrap(),
            p_b.to_str().unwrap(),
            "--exact",
        ]),
    )
    .unwrap();
    assert_eq!(diff_eq["ok"], true, "{diff_eq}");
    assert_eq!(diff_eq["exact_match"], true);

    let direct_sym = scrim::exec(
        &scrim_sandbox::GAME,
        &s(&[
            "img-diff",
            "--game",
            game_toml.to_str().unwrap(),
            p_a.to_str().unwrap(),
            p_b.to_str().unwrap(),
            "--exact",
        ]),
    )
    .unwrap();
    assert_eq!(direct_sym["ok"], true, "{direct_sym}");

    let bad_game = scrim::exec(
        &scrim_sandbox::GAME,
        &s(&[
            "img-diff",
            "--game",
            tmp.path().join("missing.toml").to_str().unwrap(),
            p_a.to_str().unwrap(),
            p_b.to_str().unwrap(),
        ]),
    )
    .unwrap_err();
    assert_eq!(bad_game.code, "E-IO");

    // 5. Dogfood #2 discoverability: `scrim help --game` delegates and `describe --game`
    //    exposes top-level `verbs` with `--check` spec docs in `clip`.
    let help_del = scrim::exec_with(
        &mut engine_host,
        &s(&["help", "--game", game_toml.to_str().unwrap()]),
    )
    .unwrap();
    assert_eq!(help_del["ok"], true, "{help_del}");
    let help_verbs = help_del["verbs"].as_array().unwrap();
    let clip_verb = help_verbs
        .iter()
        .find(|v| v["name"] == "clip")
        .expect("clip verb in help --game");
    assert!(
        clip_verb["doc"].as_str().unwrap().contains("no_overlap"),
        "clip doc should document --check grammar: {clip_verb}"
    );
    assert!(
        clip_verb["doc"].as_str().unwrap().contains("trailing `*`"),
        "clip doc should document trailing `*` prefix matching: {clip_verb}"
    );

    let desc_del = scrim::exec_with(
        &mut engine_host,
        &s(&["describe", "--game", game_toml.to_str().unwrap()]),
    )
    .unwrap();
    assert_eq!(desc_del["ok"], true, "{desc_del}");
    assert_eq!(
        desc_del["verbs"].as_array().unwrap().len(),
        3,
        "describe must expose top-level verbs: {desc_del}"
    );

    // 6. `clip` preserves the raw `--check` CLI spec in `checks[].spec`.
    let clip_spec = scrim::exec(
        &scrim_sandbox::GAME,
        &s(&[
            "clip",
            courtyard.to_str().unwrap(),
            "--at",
            "0",
            "--width",
            "160",
            "--height",
            "90",
            "--backend",
            test_backend_flag(),
            "--check",
            "visible:rover_0:0.5:unclipped",
        ]),
    )
    .unwrap();
    assert_eq!(clip_spec["ok"], true, "{clip_spec}");
    assert_eq!(
        clip_spec["checks"][0]["spec"],
        "visible:rover_0:0.5:unclipped"
    );

    // 7. Bare `scrim` delegation negative tests (P1-4, P1-7, P2-2, P2-3).
    let no_runner_game = tmp.path().join("no_runner.toml");
    std::fs::write(&no_runner_game, "name = \"norunner\"\nplugins = []\n").unwrap();

    // Missing runner on `--game` fails with E-RUNNER on both custom verb and `help --game`.
    assert_eq!(
        scrim::exec_with(
            &mut engine_host,
            &s(&["clip", "--game", no_runner_game.to_str().unwrap()])
        )
        .unwrap_err()
        .code,
        "E-RUNNER"
    );
    assert_eq!(
        scrim::exec_with(
            &mut engine_host,
            &s(&["help", "--game", no_runner_game.to_str().unwrap()])
        )
        .unwrap_err()
        .code,
        "E-RUNNER"
    );

    // Duplicate `--game`, empty `--game=`, unknown leading-dash flag, and unroutable verb fail with E-USAGE.
    let g = game_toml.to_str().unwrap();
    for bad in [
        vec!["clip", "--game", g, "--game", g],
        vec!["clip", "--game="],
        vec!["--not-a-verb"],
        vec!["nonexistent_verb_no_target"],
    ] {
        let err = scrim::exec_with(&mut engine_host, &s(&bad)).unwrap_err();
        assert_eq!(err.code, "E-USAGE", "for {bad:?}: {err}");
    }

    // Symlinked scenario and symlinked game.toml rejected with E-SCENARIO (P1-4).
    #[cfg(unix)]
    {
        let sc_link = tmp.path().join("link_scenario.toml");
        let gm_link = tmp.path().join("link_game.toml");
        std::os::unix::fs::symlink(&courtyard, &sc_link).unwrap();
        std::os::unix::fs::symlink(&game_toml, &gm_link).unwrap();

        assert_eq!(
            scrim::load_scenario(&sc_link).unwrap_err().code,
            "E-SCENARIO"
        );
        assert_eq!(
            scrim::exec_with(
                &mut engine_host,
                &s(&["inspect", sc_link.to_str().unwrap()])
            )
            .unwrap_err()
            .code,
            "E-SCENARIO"
        );
        assert_eq!(
            scrim::exec_with(
                &mut engine_host,
                &s(&["clip", "--game", gm_link.to_str().unwrap()])
            )
            .unwrap_err()
            .code,
            "E-SCENARIO"
        );
    }
}
