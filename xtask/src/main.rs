#![forbid(unsafe_code)]

mod hash;
mod ip_check;

use std::collections::BTreeSet;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};
use std::sync::atomic::{AtomicU64, Ordering};

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

fn workspace_root() -> Result<PathBuf, String> {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .map(Path::to_path_buf)
        .ok_or_else(|| "could not resolve workspace root from CARGO_MANIFEST_DIR".to_string())
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    match run(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(msg) => {
            eprintln!("error: {msg}");
            ExitCode::FAILURE
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
enum Action {
    Help,
    WasmCheck,
    Verify {
        denylist: Option<PathBuf>,
    },
    IpCheck {
        root: Option<PathBuf>,
        denylist: Option<PathBuf>,
    },
    Hash {
        out: Option<PathBuf>,
    },
    HashDiff {
        left: PathBuf,
        right: PathBuf,
    },
}

fn parse_action(args: &[String]) -> Result<Action, String> {
    let Some((cmd, rest)) = args.split_first() else {
        return Err(
            "missing subcommand (expected `verify`, `wasm-check`, `ip-check`, `hash`, `hash-diff`, or `help`)"
                .to_string(),
        );
    };

    if matches!(cmd.as_str(), "help" | "--help" | "-h") {
        if !rest.is_empty() {
            return Err("usage: cargo xtask help".to_string());
        }
        return Ok(Action::Help);
    }

    let help_requested = rest.iter().any(|a| a == "--help" || a == "-h");

    match cmd.as_str() {
        "wasm-check" if help_requested => Ok(Action::Help),
        "wasm-check" if rest.is_empty() => Ok(Action::WasmCheck),
        "wasm-check" => Err("usage: cargo xtask wasm-check".to_string()),
        "verify" => {
            if help_requested {
                Ok(Action::Help)
            } else {
                parse_verify_args(rest)
            }
        }
        "ip-check" => {
            if help_requested {
                Ok(Action::Help)
            } else {
                parse_ip_check_args(rest)
            }
        }
        "hash" => {
            if help_requested {
                Ok(Action::Help)
            } else {
                parse_hash_args(rest)
            }
        }
        "hash-diff" => {
            if help_requested {
                return Ok(Action::Help);
            }
            let [a, b] = rest else {
                return Err("usage: cargo xtask hash-diff <file_a> <file_b>".to_string());
            };
            if a.is_empty() || b.is_empty() {
                return Err("hash-diff file paths must not be empty".to_string());
            }
            Ok(Action::HashDiff {
                left: PathBuf::from(a),
                right: PathBuf::from(b),
            })
        }
        other => Err(format!("unknown xtask subcommand `{other}`")),
    }
}

fn parse_verify_args(args: &[String]) -> Result<Action, String> {
    let mut denylist = None;
    let mut i = 0;
    while i < args.len() {
        if let Some(val) = args[i].strip_prefix("--denylist=") {
            set_nonempty_opt(&mut denylist, val, "--denylist")?;
            i += 1;
        } else if args[i] == "--denylist" {
            let val = args
                .get(i + 1)
                .ok_or_else(|| "missing value after `--denylist`".to_string())?;
            set_nonempty_opt(&mut denylist, val, "--denylist")?;
            i += 2;
        } else {
            return Err(format!(
                "unexpected argument `{}` for `verify` (usage: cargo xtask verify [--denylist <path>])",
                args[i]
            ));
        }
    }
    Ok(Action::Verify { denylist })
}

fn parse_ip_check_args(args: &[String]) -> Result<Action, String> {
    let mut root = None;
    let mut denylist = None;
    let mut i = 0;
    while i < args.len() {
        if let Some(val) = args[i].strip_prefix("--root=") {
            set_nonempty_opt(&mut root, val, "--root")?;
            i += 1;
        } else if args[i] == "--root" {
            let val = args
                .get(i + 1)
                .ok_or_else(|| "missing value after `--root`".to_string())?;
            set_nonempty_opt(&mut root, val, "--root")?;
            i += 2;
        } else if let Some(val) = args[i].strip_prefix("--denylist=") {
            set_nonempty_opt(&mut denylist, val, "--denylist")?;
            i += 1;
        } else if args[i] == "--denylist" {
            let val = args
                .get(i + 1)
                .ok_or_else(|| "missing value after `--denylist`".to_string())?;
            set_nonempty_opt(&mut denylist, val, "--denylist")?;
            i += 2;
        } else {
            return Err(format!(
                "unexpected argument `{}` for `ip-check` (usage: cargo xtask ip-check [--root <dir>] [--denylist <path>])",
                args[i]
            ));
        }
    }
    Ok(Action::IpCheck { root, denylist })
}

fn parse_hash_args(args: &[String]) -> Result<Action, String> {
    let mut out = None;
    let mut i = 0;
    while i < args.len() {
        if let Some(val) = args[i].strip_prefix("--out=") {
            set_nonempty_opt(&mut out, val, "--out")?;
            i += 1;
        } else if args[i] == "--out" {
            let val = args
                .get(i + 1)
                .ok_or_else(|| "missing value after `--out`".to_string())?;
            set_nonempty_opt(&mut out, val, "--out")?;
            i += 2;
        } else {
            return Err(format!(
                "unexpected argument `{}` for `hash` (usage: cargo xtask hash [--out <path>])",
                args[i]
            ));
        }
    }
    Ok(Action::Hash { out })
}

fn set_nonempty_opt(slot: &mut Option<PathBuf>, val: &str, flag: &str) -> Result<(), String> {
    if slot.is_some() {
        return Err(format!("duplicate `{flag}` argument"));
    }
    if val.is_empty() {
        return Err(format!("`{flag}` value must not be empty"));
    }
    *slot = Some(PathBuf::from(val));
    Ok(())
}

fn run(args: &[String]) -> Result<(), String> {
    let action = match parse_action(args) {
        Ok(a) => a,
        Err(msg) => {
            print_usage();
            return Err(msg);
        }
    };

    match action {
        Action::Help => {
            print_usage();
            Ok(())
        }
        Action::WasmCheck => cmd_wasm_check(),
        Action::Verify { denylist } => cmd_verify(denylist.as_deref()),
        Action::IpCheck { root, denylist } => cmd_ip_check(root.as_deref(), denylist.as_deref()),
        Action::Hash { out } => cmd_hash(out.as_deref()),
        Action::HashDiff { left, right } => cmd_hash_diff(&left, &right),
    }
}

fn print_usage() {
    eprintln!(
        "Usage: cargo xtask <command> [args]\n\n\
         Commands:\n  \
           verify [--denylist <path>]                     Run ip-check, fmt, clippy, doc, test, isolated feature checks, and determinism self-check\n  \
           wasm-check                                     Clippy-lint all workspace wasm32-clean crates and run scrim-core clockless tick/replay under Node.js\n  \
           ip-check [--root <dir>] [--denylist <path>]    Scan repository for clean-room / denylist violations\n  \
           hash [--out <path>]                            Emit canonical cross-arch determinism hashes as JSON\n  \
           hash-diff <a> <b>                              Verify two canonical hash JSON files match bit-for-bit\n  \
           help | --help | -h                             Show this usage message"
    );
}

fn resolve_denylist(explicit: Option<&Path>) -> Result<Option<PathBuf>, String> {
    if let Some(p) = explicit {
        return Ok(Some(p.to_path_buf()));
    }
    match env::var_os("SCRIM_IP_DENYLIST") {
        Some(v) if v.is_empty() => {
            Err("E-IP-CHECK: SCRIM_IP_DENYLIST is set but empty".to_string())
        }
        Some(v) => Ok(Some(PathBuf::from(v))),
        None => Ok(None),
    }
}

fn cmd_ip_check(root: Option<&Path>, denylist: Option<&Path>) -> Result<(), String> {
    let root = match root {
        Some(r) => r.to_path_buf(),
        None => workspace_root()?,
    };
    let denylist = resolve_denylist(denylist)?;

    let report = ip_check::scan_workspace(&root, denylist.as_deref())?;
    if !report.violations.is_empty() {
        let mut msg = format!(
            "E-IP-CHECK: found {} violation(s) across {} scanned file(s):\n",
            report.violations.len(),
            report.files_scanned
        );
        for v in &report.violations {
            msg.push_str(&format!("  {v}\n"));
        }
        return Err(msg.trim_end().to_string());
    }

    eprintln!(
        "[xtask ip-check] OK ({} text files scanned, {} binary skipped)",
        report.files_scanned, report.binary_files_skipped
    );
    Ok(())
}

fn write_file_atomic(path: &Path, content: &str) -> Result<(), String> {
    let parent = match path.parent() {
        Some(p) if !p.as_os_str().is_empty() => {
            fs::create_dir_all(p)
                .map_err(|e| format!("failed to create directory `{}`: {e}", p.display()))?;
            p
        }
        _ => Path::new("."),
    };
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let file_name = path
        .file_name()
        .and_then(|s| s.to_str())
        .ok_or_else(|| format!("invalid output file path `{}`", path.display()))?;
    let tmp_path = parent.join(format!(".{file_name}.tmp.{}.{seq}", std::process::id()));
    if let Err(e) = fs::write(&tmp_path, content) {
        let _ = fs::remove_file(&tmp_path);
        return Err(format!(
            "failed to write temp file `{}`: {e}",
            tmp_path.display()
        ));
    }
    if let Err(e) = fs::rename(&tmp_path, path) {
        let _ = fs::remove_file(&tmp_path);
        return Err(format!("failed to commit `{}`: {e}", path.display()));
    }
    Ok(())
}

fn cmd_hash(out_path: Option<&Path>) -> Result<(), String> {
    let report = hash::run_suite()?;
    let json = report.to_canonical_json();

    eprintln!(
        "[xtask hash] arch={} os={} cases={} aggregate={:016x}",
        env::consts::ARCH,
        env::consts::OS,
        report.cases.len(),
        report.aggregate_hash
    );

    if let Some(path) = out_path {
        write_file_atomic(path, &json)?;
    } else {
        print!("{json}");
    }
    Ok(())
}

fn cmd_hash_diff(left: &Path, right: &Path) -> Result<(), String> {
    let matched = hash::diff_files(left, right)?;
    eprintln!(
        "[xtask hash-diff] OK ({} cases identical, aggregate={:016x})",
        matched.cases.len(),
        matched.aggregate_hash
    );
    Ok(())
}

/// Workspace crates guaranteed `wasm32-unknown-unknown`-clean under default features
/// (all 8 Tier-1 pure simulation crates plus CPU-only Tier-2 `scrim-render-ir`).
const WASM32_CLEAN_CRATES: &[&str] = &[
    "scrim-math",
    "scrim-core",
    "scrim-physics",
    "scrim-nav",
    "scrim-anim",
    "scrim-stream",
    "scrim-audio",
    "scrim-ui",
    "scrim-render-ir",
];

/// Workspace Tier-3 crates guaranteed `wasm32-unknown-unknown`-clean with opt-in features enabled.
const WASM32_FEATURE_CRATES: &[(&str, &str)] = &[("scrim-gltf", "jpeg"), ("scrim-kit", "full")];

/// Workspace members intentionally excluded from `wasm32-unknown-unknown` gating (native-only hosts/tools).
const NATIVE_ONLY_MEMBERS: &[&str] = &[
    "crates/scrim",
    "crates/scrim-render",
    "examples/sandbox",
    "xtask",
];

fn validate_crate_package_name(name: &str, context: &str) -> Result<(), String> {
    let valid = !name.is_empty()
        && !name.starts_with('-')
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_');
    if !valid {
        return Err(format!("invalid crate package name `{name}` in {context}"));
    }
    Ok(())
}

fn validate_feature_list(features: &str, context: &str) -> Result<(), String> {
    if features.trim_matches([' ', '\t']).is_empty() {
        return Err(format!("empty --features value in {context}"));
    }
    let mut saw_token = false;
    for part in features.split(',') {
        let part = part.trim_matches([' ', '\t']);
        if part.is_empty() {
            return Err(format!(
                "empty feature token in `--features {features}` ({context})"
            ));
        }
        for token in part.split_ascii_whitespace() {
            if token.starts_with('-')
                || !token
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'/' | b':'))
            {
                return Err(format!(
                    "invalid feature token `{token}` in `--features {features}` ({context})"
                ));
            }
            saw_token = true;
        }
    }
    if !saw_token {
        return Err(format!("empty --features value in {context}"));
    }
    Ok(())
}

fn validate_member_path(member_path: &str, context: &str) -> Result<(), String> {
    if member_path.is_empty()
        || member_path.starts_with('-')
        || member_path.starts_with('/')
        || member_path.contains('\\')
        || member_path.chars().any(char::is_whitespace)
        || member_path
            .split('/')
            .any(|seg| seg.is_empty() || seg == "." || seg == "..")
    {
        return Err(format!(
            "invalid workspace member path `{member_path}` in {context}"
        ));
    }
    Ok(())
}

fn wasm_clippy_args<'a>(
    crates: &[&'a str],
    features: Option<&'a str>,
) -> Result<Vec<&'a str>, String> {
    if crates.is_empty() {
        return Err("wasm_clippy_args requires at least one workspace crate".to_string());
    }
    for &crate_name in crates {
        validate_crate_package_name(crate_name, "wasm_clippy_args")?;
    }
    if let Some(feat) = features {
        validate_feature_list(feat, "wasm_clippy_args")?;
    }
    let mut args = vec!["clippy", "--locked", "--target", "wasm32-unknown-unknown"];
    for &crate_name in crates {
        args.push("-p");
        args.push(crate_name);
    }
    if let Some(feat) = features {
        args.push("--features");
        args.push(feat);
    }
    args.push("--");
    args.push("-D");
    args.push("warnings");
    Ok(args)
}

fn parse_workspace_members(manifest: &str) -> Result<BTreeSet<String>, String> {
    let manifest = manifest.strip_prefix('\u{feff}').unwrap_or(manifest);
    let doc: toml::Table = manifest
        .parse()
        .map_err(|e| format!("failed to parse workspace Cargo.toml: {e}"))?;
    let workspace = doc
        .get("workspace")
        .and_then(toml::Value::as_table)
        .ok_or_else(|| "missing `[workspace]` table in Cargo.toml".to_string())?;
    let members_arr = workspace
        .get("members")
        .and_then(toml::Value::as_array)
        .ok_or_else(|| "missing `[workspace].members` array in Cargo.toml".to_string())?;
    if members_arr.is_empty() {
        return Err("`[workspace].members` is empty".to_string());
    }

    let mut members = BTreeSet::new();
    for entry in members_arr {
        let Some(path) = entry.as_str() else {
            return Err("non-string entry in `[workspace].members`".to_string());
        };
        if path.is_empty() {
            return Err("empty entry in `[workspace].members`".to_string());
        }
        if !members.insert(path.to_string()) {
            return Err(format!("duplicate entry `{path}` in `[workspace].members`"));
        }
    }
    Ok(members)
}

fn parse_package_name(manifest: &str) -> Result<String, String> {
    let manifest = manifest.strip_prefix('\u{feff}').unwrap_or(manifest);
    let doc: toml::Table = manifest
        .parse()
        .map_err(|e| format!("failed to parse member Cargo.toml: {e}"))?;
    let name = doc
        .get("package")
        .and_then(toml::Value::as_table)
        .and_then(|pkg| pkg.get("name"))
        .and_then(toml::Value::as_str)
        .ok_or_else(|| "missing `[package].name` in member Cargo.toml".to_string())?;
    validate_crate_package_name(name, "[package].name")?;
    Ok(name.to_string())
}

fn check_wasm_crate_coverage(
    manifest: &str,
    clean: &[&str],
    featured: &[(&str, &str)],
    native_only: &[&str],
) -> Result<(), String> {
    let members = parse_workspace_members(manifest)?;
    let mut classified = BTreeSet::new();

    for &name in clean {
        validate_crate_package_name(name, "WASM32_CLEAN_CRATES")?;
        let member_path = format!("crates/{name}");
        if !classified.insert(member_path.clone()) {
            return Err(format!(
                "duplicate wasm32 classification for workspace member `{member_path}`"
            ));
        }
    }
    for &(name, feat) in featured {
        validate_crate_package_name(name, "WASM32_FEATURE_CRATES")?;
        validate_feature_list(feat, &format!("WASM32_FEATURE_CRATES ({name})"))?;
        let member_path = format!("crates/{name}");
        if !classified.insert(member_path.clone()) {
            return Err(format!(
                "duplicate or overlapping wasm32 classification for workspace member `{member_path}`"
            ));
        }
    }
    for &member_path in native_only {
        validate_member_path(member_path, "NATIVE_ONLY_MEMBERS")?;
        if !classified.insert(member_path.to_string()) {
            return Err(format!(
                "duplicate or overlapping native-only classification for workspace member `{member_path}`"
            ));
        }
    }

    let ungated: Vec<&str> = members
        .difference(&classified)
        .map(String::as_str)
        .collect();
    if !ungated.is_empty() {
        return Err(format!(
            "workspace members missing wasm32 classification in xtask: {} \
             (add each to WASM32_CLEAN_CRATES, WASM32_FEATURE_CRATES, or NATIVE_ONLY_MEMBERS)",
            ungated.join(", ")
        ));
    }

    let stale: Vec<&str> = classified
        .difference(&members)
        .map(String::as_str)
        .collect();
    if !stale.is_empty() {
        return Err(format!(
            "xtask wasm32 classification lists non-members not in [workspace].members: {}",
            stale.join(", ")
        ));
    }

    Ok(())
}

fn verify_workspace_wasm_coverage(root: &Path) -> Result<(), String> {
    let manifest_path = root.join("Cargo.toml");
    let manifest = fs::read_to_string(&manifest_path)
        .map_err(|e| format!("failed to read `{}`: {e}", manifest_path.display()))?;
    check_wasm_crate_coverage(
        &manifest,
        WASM32_CLEAN_CRATES,
        WASM32_FEATURE_CRATES,
        NATIVE_ONLY_MEMBERS,
    )?;

    for &name in WASM32_CLEAN_CRATES
        .iter()
        .chain(WASM32_FEATURE_CRATES.iter().map(|(n, _)| n))
    {
        let member_manifest_path = root.join("crates").join(name).join("Cargo.toml");
        let member_manifest = fs::read_to_string(&member_manifest_path)
            .map_err(|e| format!("failed to read `{}`: {e}", member_manifest_path.display()))?;
        let pkg_name = parse_package_name(&member_manifest)?;
        if pkg_name != name {
            return Err(format!(
                "workspace member `crates/{name}` declares `[package].name = \"{pkg_name}\"`, \
                 which does not match xtask wasm32 crate `{name}`"
            ));
        }
    }

    for &member_path in NATIVE_ONLY_MEMBERS {
        let member_manifest_path = root.join(member_path).join("Cargo.toml");
        let member_manifest = fs::read_to_string(&member_manifest_path)
            .map_err(|e| format!("failed to read `{}`: {e}", member_manifest_path.display()))?;
        let _ = parse_package_name(&member_manifest)?;
    }

    Ok(())
}

fn cmd_wasm_check() -> Result<(), String> {
    let root = workspace_root()?;
    verify_workspace_wasm_coverage(&root)?;

    let core_lint = wasm_clippy_args(WASM32_CLEAN_CRATES, None)?;
    run_cargo_labeled("wasm-check", &root, &core_lint, &[])?;
    for &(crate_name, feat) in WASM32_FEATURE_CRATES {
        let feat_lint = wasm_clippy_args(&[crate_name], Some(feat))?;
        run_cargo_labeled("wasm-check", &root, &feat_lint, &[])?;
    }

    let target = [
        "--locked",
        "-p",
        "scrim-core",
        "--example",
        "clockless_tick",
        "--target",
        "wasm32-unknown-unknown",
    ];
    let lint = [&["clippy"][..], &target, &["--", "-D", "warnings"]].concat();
    run_cargo_labeled("wasm-check", &root, &lint, &[])?;
    // Cargo supplies the executable path, including for custom target directories.
    let args = [&["run"][..], &target].concat();
    run_cargo_labeled(
        "wasm-check",
        &root,
        &args,
        &[(
            "CARGO_TARGET_WASM32_UNKNOWN_UNKNOWN_RUNNER",
            "node scripts/check-clockless.cjs",
        )],
    )
}

fn cmd_verify(denylist: Option<&Path>) -> Result<(), String> {
    let root = workspace_root()?;
    cmd_ip_check(Some(&root), denylist)?;

    run_cargo(&root, &["fmt", "--all", "--", "--check"])?;
    run_cargo(
        &root,
        &[
            "clippy",
            "--workspace",
            "--all-targets",
            "--locked",
            "--",
            "-D",
            "warnings",
        ],
    )?;
    let (doc_env_key, doc_env_val) = resolve_rustdoc_env(
        env::var_os("CARGO_ENCODED_RUSTDOCFLAGS"),
        env::var_os("RUSTDOCFLAGS"),
    )?;
    run_cargo_with_env(
        &root,
        &["doc", "--workspace", "--no-deps", "--locked"],
        &[(doc_env_key, doc_env_val.as_str())],
    )?;
    run_cargo(&root, &["test", "--workspace", "--locked"])?;
    // Because `xtask` enables `scrim-gltf/jpeg` for golden hash parity, workspace feature
    // unification turns `jpeg` on during `--workspace` runs; verify PNG-only `scrim-gltf`
    // explicitly so `#[cfg(not(feature = "jpeg"))]` code and tests never regress silently.
    run_cargo(
        &root,
        &[
            "clippy",
            "-p",
            "scrim-gltf",
            "--no-default-features",
            "--features",
            "render",
            "--all-targets",
            "--locked",
            "--",
            "-D",
            "warnings",
        ],
    )?;
    run_cargo(
        &root,
        &[
            "test",
            "-p",
            "scrim-gltf",
            "--no-default-features",
            "--features",
            "render",
            "--locked",
        ],
    )?;
    // Because `xtask` enables `scrim-kit/full` for golden hash parity, workspace feature
    // unification turns every `scrim-kit` feature on during `--workspace` runs; verify each
    // isolated feature subset explicitly so independent Tier-3 consumers never pull extra deps
    // or hit cfg-gate compile/doc regressions.
    run_cargo(
        &root,
        &[
            "clippy",
            "-p",
            "scrim-kit",
            "--no-default-features",
            "--all-targets",
            "--locked",
            "--",
            "-D",
            "warnings",
        ],
    )?;
    run_cargo_with_env(
        &root,
        &[
            "doc",
            "-p",
            "scrim-kit",
            "--no-default-features",
            "--no-deps",
            "--locked",
        ],
        &[(doc_env_key, doc_env_val.as_str())],
    )?;
    for feat in [
        "qa",
        "physics-handoff",
        "rig-helpers",
        "surface-presets",
        "surface-authoring",
    ] {
        run_cargo(
            &root,
            &[
                "clippy",
                "-p",
                "scrim-kit",
                "--no-default-features",
                "--features",
                feat,
                "--all-targets",
                "--locked",
                "--",
                "-D",
                "warnings",
            ],
        )?;
    }
    for feat in ["surface-presets", "surface-authoring"] {
        run_cargo(
            &root,
            &[
                "test",
                "-p",
                "scrim-kit",
                "--no-default-features",
                "--features",
                feat,
                "--locked",
            ],
        )?;
    }

    let first = hash::run_suite()?;
    let second = hash::run_suite()?;
    hash::diff_reports(&first, &second)?;

    eprintln!(
        "[xtask verify] ALL GATES PASSED (arch={} aggregate={:016x})",
        env::consts::ARCH,
        first.aggregate_hash
    );
    Ok(())
}

/// Resolves the winning Cargo rustdoc environment variable while enforcing `-D warnings`.
///
/// Cargo gives `CARGO_ENCODED_RUSTDOCFLAGS` (delimited by ASCII `0x1f`) strict
/// precedence over `RUSTDOCFLAGS`, so appending `-D warnings` to `RUSTDOCFLAGS`
/// alone would be silently ignored whenever `CARGO_ENCODED_RUSTDOCFLAGS` is set.
fn resolve_rustdoc_env(
    encoded: Option<std::ffi::OsString>,
    raw: Option<std::ffi::OsString>,
) -> Result<(&'static str, String), String> {
    if let Some(enc_os) = encoded {
        let enc = enc_os.into_string().map_err(|_| {
            "CARGO_ENCODED_RUSTDOCFLAGS contains non-UTF-8 bytes; cannot safely enforce `-D warnings`"
                .to_string()
        })?;
        let updated = if enc.is_empty() || enc == "-D\x1fwarnings" {
            "-D\x1fwarnings".to_string()
        } else {
            format!("{enc}\x1f-D\x1fwarnings")
        };
        return Ok(("CARGO_ENCODED_RUSTDOCFLAGS", updated));
    }
    match raw {
        Some(raw_os) => {
            let existing = raw_os.into_string().map_err(|_| {
                "RUSTDOCFLAGS contains non-UTF-8 bytes; cannot safely enforce `-D warnings`"
                    .to_string()
            })?;
            let trimmed = existing.trim();
            let updated = if trimmed.is_empty() || trimmed == "-D warnings" {
                "-D warnings".to_string()
            } else {
                format!("{trimmed} -D warnings")
            };
            Ok(("RUSTDOCFLAGS", updated))
        }
        None => Ok(("RUSTDOCFLAGS", "-D warnings".to_string())),
    }
}

fn run_cargo(root: &Path, args: &[&str]) -> Result<(), String> {
    run_cargo_with_env(root, args, &[])
}

fn run_cargo_with_env(root: &Path, args: &[&str], envs: &[(&str, &str)]) -> Result<(), String> {
    run_cargo_labeled("verify", root, args, envs)
}

fn run_cargo_labeled(
    label: &str,
    root: &Path,
    args: &[&str],
    envs: &[(&str, &str)],
) -> Result<(), String> {
    let cargo = env::var_os("CARGO").unwrap_or_else(|| "cargo".into());
    if envs.is_empty() {
        eprintln!("[xtask {label}] running: cargo {}", args.join(" "));
    } else {
        let env_desc: Vec<String> = envs.iter().map(|(k, v)| format!("{k}={v:?}")).collect();
        eprintln!(
            "[xtask {label}] running: {} cargo {}",
            env_desc.join(" "),
            args.join(" ")
        );
    }
    let mut cmd = Command::new(cargo);
    cmd.args(args).current_dir(root);
    for (k, v) in envs {
        cmd.env(k, v);
    }
    let status = cmd
        .status()
        .map_err(|e| format!("failed to spawn cargo {}: {e}", args.join(" ")))?;
    if !status.success() {
        return Err(format!(
            "command `cargo {}` failed with status {status}",
            args.join(" ")
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn s(items: &[&str]) -> Vec<String> {
        items.iter().map(|x| (*x).to_string()).collect()
    }

    #[test]
    fn parses_all_subcommands_and_flags() {
        assert_eq!(
            parse_action(&s(&["wasm-check"])).unwrap(),
            Action::WasmCheck
        );
        assert_eq!(
            parse_action(&s(&["wasm-check", "-h"])).unwrap(),
            Action::Help
        );
        assert!(parse_action(&s(&["wasm-check", "--bad"])).is_err());
        assert_eq!(parse_action(&s(&["help"])).unwrap(), Action::Help);
        assert_eq!(parse_action(&s(&["--help"])).unwrap(), Action::Help);
        assert_eq!(parse_action(&s(&["-h"])).unwrap(), Action::Help);
        assert_eq!(parse_action(&s(&["hash", "--help"])).unwrap(), Action::Help);
        assert_eq!(
            parse_action(&s(&["verify"])).unwrap(),
            Action::Verify { denylist: None }
        );
        assert_eq!(
            parse_action(&s(&["verify", "--denylist=foo.txt"])).unwrap(),
            Action::Verify {
                denylist: Some(PathBuf::from("foo.txt"))
            }
        );
        assert_eq!(
            parse_action(&s(&[
                "ip-check",
                "--root",
                "/tmp/a",
                "--denylist",
                "/tmp/b"
            ]))
            .unwrap(),
            Action::IpCheck {
                root: Some(PathBuf::from("/tmp/a")),
                denylist: Some(PathBuf::from("/tmp/b")),
            }
        );
        assert_eq!(
            parse_action(&s(&["hash", "--out=out.json"])).unwrap(),
            Action::Hash {
                out: Some(PathBuf::from("out.json"))
            }
        );
        assert_eq!(
            parse_action(&s(&["hash-diff", "a.json", "b.json"])).unwrap(),
            Action::HashDiff {
                left: PathBuf::from("a.json"),
                right: PathBuf::from("b.json"),
            }
        );
    }

    #[test]
    fn rejects_invalid_cli_arguments() {
        assert!(parse_action(&s(&[])).is_err());
        assert!(parse_action(&s(&["unknown"])).is_err());
        assert!(parse_action(&s(&["unknown", "--help"])).is_err());
        assert!(parse_action(&s(&["help", "extra"])).is_err());
        assert!(parse_action(&s(&["verify", "--bad"])).is_err());
        assert!(parse_action(&s(&["hash", "--out", ""])).is_err());
        assert!(parse_action(&s(&["hash", "--out="])).is_err());
        assert!(parse_action(&s(&["hash", "--out"])).is_err());
        assert!(parse_action(&s(&["hash", "--out", "a", "--out", "b"])).is_err());
        assert!(parse_action(&s(&["ip-check", "--root", ""])).is_err());
        assert!(parse_action(&s(&["hash-diff", "only_one"])).is_err());
        assert!(parse_action(&s(&["hash-diff", "", "b.json"])).is_err());
    }

    #[test]
    fn write_file_atomic_fails_cleanly_on_directory_target() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir =
            std::env::temp_dir().join(format!("scrim-xtask-atomic-{}-{nanos}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        let target_dir = dir.join("existing_dir");
        fs::create_dir(&target_dir).unwrap();

        assert!(write_file_atomic(&target_dir, "payload").is_err());
        // Ensure no stray temp files were left behind in parent directory.
        let leftovers: Vec<_> = fs::read_dir(&dir)
            .unwrap()
            .map(|e| e.unwrap().file_name())
            .collect();
        assert_eq!(leftovers.len(), 1);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn standalone_examples_use_the_workspace_math_bans() {
        let root = workspace_root().expect("workspace root");
        let policy = fs::read(root.join("clippy.toml")).unwrap();
        for path in [
            "crates/scrim-platform/clippy.toml",
            "examples/outside/clippy.toml",
            "examples/web-three/wasm/clippy.toml",
        ] {
            assert!(
                fs::read(root.join(path)).unwrap() == policy,
                "copy the workspace clippy.toml to {path} before updating the PR"
            );
        }
    }

    #[test]
    fn clippy_disallowed_methods_blocks_banned_math_calls() {
        let root = workspace_root().expect("workspace root");
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "scrim-xtask-clippy-gate-{}-{}",
            std::process::id(),
            nanos
        ));

        struct Cleanup(PathBuf);
        impl Drop for Cleanup {
            fn drop(&mut self) {
                let _ = fs::remove_dir_all(&self.0);
            }
        }
        let _guard = Cleanup(dir.clone());

        fs::create_dir_all(dir.join("src")).unwrap();
        fs::copy(root.join("clippy.toml"), dir.join("clippy.toml")).unwrap();
        fs::copy(root.join("Cargo.lock"), dir.join("Cargo.lock")).unwrap();

        let math_path = root.join("crates/scrim-math");
        let math_path_toml =
            serde_json::to_string(&math_path.display().to_string()).expect("encode path");
        let manifest = format!(
            "[package]\nname = \"clippy-gate-probe\"\nversion = \"0.0.1\"\nedition = \"2024\"\n\n[dependencies]\nscrim-math = {{ path = {math_path_toml} }}\n"
        );
        fs::write(dir.join("Cargo.toml"), manifest).unwrap();
        fs::write(
            dir.join("src/lib.rs"),
            r#"
use scrim_math::glam::{DQuat, DVec3, Mat3A, Mat4, Quat, Vec3, Vec3A, Vec4};

pub fn probe(a: f32, b: f64, q: Quat, v3: Vec3, v3a: Vec3A, v4: Vec4, m3a: Mat3A, m4: Mat4) -> f32 {
    let s1 = a.sin();
    let s2 = a.min(1.0);
    let s3 = b.mul_add(2.0, 1.0) as f32;
    let s4 = q.dot(q);
    let s5 = q.mul_vec3(v3).x;
    let s6 = v4.lerp_monotonic(v4, 0.5).x;
    let s7 = v3a.cross(v3a).x;
    let s8 = m3a.inverse().x_axis.x;
    let s9 = m4.inverse().x_axis.x;
    let s10 = v3.rotate_y(0.5).x;
    let wide = DVec3::X;
    let _ = DQuat::from_rotation_y(b).slerp(DQuat::IDENTITY, b);
    let _ = wide.mul_add(wide, wide).max(wide).angle_between(wide);
    let _ = wide.extend(b).mul_add(wide.extend(b), wide.extend(b));
    s1 + s2 + s3 + s4 + s5 + s6 + s7 + s8 + s9 + s10
}
"#,
        )
        .unwrap();

        let cargo = env::var_os("CARGO").unwrap_or_else(|| "cargo".into());
        let output = Command::new(cargo)
            .current_dir(&dir)
            .args([
                "clippy",
                "--offline",
                "--target-dir",
                &dir.join("target").to_string_lossy(),
                "--",
                "-D",
                "clippy::disallowed_methods",
            ])
            .output()
            .expect("spawn cargo clippy");

        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            !output.status.success(),
            "expected clippy::disallowed_methods to reject banned calls, stderr:\n{stderr}"
        );
        for expected in [
            "use of a disallowed method `f32::sin`",
            "use of a disallowed method `f32::min`",
            "use of a disallowed method `f64::mul_add`",
            "use of a disallowed method `glam::Quat::dot`",
            "use of a disallowed method `glam::Quat::mul_vec3`",
            "use of a disallowed method `glam::Vec4::lerp_monotonic`",
            "use of a disallowed method `glam::Vec3A::cross`",
            "use of a disallowed method `glam::Mat3A::inverse`",
            "use of a disallowed method `glam::Mat4::inverse`",
            "use of a disallowed method `glam::Vec3::rotate_y`",
            "use of a disallowed method `glam::DQuat::from_rotation_y`",
            "use of a disallowed method `glam::DQuat::slerp`",
            "use of a disallowed method `glam::DVec3::mul_add`",
            "use of a disallowed method `glam::DVec3::max`",
            "use of a disallowed method `glam::DVec3::angle_between`",
            "use of a disallowed method `glam::DVec4::mul_add`",
        ] {
            assert!(
                stderr.contains(expected),
                "missing expected clippy diagnostic `{expected}` in stderr:\n{stderr}"
            );
        }
    }

    #[test]
    fn resolve_rustdoc_env_handles_raw_encoded_and_invalid_values() {
        use std::ffi::OsString;

        assert_eq!(
            resolve_rustdoc_env(None, None).unwrap(),
            ("RUSTDOCFLAGS", "-D warnings".to_string())
        );
        assert_eq!(
            resolve_rustdoc_env(None, Some(OsString::from("   "))).unwrap(),
            ("RUSTDOCFLAGS", "-D warnings".to_string())
        );
        assert_eq!(
            resolve_rustdoc_env(None, Some(OsString::from("-D warnings"))).unwrap(),
            ("RUSTDOCFLAGS", "-D warnings".to_string())
        );
        assert_eq!(
            resolve_rustdoc_env(None, Some(OsString::from("--cfg docsrs"))).unwrap(),
            ("RUSTDOCFLAGS", "--cfg docsrs -D warnings".to_string())
        );
        // Precedence: CARGO_ENCODED_RUSTDOCFLAGS wins over RUSTDOCFLAGS (even when empty).
        assert_eq!(
            resolve_rustdoc_env(Some(OsString::from("")), Some(OsString::from("--cfg foo")))
                .unwrap(),
            ("CARGO_ENCODED_RUSTDOCFLAGS", "-D\x1fwarnings".to_string())
        );
        assert_eq!(
            resolve_rustdoc_env(
                Some(OsString::from("--cfg\x1fdocsrs")),
                Some(OsString::from("--ignored"))
            )
            .unwrap(),
            (
                "CARGO_ENCODED_RUSTDOCFLAGS",
                "--cfg\x1fdocsrs\x1f-D\x1fwarnings".to_string()
            )
        );
        assert_eq!(
            resolve_rustdoc_env(Some(OsString::from("-D\x1fwarnings")), None).unwrap(),
            ("CARGO_ENCODED_RUSTDOCFLAGS", "-D\x1fwarnings".to_string())
        );

        #[cfg(unix)]
        {
            use std::os::unix::ffi::OsStringExt;
            let bad = OsString::from_vec(vec![0xff, 0xfe]);
            assert!(resolve_rustdoc_env(None, Some(bad.clone())).is_err());
            assert!(resolve_rustdoc_env(Some(bad), None).is_err());
        }
    }

    #[test]
    fn wasm_check_covers_every_wasm32_clean_workspace_crate() {
        let root = workspace_root().expect("workspace root");
        verify_workspace_wasm_coverage(&root)
            .expect("root Cargo.toml members and member package names must match xtask wasm32 classification");

        let manifest = fs::read_to_string(root.join("Cargo.toml")).expect("read root Cargo.toml");
        let members = parse_workspace_members(&manifest).expect("parse workspace members");
        assert_eq!(
            members.len(),
            WASM32_CLEAN_CRATES.len() + WASM32_FEATURE_CRATES.len() + NATIVE_ONLY_MEMBERS.len()
        );
    }

    #[test]
    fn wasm_crate_coverage_rejects_ungated_stale_and_non_member_entries() {
        let extra_member = "\
[workspace]
members = [
    \"crates/a\",
    \"crates/b\",
    \"crates/scrim-extra\",
    \"xtask\",
]
";
        let err = check_wasm_crate_coverage(extra_member, &["a"], &[("b", "feat")], &["xtask"])
            .unwrap_err();
        assert!(
            err.contains("crates/scrim-extra"),
            "unexpected error: {err}"
        );

        // Entries in default-members, exclude, comments, or another section must not satisfy [workspace].members.
        let non_member_locations = "\
[workspace]
members = [
    \"crates/a\",
    # \"crates/b\",
    \"xtask\",
]
default-members = [\"crates/a\", \"crates/b\", \"xtask\"]
exclude = [\"crates/b\"]

[workspace.package]
members = [\"crates/b\"]
";
        let err = check_wasm_crate_coverage(non_member_locations, &["a", "b"], &[], &["xtask"])
            .unwrap_err();
        assert!(
            err.contains("non-members") && err.contains("crates/b"),
            "unexpected error: {err}"
        );

        // Valid TOML edge cases: BOM, CRLF, multiline strings containing bracketed text,
        // single-quoted strings, quoted/dotted keys, and subtable headers with `]`.
        let valid_variants = [
            "\u{feff}[workspace] # header comment\r\n\
             default-members = [\r\n\
                 \"crates/a\",\r\n\
             ]\r\n\
             members = [\r\n\
                 \"crates/a\", # inline comment with \"crates/fake\"]\r\n\
                 'crates/b',\r\n\
                 \"xtask\",\r\n\
             ] # trailing comment\r\n",
            "[workspace]\n\
             metadata.note = \"\"\"\n\
             [other]\n\
             \"\"\"\n\
             members = [\"crates/a\", \"crates/b\", \"xtask\"]\n",
            "[workspace]\n\
             members = [\"crates/a\", \"crates/b\", \"xtask\"]\n\
             [workspace.metadata]\n\
             note = '''\n\
             [workspace]\n\
             '''\n",
            "[\"workspace\"]\n\
             \"members\" = [\"crates/a\", \"crates/b\", \"xtask\"]\n\
             [workspace.\"a]b\"]\n\
             k = 1\n",
            "workspace.members = [\"crates/a\", \"crates/b\", \"xtask\"]",
        ];
        for manifest in valid_variants {
            check_wasm_crate_coverage(manifest, &["a"], &[("b", "jpeg")], &["xtask"])
                .unwrap_or_else(|e| panic!("valid manifest failed ({e}):\n{manifest}"));
        }

        let valid_manifest = valid_variants[0];
        // Duplicates within lists, overlaps across lists, empty/invalid features, and bad native_only paths.
        assert!(
            check_wasm_crate_coverage(valid_manifest, &["a", "a"], &[("b", "jpeg")], &["xtask"])
                .is_err()
        );
        assert!(
            check_wasm_crate_coverage(
                valid_manifest,
                &["a"],
                &[("b", "jpeg"), ("b", "png")],
                &["xtask"]
            )
            .is_err()
        );
        assert!(
            check_wasm_crate_coverage(
                valid_manifest,
                &["a"],
                &[("b", "jpeg")],
                &["xtask", "xtask"]
            )
            .is_err()
        );
        assert!(
            check_wasm_crate_coverage(valid_manifest, &["a"], &[("a", "jpeg")], &["xtask"])
                .is_err()
        );
        assert!(
            check_wasm_crate_coverage(valid_manifest, &["a"], &[("b", "   ")], &["xtask"]).is_err()
        );
        assert!(
            check_wasm_crate_coverage(valid_manifest, &["a"], &[("b", "jpeg,")], &["xtask"])
                .is_err()
        );
        assert!(
            check_wasm_crate_coverage(valid_manifest, &["a", "b"], &[], &["crates/a", "xtask"])
                .is_err()
        );
        assert!(
            check_wasm_crate_coverage(valid_manifest, &["a"], &[("b", "jpeg")], &[""]).is_err()
        );
        assert!(
            check_wasm_crate_coverage(valid_manifest, &["a"], &[("b", "jpeg")], &["../xtask"])
                .is_err()
        );
        assert!(
            check_wasm_crate_coverage(valid_manifest, &["a"], &[("b", "jpeg")], &["--flag"])
                .is_err()
        );
    }

    #[test]
    fn parse_workspace_members_rejects_malformed_manifests() {
        let cases = [
            "[package]\nname = \"foo\"\nmembers = [\"crates/a\"]\n",
            "[package]\nname = \"app\"\ndescription = \"\"\"\n[workspace]\nmembers = [\"crates/a\"]\n\"\"\"\n",
            "[workspace]\nresolver = \"3\"\n",
            "[workspace]\nmembers = []\n",
            "[workspace]\nmembers = [\"\"]\n",
            "[workspace]\nmembers = ['']\n",
            "[workspace]\nmembers = [1]\n",
            "[workspace]\nmembers = [\"crates/a\"\n",
            "[workspace]\nmembers = [\"crates/a\"] junk\n",
            "[workspace]\nmembers = [\"crates/a\" \"crates/b\"]\n",
            "[workspace]\nmembers = [\"crates/a\", , \"crates/b\"]\n",
            "[workspace]\nmembers = [crates/a]\n",
            "[workspace]\nmembers = [[\"crates/a\"]]\n",
            "[workspace]\nmembers = [\"crates/a\", \"crates/a\"]\n",
            "[workspace]\nmembers = [\"crates\\/a\"]\n",
            "[workspace]\nmembers = [\"crates/\x00a\"]\n",
            "[workspace]\nmembers = [\"crates/\x0ca\"]\n",
            "[]\n[workspace]\nmembers = [\"crates/a\"]\n",
            "[[]]\n[workspace]\nmembers = [\"crates/a\"]\n",
            "[workspace\u{00a0}]\nmembers = [\"crates/a\"]\n",
            "[workspace]\nmembers = [\"crates/a\"]\nmembers = [\"crates/b\"]\n",
            "[workspace]\nmembers = [\"crates/a\"]\n[workspace]\n",
        ];
        for bad in cases {
            assert!(
                parse_workspace_members(bad).is_err(),
                "expected error for malformed manifest:\n{bad}"
            );
        }
    }

    #[test]
    fn parse_package_name_validates_member_manifests() {
        assert_eq!(
            parse_package_name("\u{feff}[package]\nname = \"scrim-ui\"\n").unwrap(),
            "scrim-ui"
        );
        assert!(parse_package_name("[workspace]\nmembers = [\"a\"]\n").is_err());
        assert!(parse_package_name("[package]\nversion = \"0.1.0\"\n").is_err());
        assert!(parse_package_name("[package]\nname = \"\"\n").is_err());
        assert!(parse_package_name("[package]\nname = \"--bad\"\n").is_err());
    }

    #[test]
    fn wasm_clippy_args_validates_inputs_and_formats_flags() {
        assert_eq!(
            wasm_clippy_args(&["scrim-math", "scrim-core"], None).unwrap(),
            vec![
                "clippy",
                "--locked",
                "--target",
                "wasm32-unknown-unknown",
                "-p",
                "scrim-math",
                "-p",
                "scrim-core",
                "--",
                "-D",
                "warnings",
            ]
        );
        assert_eq!(
            wasm_clippy_args(&["scrim-ui"], Some("demo")).unwrap(),
            vec![
                "clippy",
                "--locked",
                "--target",
                "wasm32-unknown-unknown",
                "-p",
                "scrim-ui",
                "--features",
                "demo",
                "--",
                "-D",
                "warnings",
            ]
        );
        assert!(wasm_clippy_args(&["scrim-kit"], Some("a, b")).is_ok());
        assert!(wasm_clippy_args(&["scrim-kit"], Some("dep/feat")).is_ok());
        assert!(wasm_clippy_args(&[], None).is_err());
        assert!(wasm_clippy_args(&[""], None).is_err());
        assert!(wasm_clippy_args(&["--all"], None).is_err());
        assert!(wasm_clippy_args(&[".."], None).is_err());
        assert!(wasm_clippy_args(&["crates/scrim-ui"], None).is_err());
        assert!(wasm_clippy_args(&["scrim ui"], None).is_err());
        assert!(wasm_clippy_args(&["scrim-ui"], Some("")).is_err());
        assert!(wasm_clippy_args(&["scrim-ui"], Some("  ")).is_err());
        assert!(wasm_clippy_args(&["scrim-ui"], Some("jpeg,")).is_err());
        assert!(wasm_clippy_args(&["scrim-ui"], Some(",jpeg")).is_err());
        assert!(wasm_clippy_args(&["scrim-ui"], Some("a,,b")).is_err());
        assert!(wasm_clippy_args(&["scrim-ui"], Some("--all-features")).is_err());
        assert!(wasm_clippy_args(&["scrim-ui"], Some("a\u{00a0}b")).is_err());
    }
}
