//! Zero-global game registration ([`Game`], [`Verb`], [`Host`]) and `game.toml`
//! loading / safe runner delegation.
//!
//! Unlike engines that stash a `static CURRENT` singleton, every function in
//! `scrim` takes `&Game` or `&mut Host<'_>` explicitly so multiple games and
//! concurrent test harnesses coexist cleanly in the same process.

use crate::errors::{io_err, runner_err, scenario_err, toml_to_json};
use scrim_core::{App, Error, Overrides, Plugin, Value};
use serde::Deserialize;
use std::collections::BTreeMap;
use std::path::{Component, Path, PathBuf};
use std::process::Command;
use std::time::Instant;

/// Environment variable guarding against accidental runner-delegation cycles.
pub const DELEGATE_DEPTH_ENV: &str = "SCRIM_DELEGATE_DEPTH";
const MAX_DELEGATE_DEPTH: u32 = 2;

/// Result returned by a built-in command or custom game [`Verb`].
pub type CmdResult = Result<Value, Error>;

/// Custom CLI subcommand contributed by a [`Game`] binary (`<game> <name> ...`).
pub struct Verb {
    pub name: &'static str,
    pub usage: &'static str,
    pub doc: &'static str,
    pub run: fn(&mut Host<'_>, &[String]) -> CmdResult,
}

/// Complete declarative registration for a game binary built on `scrim`.
///
/// A game binary's `main` is typically one line:
/// ```ignore
/// fn main() -> std::process::ExitCode {
///     scrim::run(&GAME)
/// }
/// ```
pub struct Game {
    pub name: &'static str,
    pub doc: &'static str,
    /// Plugins linked into this binary (looked up by canonical name).
    pub plugins: &'static [&'static Plugin],
    /// Custom CLI verbs exposed alongside built-in `scrim` subcommands.
    pub verbs: &'static [Verb],
    /// Default root directory of the game relative to the working directory.
    pub root: &'static str,
}

impl Game {
    /// The bare engine binary: links no game-specific plugins or custom verbs.
    pub const ENGINE: Game = Game {
        name: "scrim",
        doc: "Scrim deterministic simulation engine CLI",
        plugins: &[],
        verbs: &[],
        root: ".",
    };

    /// Looks up a linked plugin by canonical name.
    pub fn plugin(&self, name: &str) -> Option<&'static Plugin> {
        self.plugins.iter().copied().find(|p| p.name == name)
    }

    /// Looks up a custom CLI verb by name.
    pub fn verb(&self, name: &str) -> Option<&'static Verb> {
        self.verbs.iter().find(|v| v.name == name)
    }
}

/// Explicit per-invocation execution host holding `&Game` and runner build state
/// with zero process-wide or thread-local statics.
pub struct Host<'a> {
    game: &'a Game,
    built_runners: BTreeMap<(PathBuf, String), PathBuf>,
    runner_builds: Vec<(String, f64)>,
}

impl<'a> Host<'a> {
    /// Creates a fresh host bound to `game`.
    #[inline]
    pub fn new(game: &'a Game) -> Self {
        Self {
            game,
            built_runners: BTreeMap::new(),
            runner_builds: Vec::new(),
        }
    }

    /// The registered [`Game`] descriptor bound to this host.
    #[inline]
    pub fn game(&self) -> &'a Game {
        self.game
    }

    /// Runners built with `cargo` during this host's lifetime (`[{"runner", "s"}]`).
    pub fn runner_builds_json(&self) -> Vec<Value> {
        self.runner_builds
            .iter()
            .map(|(r, s)| serde_json::json!({ "runner": r, "s": s }))
            .collect()
    }

    /// Builds an [`App`] with `plugins` registered in order at optional `tick_hz`.
    ///
    /// Fails with a prescriptive `E-SCENARIO` error listing every plugin linked
    /// by this binary if any requested plugin is absent.
    pub fn app(&self, plugins: &[String], tick_hz: Option<u32>) -> Result<App, Error> {
        let mut app = App::new();
        if let Some(hz) = tick_hz {
            if !(1..=1000).contains(&hz) {
                return Err(scenario_err(format!(
                    "tick_hz = {hz}: steps per second must be in 1..=1000"
                )));
            }
            app.tick_hz = hz;
        }
        for name in plugins {
            let Some(plugin) = self.game.plugin(name) else {
                let have: Vec<&str> = self.game.plugins.iter().map(|p| p.name).collect();
                return Err(scenario_err(format!(
                    "no plugin `{name}` linked in `{}` (linked: {have:?}); run the scenario through its game binary or declare `runner` in `game.toml`",
                    self.game.name
                )));
            };
            app.plugin(plugin);
        }
        Ok(app)
    }

    /// Returns any plugin names in `plugins` that are not linked in this binary.
    pub fn missing_plugins(&self, plugins: &[String]) -> Vec<String> {
        plugins
            .iter()
            .filter(|name| self.game.plugin(name).is_none())
            .cloned()
            .collect()
    }

    /// Verifies in a game's unit tests that `game_toml` parses cleanly, every
    /// declared plugin is linked in `self.game`, and (if `expected_package` is
    /// given) `runner` matches it.
    pub fn check_game_file(
        &self,
        game_toml: &Path,
        expected_package: Option<&str>,
    ) -> Result<GameFile, Error> {
        let gf = load_game(game_toml)?;
        let missing = self.missing_plugins(&gf.plugins);
        if !missing.is_empty() {
            let have: Vec<&str> = self.game.plugins.iter().map(|p| p.name).collect();
            return Err(scenario_err(format!(
                "{}: lists plugin(s) {missing:?} not linked in `{}` (linked: {have:?})",
                game_toml.display(),
                self.game.name
            )));
        }
        if let Some(pkg) = expected_package {
            match gf.runner.as_deref() {
                Some(r) if r == pkg => {}
                other => {
                    return Err(scenario_err(format!(
                        "{}: expected `runner = \"{pkg}\"`, found {other:?}",
                        game_toml.display()
                    )));
                }
            }
        }
        // Also verify `set` values convert to JSON cleanly and App builds without faults.
        for (k, v) in &gf.set {
            toml_to_json(v, &format!("game.toml [set].{k}"))?;
        }
        let app = self.app(&gf.plugins, gf.tick_hz)?;
        let _ = app.describe(&gf.schedule)?;
        Ok(gf)
    }

    /// Resolves (and builds once per host if needed) the executable for `runner`
    /// declared in `game_toml`.
    pub fn resolve_runner(&mut self, game_toml: &Path, runner: &str) -> Result<PathBuf, Error> {
        let dir = dir_of(game_toml);
        if runner.contains('/') || runner.contains('\\') {
            let bin = dir.join(runner).canonicalize().map_err(|e| {
                runner_err(format!("{}: runner `{runner}`: {e}", game_toml.display()))
            })?;
            let home = dir.canonicalize().map_err(|e| {
                runner_err(format!(
                    "{}: canonicalize game dir: {e}",
                    game_toml.display()
                ))
            })?;
            if !bin.starts_with(&home) {
                return Err(runner_err(format!(
                    "{}: runner `{runner}` resolves to `{}`, outside game directory `{}`",
                    game_toml.display(),
                    strip_verbatim_disk(bin).display(),
                    strip_verbatim_disk(home).display()
                )));
            }
            if !bin.is_file() {
                return Err(runner_err(format!(
                    "{}: runner `{runner}` (`{}`) is not an executable file",
                    game_toml.display(),
                    strip_verbatim_disk(bin).display()
                )));
            }
            return Ok(strip_verbatim_disk(bin));
        }

        let manifest_dir = find_cargo_dir(dir).ok_or_else(|| {
            runner_err(format!(
                "{}: cannot find Cargo.toml above `{}` to build runner package `{runner}`",
                game_toml.display(),
                dir.display()
            ))
        })?;
        let key = (manifest_dir.clone(), runner.to_string());
        if let Some(cached) = self.built_runners.get(&key) {
            return Ok(cached.clone());
        }

        let t0 = Instant::now();
        let cargo = std::env::var_os("CARGO").unwrap_or_else(|| std::ffi::OsString::from("cargo"));
        let mut cmd = Command::new(cargo);
        cmd.arg("build")
            .arg("-p")
            .arg(runner)
            .arg("--bin")
            .arg(runner)
            .arg("--message-format=json")
            .current_dir(&manifest_dir);
        if manifest_dir.join("Cargo.lock").is_file() {
            cmd.arg("--locked");
        }
        if !cfg!(debug_assertions) {
            cmd.arg("--release");
        }
        let output = cmd.output().map_err(|e| {
            runner_err(format!(
                "failed to invoke `cargo build -p {runner}` in `{}`: {e}",
                manifest_dir.display()
            ))
        })?;
        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            return Err(runner_err(format!(
                "`cargo build -p {runner}` failed (status {}):\n{}",
                output.status,
                stderr.trim()
            )));
        }

        let stdout = String::from_utf8_lossy(&output.stdout);
        let mut exe_path: Option<PathBuf> = None;
        for line in stdout.lines() {
            let Ok(msg) = serde_json::from_str::<Value>(line) else {
                continue;
            };
            if msg["reason"] == "compiler-artifact"
                && msg["target"]["name"] == runner
                && msg["target"]["kind"]
                    .as_array()
                    .is_some_and(|kinds| kinds.iter().any(|k| k == "bin"))
                && let Some(exe) = msg["executable"].as_str()
            {
                exe_path = Some(PathBuf::from(exe));
            }
        }
        let bin = exe_path.ok_or_else(|| {
            runner_err(format!(
                "`cargo build -p {runner} --bin {runner}` produced no executable artifact"
            ))
        })?;
        self.runner_builds
            .push((runner.to_string(), t0.elapsed().as_secs_f64()));
        self.built_runners.insert(key, bin.clone());
        Ok(bin)
    }

    fn check_delegate_depth(&self, game_toml: &Path, runner: &str) -> Result<u32, Error> {
        let depth: u32 = match std::env::var(DELEGATE_DEPTH_ENV) {
            Ok(raw) => raw.parse().map_err(|_| {
                runner_err(format!(
                    "invalid {DELEGATE_DEPTH_ENV}={raw:?} (expected non-negative integer)"
                ))
            })?,
            Err(std::env::VarError::NotPresent) => 0,
            Err(std::env::VarError::NotUnicode(_)) => {
                return Err(runner_err(format!(
                    "invalid non-UTF-8 {DELEGATE_DEPTH_ENV} environment variable"
                )));
            }
        };
        if depth >= MAX_DELEGATE_DEPTH {
            return Err(runner_err(format!(
                "runner delegation loop detected (depth {depth} >= {MAX_DELEGATE_DEPTH}) for `{runner}` from `{}`",
                game_toml.display()
            )));
        }
        Ok(depth)
    }

    /// Re-executes `args` in the delegated `runner` binary declared in `game_toml`
    /// and parses its JSON output (guarded against infinite delegation loops).
    pub fn delegate(
        &mut self,
        game_toml: &Path,
        runner: &str,
        args: &[String],
    ) -> Result<Value, Error> {
        let depth = self.check_delegate_depth(game_toml, runner)?;
        let bin = self.resolve_runner(game_toml, runner)?;
        let out = Command::new(&bin)
            .args(args)
            .env(DELEGATE_DEPTH_ENV, (depth + 1).to_string())
            .output()
            .map_err(|e| runner_err(format!("failed to run `{}`: {e}", bin.display())))?;
        let stdout = String::from_utf8_lossy(&out.stdout);
        let stderr = String::from_utf8_lossy(&out.stderr);
        if out.status.success() {
            serde_json::from_str(stdout.trim()).map_err(|e| {
                runner_err(format!(
                    "delegated runner `{}` returned non-JSON stdout: {e}\n{}",
                    bin.display(),
                    stdout.trim()
                ))
            })
        } else {
            // Propagate structured error from child stderr/stdout if available.
            for stream in [stderr.trim(), stdout.trim()] {
                if let Ok(v) = serde_json::from_str::<Value>(stream) {
                    if let Some(err_msg) = v["error"].as_str() {
                        let code = known_code(v["code"].as_str().unwrap_or("E-RUNNER"));
                        return Err(Error::new(code, err_msg.to_string()));
                    }
                    if v.get("ok") == Some(&Value::Bool(false)) {
                        return Ok(v);
                    }
                }
            }
            Err(runner_err(format!(
                "delegated runner `{}` exited with {}:\n{}",
                bin.display(),
                out.status,
                if stderr.trim().is_empty() {
                    stdout.trim()
                } else {
                    stderr.trim()
                }
            )))
        }
    }

    /// Re-executes a long-lived / interactive streaming command (such as `run --serve`
    /// or `run --mcp`) in the delegated `runner` binary with inherited stdin/stdout/stderr
    /// so NDJSON framing and MCP stdio never buffer or deadlock.
    pub fn delegate_stdio(
        &mut self,
        game_toml: &Path,
        runner: &str,
        args: &[String],
    ) -> Result<bool, Error> {
        let depth = self.check_delegate_depth(game_toml, runner)?;
        let bin = self.resolve_runner(game_toml, runner)?;
        let status = Command::new(&bin)
            .args(args)
            .env(DELEGATE_DEPTH_ENV, (depth + 1).to_string())
            .stdin(std::process::Stdio::inherit())
            .stdout(std::process::Stdio::inherit())
            .stderr(std::process::Stdio::inherit())
            .status()
            .map_err(|e| runner_err(format!("failed to run `{}`: {e}", bin.display())))?;
        Ok(status.success())
    }
}

pub(crate) fn known_code_opt(code: &str) -> Option<&'static str> {
    crate::errors::ERROR_CODES
        .iter()
        .find(|(c, _)| *c == code)
        .map(|(c, _)| *c)
}

fn known_code(code: &str) -> &'static str {
    known_code_opt(code).unwrap_or("E-RUNNER")
}

/// Parsed `game.toml` manifest naming a game's plugins, runner binary, default
/// fixed tick rate, schedule overrides, and default `[set]` values.
#[derive(Clone, Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GameFile {
    pub name: String,
    #[serde(default)]
    pub doc: String,
    #[serde(default)]
    pub plugins: Vec<String>,
    /// Cargo package name (`[A-Za-z0-9][A-Za-z0-9_-]*`) or relative path under
    /// `game.toml`'s directory (containing `/`, no `..`, not absolute).
    #[serde(default)]
    pub runner: Option<String>,
    /// Fixed simulation steps per second (`1..=1000`; default `120`).
    #[serde(default)]
    pub tick_hz: Option<u32>,
    #[serde(default)]
    pub schedule: Overrides,
    #[serde(default)]
    pub set: BTreeMap<String, toml::Value>,
}

impl GameFile {
    /// True if this `game.toml` defines non-default `tick_hz`, `schedule`, or `set`
    /// that would be silently dropped if a scenario omitted `[sim] game = "..."`.
    pub fn has_runtime_settings(&self) -> bool {
        self.tick_hz.is_some_and(|hz| hz != 120)
            || !self.set.is_empty()
            || !self.schedule.disable.is_empty()
            || !self.schedule.replace.is_empty()
            || !self.schedule.add.is_empty()
            || !self.schedule.substeps.is_empty()
            || !self.schedule.order.is_empty()
    }
}

/// Parses and validates a `game.toml` file (rejecting symlinks and non-regular files).
pub fn load_game(path: &Path) -> Result<GameFile, Error> {
    let meta =
        std::fs::symlink_metadata(path).map_err(|e| io_err(format!("{}: {e}", path.display())))?;
    if meta.file_type().is_symlink() {
        return Err(scenario_err(format!(
            "{}: `game.toml` must not be a symlink",
            path.display()
        )));
    }
    if !meta.file_type().is_file() {
        return Err(scenario_err(format!(
            "{}: expected a regular file for `game.toml`",
            path.display()
        )));
    }
    let text =
        std::fs::read_to_string(path).map_err(|e| io_err(format!("{}: {e}", path.display())))?;
    let g: GameFile =
        toml::from_str(&text).map_err(|e| scenario_err(format!("{}: {e}", path.display())))?;
    let bad = |m: String| Err(scenario_err(format!("{}: {m}", path.display())));
    if g.name.trim().is_empty() {
        return bad("`name` must not be empty".into());
    }
    if let Some(hz) = g.tick_hz
        && !(1..=1000).contains(&hz)
    {
        return bad(format!(
            "tick_hz = {hz}: steps per second must be in 1..=1000"
        ));
    }
    if let Some(r) = &g.runner {
        let is_package = !r.is_empty()
            && r.as_bytes()[0].is_ascii_alphanumeric()
            && r.bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_');
        let comps: Vec<Component<'_>> = Path::new(r).components().collect();
        let is_local = r.contains('/')
            && !r.contains('\\')
            && !r.contains(':')
            && comps
                .iter()
                .all(|c| matches!(c, Component::Normal(_) | Component::CurDir))
            && comps.iter().any(|c| matches!(c, Component::Normal(_)));
        if !is_package && !is_local {
            return bad(format!(
                "runner {r:?}: must be a Cargo package name (`[A-Za-z0-9][A-Za-z0-9_-]*`) or a relative executable path under the game's directory (containing `/`, no `\\`, `:`, or `..`, not absolute)"
            ));
        }
    }
    Ok(g)
}

/// Loads `path` if it exists as a regular file, returning `Ok(None)` when absent
/// and failing cleanly on symlinks, directories, or parse/validation errors.
pub fn load_game_if_present(path: &Path) -> Result<Option<GameFile>, Error> {
    match std::fs::symlink_metadata(path) {
        Ok(meta) if meta.file_type().is_symlink() => Err(scenario_err(format!(
            "{}: `game.toml` must not be a symlink",
            path.display()
        ))),
        Ok(meta) if meta.file_type().is_file() => load_game(path).map(Some),
        Ok(_) => Err(scenario_err(format!(
            "{}: expected a regular file for `game.toml`",
            path.display()
        ))),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(io_err(format!("{}: {e}", path.display()))),
    }
}

/// Returns the containing directory of `file`, defaulting to `"."` when `file`
/// is a bare filename whose `Path::parent()` is empty.
pub fn dir_of(file: &Path) -> &Path {
    match file.parent() {
        Some(d) if !d.as_os_str().is_empty() => d,
        _ => Path::new("."),
    }
}

/// Strips a Windows verbatim extended-length disk prefix (`\\?\C:\...`) back to a
/// standard drive path (`C:\...`) when safe for Win32 tools (`< 248` chars, no `..`,
/// no trailing dot/space segments, and no reserved DOS device names).
///
/// Leaves Unix paths, `\\?\UNC\...` paths, and unsafe/long paths untouched.
pub(crate) fn strip_verbatim_disk(path: PathBuf) -> PathBuf {
    if let Some(s) = path.to_str()
        && let Some(stripped) = strip_verbatim_disk_str(s)
    {
        return PathBuf::from(stripped);
    }
    path
}

fn strip_verbatim_disk_str(s: &str) -> Option<String> {
    let rest = s.strip_prefix(r"\\?\")?;
    let bytes = rest.as_bytes();
    if bytes.len() < 3 || !bytes[0].is_ascii_alphabetic() || bytes[1] != b':' || bytes[2] != b'\\' {
        return None;
    }
    if rest.len() >= 248 {
        return None;
    }
    for seg in rest[3..].split('\\') {
        if seg.is_empty() {
            continue;
        }
        if seg == "." || seg == ".." || seg.ends_with('.') || seg.ends_with(' ') {
            return None;
        }
        let stem = seg.split('.').next().unwrap_or(seg);
        if is_windows_reserved_device_name(stem) {
            return None;
        }
    }
    Some(rest.to_string())
}

fn is_windows_reserved_device_name(stem: &str) -> bool {
    let upper = stem.to_ascii_uppercase();
    matches!(upper.as_str(), "CON" | "PRN" | "AUX" | "NUL")
        || ((upper.starts_with("COM") || upper.starts_with("LPT"))
            && upper.len() == 4
            && matches!(upper.as_bytes()[3], b'1'..=b'9'))
}

/// Walks upward from `start` looking for a directory containing `Cargo.toml`.
fn find_cargo_dir(start: &Path) -> Option<PathBuf> {
    let abs = strip_verbatim_disk(start.canonicalize().ok()?);
    let mut cur = Some(abs.as_path());
    while let Some(d) = cur {
        if d.join("Cargo.toml").is_file() {
            return Some(d.to_path_buf());
        }
        cur = d.parent();
    }
    None
}

/// Finds a `(game_toml_path, runner)` that can execute `scenario_path` when the
/// current binary is missing `missing_plugins`.
pub fn find_runner_for_scenario(
    scenario_path: &Path,
    named_game: Option<&Path>,
    missing_plugins: &[String],
) -> Result<Option<(PathBuf, String)>, Error> {
    if let Some(gp) = named_game {
        if let Some(g) = load_game_if_present(gp)?
            && missing_plugins.iter().all(|m| g.plugins.contains(m))
            && let Some(r) = g.runner
        {
            return Ok(Some((gp.to_path_buf(), r)));
        }
        return Ok(None);
    }
    let check_unnamed = |f: &Path, g: GameFile| -> Result<Option<(PathBuf, String)>, Error> {
        let Some(r) = g.runner.clone() else {
            return Ok(None);
        };
        if g.has_runtime_settings() {
            return Err(scenario_err(format!(
                "{} would delegate to `{}`'s runner without its `tick_hz`, `schedule`, or `set`: declare `[sim] game = \"<path>\"` explicitly",
                scenario_path.display(),
                f.display()
            )));
        }
        Ok(Some((f.to_path_buf(), r)))
    };

    // Walk up from the scenario's directory looking for an enclosing `game.toml`.
    let abs_dir = strip_verbatim_disk(
        dir_of(scenario_path)
            .canonicalize()
            .unwrap_or_else(|_| dir_of(scenario_path).to_path_buf()),
    );
    let mut cur = Some(abs_dir.as_path());
    while let Some(d) = cur {
        let candidate = d.join("game.toml");
        if let Some(g) = load_game_if_present(&candidate)?
            && missing_plugins.iter().all(|m| g.plugins.contains(m))
            && let Some(found) = check_unnamed(&candidate, g)?
        {
            return Ok(Some(found));
        }
        cur = d.parent();
    }

    // Also scan immediate non-symlink subdirectories of `examples/` and `games/` in sorted order.
    let mut candidates = Vec::new();
    for root in ["examples", "games"] {
        if let Ok(rd) = std::fs::read_dir(root) {
            for entry in rd.flatten() {
                if let Ok(ft) = entry.file_type()
                    && !ft.is_symlink()
                    && ft.is_dir()
                {
                    candidates.push(entry.path().join("game.toml"));
                }
            }
        }
    }
    candidates.sort();
    for f in candidates {
        if let Some(g) = load_game_if_present(&f)?
            && missing_plugins.iter().all(|m| g.plugins.contains(m))
            && let Some(found) = check_unnamed(&f, g)?
        {
            return Ok(Some(found));
        }
    }
    Ok(None)
}

#[cfg(test)]
mod tests {
    use super::strip_verbatim_disk_str;

    #[test]
    fn strip_verbatim_disk_converts_safe_drive_paths_and_preserves_special_ones() {
        assert_eq!(
            strip_verbatim_disk_str(r"\\?\D:\a\scrim\scrim").as_deref(),
            Some(r"D:\a\scrim\scrim")
        );
        assert_eq!(strip_verbatim_disk_str(r"\\?\c:\").as_deref(), Some(r"c:\"));
        // Non-verbatim, UNC, relative dot-segments, trailing dots/spaces, reserved names, and long paths stay untouched.
        assert_eq!(strip_verbatim_disk_str("/home/user/scrim"), None);
        assert_eq!(strip_verbatim_disk_str(r"\\?\UNC\server\share\scrim"), None);
        assert_eq!(strip_verbatim_disk_str(r"\\?\C:\a\..\b"), None);
        assert_eq!(strip_verbatim_disk_str(r"\\?\C:\a\trailing."), None);
        assert_eq!(strip_verbatim_disk_str(r"\\?\C:\a\trailing "), None);
        assert_eq!(strip_verbatim_disk_str(r"\\?\C:\a\CON\file"), None);
        assert_eq!(strip_verbatim_disk_str(r"\\?\C:\a\com1.txt"), None);
        let long_path = format!(r"\\?\C:\{}", "a".repeat(250));
        assert_eq!(strip_verbatim_disk_str(&long_path), None);
    }
}
